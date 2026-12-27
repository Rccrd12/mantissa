// src/gemma4/gemma4_main.cu - mantissa-gemma4: Gemma 4's mixture-of-experts models (google/gemma-4-26B-A4B-it) on
// one GPU, from a `gemma4` GGUF (unsloth/gemma-4-26B-A4B-it-GGUF's files).  The first engine for it: correctness
// before speed.  ref/gemma4.py is the specification, op for op; tools/gemma4_compare.py holds this engine's logits to
// llama.cpp's (tools/gemma4/llama_logits) and its seams to the reference's.
//
//   * The weights other than the routed experts on the GPU as the GGUF stores them, multiplied by native_mmvq
//     (Q8_0, the K types, Q4_1 / Q5_1 ...; F32 / F16 / BF16 by a plain kernel here).
//   * The routed experts in pinned host memory, and a cache of them in VRAM (--cache-gb; the least used out);
//     --cache-gb 0 reads them over PCIe where they are (mapped host memory).
//   * A token at a time, prompt included.  The router's top 8 are picked on the host (the expert to copy is a host
//     decision anyway).  The KV cache in F16: the sliding layers' a ring of the window's 1024 positions, the full
//     layers' --max-context positions.
//
//   mantissa-gemma4 --model M.gguf --tokens 1,2,3|@FILE [--gen N] [--dump DIR] [--cache-gb G] [--max-context N]
//   mantissa-gemma4 --model M.gguf --serve [...]
// --dump DIR: DIR/logits.f32 ([T][n_vocab], every position, prompt and generated), DIR/blk.L.out.f32 ([T][n_embd]),
// DIR/tokens.txt.  --serve: Mantissa's engine protocol (serve/server.py's StrataEngine): INFO / READY, then
// "GEN <max_new> [key=value ...] <ids>" in, "PP ...", "T <id>" and "DONE ..." out.
#include "strata/moe/cpu_lane.hpp"
#include "strata/moe/expert_lane.hpp"
#include "strata/moe/group_launch.cuh"
#include "strata/kernels/pdl.hpp"
#include "prompt_attn.cuh"
#include "strata/artifact/dequant.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/blocks/attn_blocks.hpp"
#include "strata/core/model_spec.hpp"
#include "strata/platform/power.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/spec/draft_policy.hpp"
#include "strata/spec/suffix_drafter.hpp"
#include "strata/kernels/iq_kernels.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#define HEAD_SHARED(name) extern __shared__ uint4 name[]
#include "head_passes.cuh"
#if defined(G4_MMQ)
#include "strata/prefill/moe_mmq.hpp"
#include "strata/prefill/tile_groups.hpp"
#endif

#include <algorithm>
#include <array>
#include <climits>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <list>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <regex>
#include <unordered_map>
#include <thread>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <numeric>
#include <random>
#include <vector>
#if defined(_M_X64) || defined(__x86_64__)
#include <immintrin.h>
#define G4_PAUSE() _mm_pause()
#else
#define G4_PAUSE() std::this_thread::yield()
#endif

namespace k = strata::kernels;
namespace strata::moe_old::cpu {
struct Q8;
bool rows_multi(int type, const uint8_t* W, size_t row_bytes, int r0, int r1, const Q8* const* xs, int nx, float* const* outs);
}
namespace g4cpu = strata::moe::cpu;

#define CK(x)                                                                                              \
    do {                                                                                                   \
        cudaError_t e_ = (x);                                                                              \
        if (e_ != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "gemma4: CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
            std::fflush(nullptr);                                                                          \
            std::_Exit(2);                                                                                 \
        }                                                                                                  \
    } while (0)

// (std::_Exit, not std::exit: on Windows exit's teardown - the CUDA runtime's, the stdin reader thread - could hang the
// process after an error, and the server then waited for an engine that would never end)
static void die(const std::string& m) {
    std::fprintf(stderr, "gemma4: %s\n", m.c_str());
    std::fflush(nullptr);
    std::_Exit(1);
}

static double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// ---- kernels ---------------------------------------------------------------------------------------------------

constexpr int TB = 256;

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
// a block's sum / max (blockDim.x a multiple of 32, at most 1024), every thread gets it
__device__ float block_sum(float v) {
    __shared__ float s[32];
    __syncthreads();
    v = warp_sum(v);
    if ((threadIdx.x & 31) == 0) s[threadIdx.x >> 5] = v;
    __syncthreads();
    const int nw = blockDim.x >> 5;
    float t = threadIdx.x < (unsigned) nw ? s[threadIdx.x] : 0.0f;
    if (threadIdx.x < 32) t = warp_sum(t);
    if (threadIdx.x == 0) s[0] = t;
    __syncthreads();
    return s[0];
}
__device__ float block_max(float v) {
    __shared__ float s[32];
    __syncthreads();
    v = warp_max(v);
    if ((threadIdx.x & 31) == 0) s[threadIdx.x >> 5] = v;
    __syncthreads();
    const int nw = blockDim.x >> 5;
    float t = threadIdx.x < (unsigned) nw ? s[threadIdx.x] : -INFINITY;
    if (threadIdx.x < 32) t = warp_max(t);
    if (threadIdx.x == 0) s[0] = t;
    __syncthreads();
    return s[0];
}

// y[r] = x[r] / sqrt(mean(x[r]^2) + eps) * (w ? w : 1) * scale, one block a row of n (rows: heads, or 1)
__global__ void k_rms(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y, int n, float eps,
                      float scale) { STRATA_PDL_ENTRY();
    const float* xr = x + (size_t) blockIdx.x * n;
    float* yr = y + (size_t) blockIdx.x * n;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += xr[i] * xr[i];
    ss = block_sum(ss);
    const float r = rsqrtf(ss / n + eps) * scale;
    for (int i = threadIdx.x; i < n; i += blockDim.x) yr[i] = xr[i] * r * (w ? w[i] : 1.0f);
}

// y = base + rms(x, w), then * out_scale (out_scale: a device scalar or null); a block a row of n
__global__ void k_add_rms(const float* __restrict__ base, const float* __restrict__ x, const float* __restrict__ w,
                          float* __restrict__ y, int n, float eps, const float* __restrict__ out_scale) { STRATA_PDL_ENTRY();
    const size_t o = (size_t) blockIdx.x * n;
    base += o;
    x += o;
    y += o;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += x[i] * x[i];
    ss = block_sum(ss);
    const float r = rsqrtf(ss / n + eps);
    const float s = out_scale ? out_scale[0] : 1.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) y[i] = (base[i] + x[i] * r * w[i]) * s;
}

// k_rms at the end of another kernel: y = x / sqrt(mean(x^2) + eps) * w of the block's row, x this kernel's own output
__device__ __forceinline__ void next_norm(const float* x, const float* __restrict__ w, float* __restrict__ y, int n, float eps) {
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += x[i] * x[i];   // (the values this thread wrote)
    ss = block_sum(ss);
    const float r = rsqrtf(ss / n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) y[i] = x[i] * r * (w ? w[i] : 1.0f);
}

// Gemma 4's norms around a decode pass's feed-forward, fused (one launch each where there were four; each value the
// same expression, the same block sums, so the same bits):
// mid: a = base + rms(x) * w_pa (k_add_rms), then y = rms(a) * w_ffn, rt = rms(a) * w_rt * rt_scale, z = rms(a) * w_pre
__global__ void k_g4_mid(const float* __restrict__ base, const float* __restrict__ x, const float* __restrict__ w_pa,
                         float* __restrict__ a, const float* __restrict__ w_ffn, float* __restrict__ y,
                         const float* __restrict__ w_rt, float rt_scale, float* __restrict__ rt,
                         const float* __restrict__ w_pre, float* __restrict__ z, int n, float eps) { STRATA_PDL_ENTRY();
    const size_t o = (size_t) blockIdx.x * n;
    base += o; x += o; a += o; y += o; rt += o; z += o;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += x[i] * x[i];
    ss = block_sum(ss);
    const float r = rsqrtf(ss / n + eps);
    const float s1 = 1.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) a[i] = (base[i] + x[i] * r * w_pa[i]) * s1;
    float s2 = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s2 += a[i] * a[i];
    s2 = block_sum(s2);
    const float r2 = rsqrtf(s2 / n + eps), r2s = rsqrtf(s2 / n + eps) * rt_scale;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        y[i] = a[i] * r2 * w_ffn[i];
        rt[i] = a[i] * r2s * w_rt[i];
        z[i] = a[i] * r2 * w_pre[i];
    }
}
// end: f = rms(mlp) * w1 + rms(moe) * w2, h = (a + rms(f) * w3) * out_scale
__global__ void k_g4_end(const float* __restrict__ mlp, const float* __restrict__ moe, const float* __restrict__ a,
                         const float* __restrict__ w1, const float* __restrict__ w2, const float* __restrict__ w3,
                         float* __restrict__ f, float* __restrict__ h, int n, float eps,
                         const float* __restrict__ out_scale, const float* __restrict__ wn, float* __restrict__ xn) {
    STRATA_PDL_ENTRY();
    const size_t o = (size_t) blockIdx.x * n;
    mlp += o; moe += o; a += o; f += o; h += o;
    float s1 = 0.0f, s2 = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s1 += mlp[i] * mlp[i];
    s1 = block_sum(s1);
    for (int i = threadIdx.x; i < n; i += blockDim.x) s2 += moe[i] * moe[i];
    s2 = block_sum(s2);
    const float r1 = rsqrtf(s1 / n + eps) * 1.0f, r2 = rsqrtf(s2 / n + eps) * 1.0f;
    float s3 = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float m1 = mlp[i] * r1 * w1[i], m2 = moe[i] * r2 * w2[i];
        f[i] = __fadd_rn(m1, m2);   // (no FMA: k_add added the two rounded products)
        s3 += f[i] * f[i];
    }
    s3 = block_sum(s3);
    const float r3 = rsqrtf(s3 / n + eps);
    const float sc = out_scale ? out_scale[0] : 1.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) h[i] = (a[i] + f[i] * r3 * w3[i]) * sc;
    if (wn) next_norm(h, wn, xn + o, n, eps);
}
// The same for the other models' plain sums.  mid: a = base + x, y = rms(a) * w; end: h = a + (moe + shared) (shared null:
// a + moe).  Both ends, with wn, also leave the next layer's input after its norm: xn = rms(h) * wn
__global__ void k_plain_mid(const float* __restrict__ base, const float* __restrict__ x, float* __restrict__ a,
                            const float* __restrict__ w, float* __restrict__ y, int n, float eps) { STRATA_PDL_ENTRY();
    const size_t o = (size_t) blockIdx.x * n;
    base += o; x += o; a += o;
    for (int i = threadIdx.x; i < n; i += blockDim.x) a[i] = base[i] + x[i];
    next_norm(a, w, y + o, n, eps);
}
__global__ void k_plain_end(const float* __restrict__ a, const float* __restrict__ moe, const float* __restrict__ shared,
                            float* __restrict__ h, int n, float eps, const float* __restrict__ wn, float* __restrict__ xn) {
    STRATA_PDL_ENTRY();
    const size_t o = (size_t) blockIdx.x * n;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        h[o + i] = __fadd_rn(a[o + i], shared ? __fadd_rn(moe[o + i], shared[o + i]) : moe[o + i]);
    if (wn) next_norm(h + o, wn, xn + o, n, eps);
}

__global__ void k_add(const float* a, const float* b, float* y, int n) { STRATA_PDL_ENTRY();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a[i] + b[i];
}
__global__ void k_axpy(float* y, const float* x, float alpha, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += alpha * x[i];
}
__global__ void k_scale(float* y, float s, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] *= s;
}

__device__ __forceinline__ float gelu_tanh(float x) {
    // ggml_gelu's tanh form (its F32 path, without the F16 table): 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))
    const float c = 0.7978845608028654f;
    return 0.5f * x * (1.0f + tanhf(c * (x + 0.044715f * x * x * x)));
}
// y = gelu(g) * u
__global__ void k_gelu_mul(const float* g, const float* u, float* y, int n) { STRATA_PDL_ENTRY();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = gelu_tanh(g[i]) * u[i];
}

__global__ void k_softcap(float* y, float cap, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = tanhf(y[i] / cap) * cap;
}

// The K largest of a row of n values (a block a row; K at most 1024): a radix select of the K-th largest's bits, 8 at
// a time, then the values above it and as many equal to it as are needed - unordered (the host sorts K).  A sampled
// token needs only the best 64 logits (the server's sampling looks no further), not 262,144 of them on the host.
__device__ __forceinline__ uint32_t f_key(float f) {   // (increasing with f)
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__global__ void __launch_bounds__(1024) k_topk(const float* __restrict__ xs, int n, int K, float* __restrict__ outv,
                                               int* __restrict__ outi) {
    const float* x = xs + (size_t) blockIdx.x * n;
    outv += (size_t) blockIdx.x * K;
    outi += (size_t) blockIdx.x * K;
    __shared__ uint32_t hist[256];
    __shared__ uint32_t prefix, mask;
    __shared__ int need, n_gt, n_eq;
    if (threadIdx.x == 0) { prefix = 0; mask = 0; need = K; n_gt = 0; n_eq = 0; }
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int b = threadIdx.x; b < 256; b += blockDim.x) hist[b] = 0;
        __syncthreads();
        const uint32_t pf = prefix, mk = mask;
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            const uint32_t k = f_key(x[i]);
            const bool in = (k & mk) == pf;
            const uint32_t b = in ? (k >> shift) & 255u : 256u + (threadIdx.x & 31);   // (out: a lane of its own)
            const uint32_t same = __match_any_sync(__activemask(), b);
            if (in && (__ffs(same) - 1) == (int) (threadIdx.x & 31)) atomicAdd(&hist[b], (uint32_t) __popc(same));
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int cum = 0;
            for (int b = 255; b >= 0; --b) {
                if (cum + (int) hist[b] >= need) {
                    prefix |= (uint32_t) b << shift;
                    mask |= 255u << shift;
                    need -= cum;
                    break;
                }
                cum += (int) hist[b];
            }
        }
        __syncthreads();
    }
    const uint32_t th = prefix;
    const int ne = need, ng = K - need;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const uint32_t k = f_key(x[i]);
        if (k > th) {
            const int at = atomicAdd(&n_gt, 1);
            outv[at] = x[i];
            outi[at] = i;
        } else if (k == th) {
            const int at = atomicAdd(&n_eq, 1);
            if (at < ne) { outv[ng + at] = x[i]; outi[ng + at] = i; }
        }
    }
}

// the index of the largest of n values, one block (the MTP drafter's greedy token: 262,144 logits, no copy to the host)
// the largest of x[0, n) (the first on a tie) into out[0]; with pout, its probability under a softmax of the logits
// soft-capped at cap (cap * tanh(x / cap); 0: none) into pout[0]
// the MTP drafter's input: row *tok of a Q8_0 token table (34-byte blocks: an F16 scale, 32 int8) times sc, as
// dequant_row and embed_into compute it on the host - the token stays on the device, so a round's guesses need no
// stop on the host between them
__global__ void k_embed_q8_0(const uint8_t* __restrict__ W, size_t row_bytes, const int* __restrict__ tok, int n,
                             float sc, float* __restrict__ out) {
    const uint8_t* row = W + (size_t) *tok * row_bytes;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const uint8_t* b = row + (size_t) (i / 32) * 34;
        const float d = __half2float(*(const __half*) b);
        const float v = d * (float) (int8_t) b[2 + i % 32];
        out[i] = v * sc;
    }
}
// The best token of each of rows logits rows of n, the first of equal ones, over `parts` blocks a row (one block a row took
// 0.12 ms over 262,144 tokens, five times a round): block (b, r) leaves its part's largest value, softcapped, its
// token and, with `sums`, the sum of exp(value - largest) at part[r * parts + b], and k_best_join puts them together
constexpr int kBestParts = 64;
__global__ void k_best_part(const float* __restrict__ x, int n, float4* __restrict__ part, int parts, bool sums, float cap) { STRATA_PDL_ENTRY();
    __shared__ float sv[32];
    __shared__ int si[32];
    __shared__ float best;
    const float* row = x + (size_t) blockIdx.y * n;
    const int per = (n + parts - 1) / parts, lo = blockIdx.x * per, hi = min(n, lo + per), nw = blockDim.x >> 5;
    float bv = -INFINITY;
    int bi = n;
    for (int i = lo + threadIdx.x; i < hi; i += blockDim.x)
        if (row[i] > bv) { bv = row[i]; bi = i; }
    for (int o = 16; o > 0; o >>= 1) {
        const float v2 = __shfl_xor_sync(0xffffffffu, bv, o);
        const int i2 = __shfl_xor_sync(0xffffffffu, bi, o);
        if (v2 > bv || (v2 == bv && i2 < bi)) { bv = v2; bi = i2; }
    }
    if ((threadIdx.x & 31) == 0) { sv[threadIdx.x >> 5] = bv; si[threadIdx.x >> 5] = bi; }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < nw; ++w)
            if (sv[w] > bv || (sv[w] == bv && si[w] < bi)) { bv = sv[w]; bi = si[w]; }
        best = cap > 0.0f ? cap * tanhf(bv / cap) : bv;
        part[(size_t) blockIdx.y * parts + blockIdx.x] = make_float4(bv, __int_as_float(bi), best, 0.0f);
    }
    if (!sums) return;
    __syncthreads();
    const float m = best;
    float sum = 0.0f;
    for (int i = lo + threadIdx.x; i < hi; i += blockDim.x) sum += __expf((cap > 0.0f ? cap * tanhf(row[i] / cap) : row[i]) - m);
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if ((threadIdx.x & 31) == 0) sv[threadIdx.x >> 5] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.0f;
        for (int w = 0; w < nw; ++w) t += sv[w];
        part[(size_t) blockIdx.y * parts + blockIdx.x].w = t;
    }
}
// (block r: row r's token to out[r]; with pout its chance)
__global__ void k_best_join(const float4* __restrict__ part, int parts, int* __restrict__ out, float* __restrict__ pout) { STRATA_PDL_ENTRY();
    const float4* p = part + (size_t) blockIdx.x * parts;
    float bv = -INFINITY, m = -INFINITY;
    int bi = 0x7fffffff;
    for (int b = threadIdx.x; b < parts; b += 32) {
        const float4 v = p[b];
        const int i = __float_as_int(v.y);
        if (v.x > bv || (v.x == bv && i < bi)) { bv = v.x; bi = i; m = v.z; }
    }
    for (int o = 16; o > 0; o >>= 1) {
        const float v2 = __shfl_xor_sync(0xffffffffu, bv, o), m2 = __shfl_xor_sync(0xffffffffu, m, o);
        const int i2 = __shfl_xor_sync(0xffffffffu, bi, o);
        if (v2 > bv || (v2 == bv && i2 < bi)) { bv = v2; bi = i2; m = m2; }
    }
    if (threadIdx.x == 0) out[blockIdx.x] = bi;
    if (!pout) return;
    float t = 0.0f;
    for (int b = threadIdx.x; b < parts; b += 32)
        if (p[b].w > 0.0f) t += p[b].w * __expf(p[b].z - m);
    for (int o = 16; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
    if (threadIdx.x == 0) pout[blockIdx.x] = 1.0f / t;
}

// NEOX rope over the first n_rot dims of each of H heads of D, in place, token blockIdx.y at position pos0 + y: pairs
// (i, i + n_rot/2), theta_i = pos * base^(-2i/n_rot) / factor_i (the angle in double: positions reach the thousands);
// neox 0: llama.cpp's NORM rope, pairs (2i, 2i + 1) (Llama, Mixtral, ERNIE)
// (dpos: the pass's first position read on the device - a CUDA graph's - added to pos0)
__global__ void k_rope(float* x, int H, int D, int n_rot, int pos0, double base, const float* __restrict__ factors,
                       const int* dpos = nullptr, int neox = 1) {
    float* xh = x + ((size_t) blockIdx.y * H + blockIdx.x) * D;
    const int pos = (dpos ? *dpos : 0) + pos0 + (int) blockIdx.y;
    const int half = n_rot / 2;
    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        double inv = pow(base, -2.0 * i / n_rot);
        if (factors) inv /= (double) factors[i];
        double s, c;
        sincos((double) pos * inv, &s, &c);
        const int ia = neox ? i : 2 * i, ib = neox ? i + half : 2 * i + 1;
        const float a = xh[ia], b = xh[ib];
        xh[ia] = (float) (a * c - b * s);
        xh[ib] = (float) (b * c + a * s);
    }
}

// base^(-2i/n_rot) / factor_i, i < n_rot / 2: k_rope's, once at the start
__global__ void k_rope_inv(double* __restrict__ inv, int n_rot, double base, const float* __restrict__ factors) {
    for (int i = threadIdx.x; i < n_rot / 2; i += blockDim.x)
        inv[i] = pow(base, -2.0 * i / n_rot) / (factors ? (double) factors[i] : 1.0);
}
// k_rope over a prompt token's heads of q and k at once (a block a token): an angle's sine and cosine, in FP64 a GPU
// computes slowly, once for all of them - the same numbers
__global__ void k_rope_heads(float* __restrict__ q, float* __restrict__ k, int Hq, int Hk, int D, int n_rot, int pos0,
                             const double* __restrict__ inv, int neox) {
    const int half = n_rot / 2, t = blockIdx.x;
    float *qt = q + (size_t) t * Hq * D, *kt = k + (size_t) t * Hk * D;
    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        double sn, cs;
        sincos((double) (pos0 + t) * inv[i], &sn, &cs);
        const int ia = neox ? i : 2 * i, ib = neox ? i + half : 2 * i + 1;
        for (int h = 0; h < Hq + Hk; ++h) {
            float* x = h < Hq ? qt + h * D : kt + (h - Hq) * D;
            const float a = x[ia], b = x[ib];
            x[ia] = (float) (a * cs - b * sn);
            x[ib] = (float) (b * cs + a * sn);
        }
    }
}

// MLA's rows of a prompt's token (a block): kva [T][R + rope] into the cache as strata::blocks writes them, the latent
// part normed and the rope key turned
__global__ void k_mla_kv(const float* __restrict__ kva, const float* __restrict__ w, float eps, __half* __restrict__ lat,
                         __half* __restrict__ key, int R, int rope, int pos0, int slots, const double* __restrict__ inv,
                         int neox) {
    const int t = blockIdx.x, slot = (pos0 + t) % slots, half = rope / 2;
    const float* x = kva + (size_t) t * (R + rope);
    float ss = 0.0f;
    for (int i = threadIdx.x; i < R; i += blockDim.x) ss += x[i] * x[i];
    ss = block_sum(ss);
    const float r = rsqrtf(ss / R + eps);
    for (int i = threadIdx.x; i < R; i += blockDim.x) lat[(size_t) slot * R + i] = __float2half(x[i] * r * w[i]);
    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        double sn, cs;
        sincos((double) (pos0 + t) * inv[i], &sn, &cs);
        const int ia = neox ? i : 2 * i, ib = neox ? i + half : 2 * i + 1;
        const float a = x[R + ia], b = x[R + ib];
        key[(size_t) slot * rope + ia] = __float2half((float) (a * cs - b * sn));
        key[(size_t) slot * rope + ib] = __float2half((float) (b * cs + a * sn));
    }
}
// MLA's queries of a prompt's token (a block), q [T][H][nope + rope], by head: qn [H][T][nope] FP16 (cuBLAS's columns)
// and q2 [H][T][rope], turned and scaled
__global__ void k_mla_q(const float* __restrict__ q, __half* __restrict__ qn, float* __restrict__ q2, int T, int H,
                        int nope, int rope, int pos0, float scale, const double* __restrict__ inv, int neox) {
    const int t = blockIdx.x, half = rope / 2, Dk = nope + rope;
    const float* x = q + (size_t) t * H * Dk;
    for (int i = threadIdx.x; i < H * nope; i += blockDim.x) {
        const int h = i / nope, d = i - h * nope;
        qn[((size_t) h * T + t) * nope + d] = __float2half(x[h * Dk + d]);
    }
    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        double sn, cs;
        sincos((double) (pos0 + t) * inv[i], &sn, &cs);
        const int ia = neox ? i : 2 * i, ib = neox ? i + half : 2 * i + 1;
        for (int h = 0; h < H; ++h) {
            const float a = x[h * Dk + nope + ia], b = x[h * Dk + nope + ib];
            float* o = q2 + ((size_t) h * T + t) * rope;
            o[ia] = (float) (a * cs - b * sn) * scale;
            o[ib] = (float) (b * cs + a * sn) * scale;
        }
    }
}
// [H][T][D] -> [T][H][D], a block a token
__global__ void k_heads_back(const float* __restrict__ x, float* __restrict__ y, int T, int H, int D) {
    const int t = blockIdx.x;
    for (int i = threadIdx.x; i < H * D; i += blockDim.x) {
        const int h = i / D;
        y[(size_t) t * H * D + i] = x[((size_t) h * T + t) * D + i - h * D];
    }
}

// k_rope's angles for a pass's T tokens, once for all its layers of a kind: tab[t * half + i] = (cos, sin), the same
// doubles k_rope computes
__global__ void k_rope_table(double2* __restrict__ tab, int T, int n_rot, int pos0, double base,
                             const float* __restrict__ factors, const int* dpos) {
    const int half = n_rot / 2, t = blockIdx.x;
    const int pos = (dpos ? *dpos : 0) + pos0 + t;
    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        double inv = pow(base, -2.0 * i / n_rot);
        if (factors) inv /= (double) factors[i];
        double sn, cs;
        sincos((double) pos * inv, &sn, &cs);
        tab[(size_t) t * half + i] = make_double2(cs, sn);
    }
}
// A decode pass's heads after q, k and v, in one launch (grid: Hq + 2 Hk heads x T tokens; blockDim as k_rms's):
// each head's norm (q_norm, k_norm, none for v) as k_rms, the rope of q and k from tab as k_rope, then k and v into
// the KV cache as k_store - the same expressions, so the same bits.  norms: bit 0 q's, 1 k's, 2 v's (Gemma 4 all
// three; a model without Q / K norms none); neox as k_rope's; qscale: the attention's scale, folded into q (1: none,
// Gemma 4's).
__global__ void k_qkv_post(float* __restrict__ q, float* __restrict__ k, float* __restrict__ v,
                           const float* __restrict__ wq, const float* __restrict__ wk, int Hq, int Hk, int D, float eps,
                           const double2* __restrict__ tab, int n_rot, __half* __restrict__ Kc, __half* __restrict__ Vc,
                           int pos0, int ring, const int* dpos, int norms = 7, int neox = 1, float qscale = 1.0f) { STRATA_PDL_ENTRY();
    const int hh = blockIdx.x, t = blockIdx.y;
    float* x;
    const float* w;
    int kind;   // 0 q, 1 k, 2 v
    if (hh < Hq) { x = q + ((size_t) t * Hq + hh) * D; w = wq; kind = 0; }
    else if (hh < Hq + Hk) { x = k + ((size_t) t * Hk + hh - Hq) * D; w = wk; kind = 1; }
    else { x = v + ((size_t) t * Hk + hh - Hq - Hk) * D; w = nullptr; kind = 2; }
    if ((norms >> kind) & 1) {   // (a block-uniform branch: block_sum's barriers are met by every thread)
        float ss = 0.0f;
        for (int i = threadIdx.x; i < D; i += blockDim.x) ss += x[i] * x[i];
        ss = block_sum(ss);
        const float r = rsqrtf(ss / D + eps) * 1.0f;
        for (int i = threadIdx.x; i < D; i += blockDim.x) x[i] = x[i] * r * (w ? w[i] : 1.0f);
        __syncthreads();
    }
    if (kind < 2) {
        const int half = n_rot / 2;
        for (int i = threadIdx.x; i < half; i += blockDim.x) {
            const double2 cs = tab[(size_t) t * half + i];
            const int ia = neox ? i : 2 * i, ib = neox ? i + half : 2 * i + 1;
            const float a = x[ia], b = x[ib];
            x[ia] = (float) (a * cs.x - b * cs.y);
            x[ib] = (float) (b * cs.x + a * cs.y);
        }
        __syncthreads();
        if (kind == 0 && qscale != 1.0f) {
            for (int i = threadIdx.x; i < D; i += blockDim.x) x[i] *= qscale;
            __syncthreads();
        }
    }
    if (kind > 0) {
        const int pos = (dpos ? *dpos : 0) + pos0 + t, n = Hk * D, kh = hh - Hq - (kind == 2 ? Hk : 0);
        __half* cache = kind == 1 ? Kc : Vc;
        for (int i = threadIdx.x; i < D; i += blockDim.x)
            cache[(size_t) (pos % ring) * n + (size_t) kh * D + i] = __float2half(x[i]);
    }
}

// the KV cache's rows for the chunk's tokens (token y at position pos0 + y, slot pos % ring): n floats each, to F16
__global__ void k_store(const float* __restrict__ x, __half* __restrict__ cache, int n, int pos0, int ring,
                        const int* dpos = nullptr) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int pos = (dpos ? *dpos : 0) + pos0 + (int) blockIdx.y;
    cache[(size_t) (pos % ring) * n + i] = __float2half(x[(size_t) blockIdx.y * n + i]);
}

// Attention, one query head of one token a block (grid: Hq x T): softmax(q . k_p) . v_p over the positions p the token
// sees - causal, and on a sliding layer the last `window` - with the softmax online (a running max and sum a warp, the
// warps merged at the end), so no scores are stored.  Scale 1; GQA: rep query heads a KV head; position p in slot
// p % ring.  D at most 32 * ADPL.
constexpr int ADPL = 16;
// a learned sink logit for the head (gpt-oss, Flint; null: none): one more term in the softmax's sum, with no value - so
// a row's output o / Lsum (its maximum M) becomes o f / (Lsum f + e^(sink - M')), M' = max(M, sink), f = e^(M - M')
__device__ __forceinline__ float sink_scale(const float* sinks, int h, float M, float Lsum) {
    if (!sinks) return 1.0f / Lsum;
    const float sk = sinks[h], M2 = fmaxf(M, sk), f = expf(M - M2);
    return f / (Lsum * f + expf(sk - M2));
}
__global__ void k_attn(const float* __restrict__ q, const __half* __restrict__ K, const __half* __restrict__ V,
                       float* __restrict__ out, int Hq, int Hk, int D, int rep, int pos0, int window, int ring,
                       int kv_last = 0x7fffffff, int span_lo = -1, int span_hi = -1, int nsplit = 1,
                       float* __restrict__ part = nullptr, const int* dpos = nullptr,
                       const float* __restrict__ sinks = nullptr) {
    __shared__ float sm[32], sl[32];
    extern __shared__ float sacc[];   // [warps][D]
    const int h = blockIdx.x, t = blockIdx.y, kh = h / rep, pos = (dpos ? *dpos : 0) + pos0 + t;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    const int lo = window > 0 ? max(0, pos - window + 1) : 0;
    const float* qh = q + ((size_t) t * Hq + h) * D;
    float qd[ADPL], acc[ADPL];
#pragma unroll
    for (int i = 0; i < ADPL; ++i) {
        const int d = lane + 32 * i;
        qd[i] = d < D ? qh[d] : 0.0f;
        acc[i] = 0.0f;
    }
    float m = -INFINITY, l = 0.0f;
    int hi = min(pos, kv_last);   // (the MTP drafter: queries past the target's last position, keys up to it)
    // an image's tokens see each other both ways on the sliding layers (llama.cpp's LLAMA_NON_CAUSAL_TYPE_SWA_ONLY,
    // HF's use_bidirectional_attention "vision"); the full layers stay causal
    if (window > 0 && pos >= span_lo && pos <= span_hi) hi = span_hi;
    int p0 = lo;
    if (nsplit > 1) {   // (split z of the keys: its partial sums to part, k_attn_merge adds the splits up)
        const int len = hi - lo + 1, per = (len + nsplit - 1) / nsplit;
        p0 = lo + (int) blockIdx.z * per;
        hi = min(hi, p0 + per - 1);
    }
    for (int p = p0 + warp; p <= hi; p += nw) {
        const size_t row = ((size_t) (p % ring) * Hk + kh) * D;
        float sc = 0.0f;
#pragma unroll
        for (int i = 0; i < ADPL; ++i) {
            const int d = lane + 32 * i;
            if (d < D) sc += qd[i] * __half2float(K[row + d]);
        }
        sc = warp_sum(sc);
        const float mn = fmaxf(m, sc), corr = expf(m - mn), e = expf(sc - mn);
        l = l * corr + e;
#pragma unroll
        for (int i = 0; i < ADPL; ++i) {
            const int d = lane + 32 * i;
            if (d < D) acc[i] = acc[i] * corr + e * __half2float(V[row + d]);
        }
        m = mn;
    }
    if (lane == 0) { sm[warp] = m; sl[warp] = l; }
#pragma unroll
    for (int i = 0; i < ADPL; ++i) {
        const int d = lane + 32 * i;
        if (d < D) sacc[warp * D + d] = acc[i];
    }
    __syncthreads();
    float M = -INFINITY;
    for (int w = 0; w < nw; ++w) M = fmaxf(M, sm[w]);
    float Lsum = 0.0f;
    for (int w = 0; w < nw; ++w) if (sl[w] > 0.0f) Lsum += sl[w] * expf(sm[w] - M);
    if (part) {
        float* pp = part + (((size_t) t * Hq + h) * nsplit + blockIdx.z) * (D + 2);
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            float o = 0.0f;
            for (int w = 0; w < nw; ++w) if (sl[w] > 0.0f) o += sacc[w * D + d] * expf(sm[w] - M);
            pp[d] = o;
        }
        if (threadIdx.x == 0) { pp[D] = M; pp[D + 1] = Lsum; }
        return;
    }
    const float inv = sink_scale(sinks, h, M, Lsum);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float o = 0.0f;
        for (int w = 0; w < nw; ++w) if (sl[w] > 0.0f) o += sacc[w * D + d] * expf(sm[w] - M);
        out[((size_t) t * Hq + h) * D + d] = o * inv;
    }
}

// A decode pass's attention (k_attn's results, its sums in another order): a warp takes 32 keys at a time, a key a lane,
// so a score is one lane's dot product (the key row read 16 bytes at a time, the query from shared memory) instead of
// a warp's sum a key, then the 32 weights go over the values a lane owning D / 32 of them.  4 warps a block; with
// nsplit > 1 the block's split of the keys, its partial sums to part as k_attn's.
template <int D>
__global__ void __launch_bounds__(128) k_attn_dec(const float* __restrict__ q, const __half* __restrict__ K,
                                                  const __half* __restrict__ V, float* __restrict__ out, int Hq, int Hk,
                                                  int rep, int pos0, int window, int ring, int nsplit,
                                                  float* __restrict__ part, const int* dpos,
                                                  const float* __restrict__ sinks = nullptr) {
    constexpr int DPL = D / 32, NW = 4;
    __shared__ float qs[D];
    __shared__ float sm[NW], sl[NW];
    __shared__ float sacc[NW][D];
    const int h = blockIdx.x, t = blockIdx.y, kh = h / rep;
    const int pos = (dpos ? *dpos : 0) + pos0 + t;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const float* qh = q + ((size_t) t * Hq + h) * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) qs[d] = qh[d];
    __syncthreads();
    int lo = window > 0 ? max(0, pos - window + 1) : 0, hi = pos;
    if (nsplit > 1) {
        const int len = hi - lo + 1, per = (len + nsplit - 1) / nsplit;
        lo = lo + (int) blockIdx.z * per;
        hi = min(hi, lo + per - 1);
    }
    const size_t rs = (size_t) Hk * D;
    float m = -INFINITY, l = 0.0f, acc[DPL];
#pragma unroll
    for (int i = 0; i < DPL; ++i) acc[i] = 0.0f;
    for (int b = lo + warp * 32; b <= hi; b += NW * 32) {
        const int p = b + lane;
        float sc = -INFINITY;
        if (p <= hi) {
            const __half* kr = K + (size_t) (p % ring) * rs + (size_t) kh * D;
            float a = 0.0f;
#pragma unroll 4
            for (int d = 0; d < D; d += 8) {
                const uint4 u = __ldg((const uint4*) (kr + d));
                const __half2* h2 = (const __half2*) &u;
#pragma unroll
                for (int k2 = 0; k2 < 4; ++k2) {
                    const float2 f = __half22float2(h2[k2]);
                    a = fmaf(qs[d + 2 * k2], f.x, a);
                    a = fmaf(qs[d + 2 * k2 + 1], f.y, a);
                }
            }
            sc = a;
        }
        float mx = sc;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        const float mn = fmaxf(m, mx), corr = expf(m - mn);
        const float e = p <= hi ? expf(sc - mn) : 0.0f;
        float es = e;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) es += __shfl_xor_sync(0xffffffffu, es, o);
        l = l * corr + es;
#pragma unroll
        for (int i = 0; i < DPL; ++i) acc[i] *= corr;
        const int nk = min(32, hi - b + 1);
        for (int j = 0; j < nk; ++j) {
            const float w = __shfl_sync(0xffffffffu, e, j);
            const __half* vr = V + (size_t) ((b + j) % ring) * rs + (size_t) kh * D + lane * DPL;
#pragma unroll
            for (int c8 = 0; c8 < DPL; c8 += 8) {
                const uint4 u = __ldg((const uint4*) (vr + c8));
                const __half2* h2 = (const __half2*) &u;
#pragma unroll
                for (int k2 = 0; k2 < 4; ++k2) {
                    const float2 f = __half22float2(h2[k2]);
                    acc[c8 + 2 * k2] = fmaf(w, f.x, acc[c8 + 2 * k2]);
                    acc[c8 + 2 * k2 + 1] = fmaf(w, f.y, acc[c8 + 2 * k2 + 1]);
                }
            }
        }
        m = mn;
    }
    if (lane == 0) { sm[warp] = m; sl[warp] = l; }
#pragma unroll
    for (int i = 0; i < DPL; ++i) sacc[warp][lane * DPL + i] = acc[i];
    __syncthreads();
    float M = -INFINITY;
    for (int w = 0; w < NW; ++w) if (sl[w] > 0.0f) M = fmaxf(M, sm[w]);
    float Lsum = 0.0f;
    for (int w = 0; w < NW; ++w) if (sl[w] > 0.0f) Lsum += sl[w] * expf(sm[w] - M);
    float* dst = part ? part + (((size_t) t * Hq + h) * nsplit + blockIdx.z) * (D + 2) : out + ((size_t) t * Hq + h) * D;
    const float inv = part ? 1.0f : sink_scale(sinks, h, M, Lsum);   // (splits: the merge adds the sink)
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float o = 0.0f;
        for (int w = 0; w < NW; ++w) if (sl[w] > 0.0f) o += sacc[w][d] * expf(sm[w] - M);
        dst[d] = o * inv;
    }
    if (part && threadIdx.x == 0) { dst[D] = M; dst[D + 1] = Lsum; }
}

// k_attn's splits of a (head, token) summed: the outputs and sums scaled to the largest maximum
__global__ void k_attn_merge(const float* __restrict__ part, float* __restrict__ out, int Hq, int D, int nsplit,
                             const float* __restrict__ sinks = nullptr) { STRATA_PDL_ENTRY();
    const int h = blockIdx.x, t = blockIdx.y;
    const float* pp = part + ((size_t) t * Hq + h) * nsplit * (D + 2);
    float M = -INFINITY;
    for (int z = 0; z < nsplit; ++z)
        if (pp[(size_t) z * (D + 2) + D + 1] > 0.0f) M = fmaxf(M, pp[(size_t) z * (D + 2) + D]);
    float L = 0.0f;
    for (int z = 0; z < nsplit; ++z) {
        const float* q = pp + (size_t) z * (D + 2);
        if (q[D + 1] > 0.0f) L += q[D + 1] * expf(q[D] - M);
    }
    const float inv = sink_scale(sinks, h, M, L);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float o = 0.0f;
        for (int z = 0; z < nsplit; ++z) {
            const float* q = pp + (size_t) z * (D + 2);
            if (q[D + 1] > 0.0f) o += q[d] * expf(q[D] - M);
        }
        out[((size_t) t * Hq + h) * D + d] = o * inv;
    }
}

// dst row i = src row rows[i] (n wide)
__global__ void k_gather(const float* __restrict__ src, const int* __restrict__ rows, float* __restrict__ dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[(size_t) blockIdx.y * n + i] = src[(size_t) rows[blockIdx.y] * n + i];
}
// dst row rows[i] += w[i] * src row i (n wide; a row at most once a call)
__global__ void k_scatter_add(const float* __restrict__ src, const int* __restrict__ rows, const float* __restrict__ w,
                              float* __restrict__ dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[(size_t) rows[blockIdx.y] * n + i] += w[blockIdx.y] * src[(size_t) blockIdx.y * n + i];
}
// y = silu(g) * u
__global__ void k_silu_mul(const float* g, const float* u, float* y, int n) { STRATA_PDL_ENTRY();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = g[i] / (1.0f + expf(-g[i])) * u[i];
}

// fused gate | up rows of 2f: y row = act(gate) * up (f wide); act GELU (tanh form) or, silu, SiLU
__global__ void k_gelu_mul_fused(const float* __restrict__ gu, float* __restrict__ y, int f, int silu = 0) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= f) return;
    const float* r = gu + (size_t) blockIdx.y * 2 * f;
    const float g = r[i];
    y[(size_t) blockIdx.y * f + i] = (silu ? g / (1.0f + expf(-g)) : gelu_tanh(g)) * r[f + i];
}

// y = W x for F32 / F16 / BF16 weights (rows of n_in), a warp a row
template <typename T>
__device__ __forceinline__ float to_f(T v);
template <> __device__ __forceinline__ float to_f<float>(float v) { return v; }
template <> __device__ __forceinline__ float to_f<__half>(__half v) { return __half2float(v); }
template <> __device__ __forceinline__ float to_f<__nv_bfloat16>(__nv_bfloat16 v) { return __bfloat162float(v); }
template <typename T>
__global__ void k_mv_plain(const T* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int n_in,
                           int n_out) {
    const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= n_out) return;
    const T* wr = w + (size_t) row * n_in;
    float s = 0.0f;
    for (int i = lane; i < n_in; i += 32) s += to_f(wr[i]) * x[i];
    s = warp_sum(s);
    if (lane == 0) y[row] = s;
}

// x moved by a millionth, up or down (MANTISSA_G4_CHECK)
__global__ void k_nudge(const float* __restrict__ x, float* __restrict__ y, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = x[i] * ((((unsigned) i * 2654435761u) >> 31) ? 1.000001f : 0.999999f);
}
// out[0] = max |a - b|, out[1] = max |b|, out[2] += NaNs in a (MANTISSA_G4_CHECK; out zeroed first)
__global__ void k_cmp(const float* __restrict__ a, const float* __restrict__ b, size_t n, float* out) {
    float d = 0.0f, m = 0.0f, nan = 0.0f;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        const float x = a[i], y = b[i];
        if (x != x) { nan += 1.0f; continue; }
        d = fmaxf(d, fabsf(x - y));
        m = fmaxf(m, fabsf(y));
    }
    atomicMax((int*) &out[0], __float_as_int(d));   // (non-negative floats order as their bits)
    atomicMax((int*) &out[1], __float_as_int(m));
    if (nan > 0.0f) atomicAdd(&out[2], nan);
}
// y = x rounded to FP16 and back (the attention check's queries, as k_attn_tc reads them)
__global__ void k_round_f16(const float* __restrict__ x, float* __restrict__ y, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __half2float(__float2half(x[i]));
}
// MMQ's bounds for a product over r rows at b + 2r: {0, r}
__global__ void k_bounds(int32_t* b, int n) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < n) { b[2 * r] = 0; b[2 * r + 1] = r; }
}
// x (n floats) to FP16 / BF16 (a plain weight's columns for cuBLAS)
__global__ void k_to_f16(const float* __restrict__ x, __half* __restrict__ y, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2half(x[i]);
}
__global__ void k_to_bf16(const float* __restrict__ x, __nv_bfloat16* __restrict__ y, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2bfloat16(x[i]);
}

// A prompt pass's attention on tensor cores (WMMA, FP16 products, FP32 sums): a block 16 tokens of one query head, its
// 4 warps a 16-key tile each of a 64-key step.  Two passes over the keys the tokens see: the rows' max and sum of
// exp, then O = (exp(s - max) / sum) V - so O stays in the warps' accumulators with no rescaling.  The same causal
// and sliding-window rule as k_attn (scale 1, GQA, position p in slot p % ring).  The keys and values are the FP16
// cache's; a query is split into two FP16 halves, q = hi + lo, and both multiplied (Gemma 4's scores, at scale 1,
// reach the hundreds: one FP16 query moves them by tenths).  Heads of D in steps of up to 256 columns.  Shared memory:
// Q hi and lo [16][D], a K / V tile [64][256], the scores [16][64] and the weights [16][64].
constexpr int AQ = 16, AK = 64;
static size_t attn_tc_smem(int D) {
    const int dc = D < 256 ? D : 256;
    return (size_t) 2 * AQ * D * 2 + (size_t) AK * dc * 2 + (size_t) AQ * AK * 4 + (size_t) AQ * AK * 2;
}
template <int D>
__global__ void __launch_bounds__(128) k_attn_tc(const float* __restrict__ q, const __half* __restrict__ K,
                                                 const __half* __restrict__ V, float* __restrict__ out, int T, int Hq,
                                                 int Hk, int rep, int pos0, int window, int ring,
                                                 const float* __restrict__ sinks = nullptr) {
    namespace w = nvcuda::wmma;
    static_assert(D % 64 == 0, "D a multiple of 64");
    constexpr int DC = D < 256 ? D : 256, NCH = D / DC;   // the columns a K / V tile holds, the tiles a step
    constexpr int NT = D / 64;                            // a warp's 16-column tiles of O: tile j*4 + warp
    extern __shared__ __align__(128) unsigned char smem[];
    __half* Qh = (__half*) smem;
    __half* Ql = Qh + AQ * D;
    __half* KV = Ql + AQ * D;
    float* S = (float*) (KV + AK * DC);
    __half* P = (__half*) (S + AQ * AK);
    __shared__ float row_m[AQ], row_l[AQ];
    const int h = blockIdx.y, kh = h / rep, t0 = blockIdx.x * AQ, tid = threadIdx.x, warp = tid >> 5;
    const int nq = min(AQ, T - t0);
    for (int i = tid; i < AQ * D; i += 128) {
        const int r = i / D, d = i - r * D;
        const float v = r < nq ? q[((size_t) (t0 + r) * Hq + h) * D + d] : 0.0f;
        const __half hi = __float2half(v);
        Qh[i] = hi;
        Ql[i] = __float2half(v - __half2float(hi));
    }
    if (tid < AQ) { row_m[tid] = -INFINITY; row_l[tid] = 0.0f; }
    const int hi = pos0 + t0 + nq - 1, lo = window > 0 ? max(0, pos0 + t0 - window + 1) : 0;
    // columns [c DC, c DC + DC) of a 64-key tile (positions kb .. kb + 63, none past hi) of K or V into KV
    auto load_tile = [&](const __half* src, int kb, int ch) {
        constexpr int C = DC / 8;   // 16-byte pieces a row
        for (int i = tid; i < AK * C; i += 128) {
            const int r = i / C, cc = i - r * C, p = kb + r;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (p <= hi) v = ((const uint4*) (src + ((size_t) (p % ring) * Hk + kh) * D + ch * DC))[cc];
            ((uint4*) KV)[i] = v;
        }
    };
    w::fragment<w::accumulator, 16, 16, 16, float> o[NT];
#pragma unroll
    for (int j = 0; j < NT; ++j) w::fill_fragment(o[j], 0.0f);
    for (int pass = 0; pass < 2; ++pass) {
        for (int kb = lo; kb <= hi; kb += AK) {
            {   // this warp's scores: the 16 tokens x keys kb + 16 warp ..
                w::fragment<w::accumulator, 16, 16, 16, float> sc;
                w::fill_fragment(sc, 0.0f);
                for (int ch = 0; ch < NCH; ++ch) {
                    __syncthreads();
                    load_tile(K, kb, ch);
                    __syncthreads();
#pragma unroll 4
                    for (int d0 = 0; d0 < DC; d0 += 16) {
                        w::fragment<w::matrix_a, 16, 16, 16, __half, w::row_major> ah, al;
                        w::fragment<w::matrix_b, 16, 16, 16, __half, w::col_major> b;
                        w::load_matrix_sync(ah, Qh + ch * DC + d0, D);
                        w::load_matrix_sync(al, Ql + ch * DC + d0, D);
                        w::load_matrix_sync(b, KV + (size_t) warp * 16 * DC + d0, DC);
                        w::mma_sync(sc, ah, b, sc);
                        w::mma_sync(sc, al, b, sc);
                    }
                }
                w::store_matrix_sync(S + warp * 16, sc, AK, w::mem_row_major);
            }
            __syncthreads();
            {   // 8 threads a row, 8 keys each (a row's threads in one warp)
                const int r = tid >> 3, c0 = (tid & 7) * 8, qp = pos0 + t0 + r;
                const int klo = window > 0 ? qp - window + 1 : 0;
                float v[8], mx = -INFINITY;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int kp = kb + c0 + j;
                    const bool ok = r < nq && kp <= qp && kp >= klo;
                    v[j] = ok ? S[r * AK + c0 + j] : -INFINITY;
                    mx = fmaxf(mx, v[j]);
                }
                if (pass == 0) {
                    const float m_old = row_m[r];
#pragma unroll
                    for (int o2 = 1; o2 < 8; o2 <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o2));
                    const float m_new = fmaxf(m_old, mx);
                    float sum = 0.0f;
                    if (m_new > -INFINITY)
#pragma unroll
                        for (int j = 0; j < 8; ++j) sum += v[j] > -INFINITY ? expf(v[j] - m_new) : 0.0f;
#pragma unroll
                    for (int o2 = 1; o2 < 8; o2 <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o2);
                    if ((tid & 7) == 0) {
                        row_l[r] = (m_old > -INFINITY ? row_l[r] * expf(m_old - m_new) : 0.0f) + sum;
                        row_m[r] = m_new;
                    }
                } else {
                    const float m = row_m[r], inv = row_l[r] > 0.0f ? 1.0f / row_l[r] : 0.0f;
#pragma unroll
                    for (int j = 0; j < 8; ++j)
                        P[r * AK + c0 + j] = __float2half(v[j] > -INFINITY ? expf(v[j] - m) * inv : 0.0f);
                }
            }
            if (pass == 1) {
#pragma unroll
                for (int ch = 0; ch < NCH; ++ch) {
                    __syncthreads();
                    load_tile(V, kb, ch);
                    __syncthreads();
#pragma unroll
                    for (int jj = 0; jj < DC / 64; ++jj) {
                        const int j = ch * (DC / 64) + jj, col = (jj * 4 + warp) * 16;   // (col within the tile)
#pragma unroll
                        for (int k0 = 0; k0 < AK; k0 += 16) {
                            w::fragment<w::matrix_a, 16, 16, 16, __half, w::row_major> a;
                            w::fragment<w::matrix_b, 16, 16, 16, __half, w::row_major> b;
                            w::load_matrix_sync(a, P + k0, AK);
                            w::load_matrix_sync(b, KV + (size_t) k0 * DC + col, DC);
                            w::mma_sync(o[j], a, b, o[j]);
                        }
                    }
                }
            }
            __syncthreads();
        }
        if (pass == 0 && sinks) {   // (the sink: one more term in each row's sum, so pass 1's weights hold it)
            if (tid < AQ) {
                const float m0 = row_m[tid], sk = sinks[h], mn = fmaxf(m0, sk);
                row_l[tid] = (m0 > -INFINITY ? row_l[tid] * expf(m0 - mn) : 0.0f) + expf(sk - mn);
                row_m[tid] = mn;
            }
            __syncthreads();
        }
    }
    float* Os = (float*) KV;   // [16][D] floats: the K / V tile's bytes, or Q's when D is 512
    if (AQ * D * 4 > AK * DC * 2) Os = (float*) Qh;
    __syncthreads();
#pragma unroll
    for (int j = 0; j < NT; ++j) {
        const int ch = j / (DC / 64), jj = j % (DC / 64);
        w::store_matrix_sync(Os + ch * DC + (jj * 4 + warp) * 16, o[j], D, w::mem_row_major);
    }
    __syncthreads();
    for (int i = tid; i < nq * D; i += 128) {
        const int r = i / D, d = i - r * D;
        out[((size_t) (t0 + r) * Hq + h) * D + d] = Os[i];
    }
}

static unsigned nblk(int n) { return (unsigned) ((n + TB - 1) / TB); }

// ---- the model -------------------------------------------------------------------------------------------------

struct Cfg {
    int n_embd = 0, n_layers = 0, n_head = 0, window = 0, head_full = 0, head_swa = 0, rot_full = 0, rot_swa = 0;
    int n_expert = 0, n_used = 0, n_ff = 0, n_ff_exp = 0, n_vocab = 0;
    double base_full = 0, base_swa = 0;
    float eps = 1e-6f, softcap = 0;
    // Gemma 4 (its norms around every block, the dense MLP beside the experts, GELU, the scaled embedding) or a plain
    // mixture-of-experts transformer (Qwen3-MoE: pre-norms only, SwiGLU experts, the attention through the shared GQA
    // block - src/blocks)
    bool gemma = true, silu = false, norm_topk = true, sigmoid = false;
    float w_scale = 1.0f;   // the routed experts' sum scaled (expert_weights_scale)
    int n_group = 0, n_group_used = 0;   // a sigmoid router's groups (ModelSpec's FfnSpec::n_group)
    float emb_scale = 1.0f;
    std::vector<int> n_head_kv;
    std::vector<bool> swa;
};

// a weight on the GPU: its bytes as stored, or (a type native_mmvq has no kernel for) F16
struct DW {
    const void* p = nullptr;
    int type = -1, n_in = 0, n_out = 0;
    bool tiles = false;   // (head_passes.cuh's layout, not the file's)
};

struct Layer {
    DW q, k, v, o, gate, up, down, router;
    const float *attn_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr, *post_attn = nullptr, *ffn_norm = nullptr,
                *post_ffw = nullptr, *post_ffw1 = nullptr, *post_ffw2 = nullptr, *pre_ffw2 = nullptr, *sinks = nullptr,
                *router_scale = nullptr, *out_scale = nullptr;
    std::vector<float> down_scale;          // per expert, on the host (the experts' weights are summed there)
    bool has_v = false, swa = false;
    int Hk = 0, D = 0;
    // the engine's own attention for a model other than Gemma 4 (ModelSpec's AttnSpec): which of q, k, v are normed
    // (k_qkv_post's bits; Gemma 4 all three), the rope's style and rotated dims (0: none on this layer), the scale
    // folded into q (Gemma 4's 1)
    int norms = 7, neox = 1, rot = 0;
    float qscale = 1.0f;
    std::vector<uint8_t> host_own;          // the experts as this engine lays them out, when not pinned and not the file's
    // a plain MoE model's other layers: a dense FFN (DeepSeek's first layers; gate / up / down above), shared experts
    // beside the routed ones (one dense SwiGLU, n_shared x n_ff_shexp wide), a router bias that only picks (exp_probs_b),
    // and MLA attention (DeepSeek V2 / V3, GLM-4.7-Flash: the block's weights and its latent cache)
    bool dense = false, mla = false;
    DW shg, shu, shd;
    std::vector<float> exp_bias;
    strata::blocks::MlaWeights mw;
    strata::blocks::MlaCache mc;
    // experts: [n_expert] x (gate_up bytes, down bytes), in pinned host memory
    int gu_type = -1, dn_type = -1;
    size_t gu_bytes = 0, dn_bytes = 0;
    size_t slot_need = 0;   // a cache slot's bytes for one of its experts (MMQ's padding included)
    size_t dn_off = 0;            // where down starts in a cache slot: past gate/up and its MMQ padding
    size_t grp_stride = 0;        // from an expert to the next in a group's launch, whole blocks of both types; 0: no groups
    uint8_t* host_gu = nullptr;   // n_expert * gu_bytes
    uint8_t* host_dn = nullptr;
    bool pinned = false;
    bool cpu_ok = true;   // the CPU lane computes this layer's experts (its types have a CPU kernel); else the GPU
                          // reads the ones off the card in place over PCIe
    __half *Kc = nullptr, *Vc = nullptr;
    int slots = 0;
};

// A model in one GGUF file or split in several (unsloth's "-00001-of-00002.gguf"): the metadata of the first, every
// part's tensors by name, each tensor's bytes in its own part's mapping.
class Gguf {
public:
    explicit Gguf(const std::string& path) {
        parts_.push_back(std::make_unique<strata::GgufFile>(path));
        const strata::MetaValue* n = parts_[0]->get("split.count");
        const int count = n && n->is_num() ? (int) n->num() : 1;
        static const std::regex shard(R"(^(.*-)(\d{5})(-of-)(\d{5})(\.gguf)$)");
        std::smatch m;
        if (count > 1) {
            if (!std::regex_match(path, m, shard) || std::stoi(m[2].str()) != 1 || std::stoi(m[4].str()) != count)
                die(path + ": the first part of " + std::to_string(count) + " (a name ending -00001-of-" + std::to_string(count) +
                    ".gguf) opens the model");
            for (int i = 2; i <= count; ++i) {
                char num[16];
                std::snprintf(num, sizeof num, "%05d", i);
                parts_.push_back(std::make_unique<strata::GgufFile>(m[1].str() + num + m[3].str() + m[4].str() + m[5].str()));
            }
        }
        for (size_t i = 0; i < parts_.size(); ++i)
            for (const auto& t : parts_[i]->tensors()) {
                if (!by_name_.emplace(t.name, &t).second) die(path + ": tensor " + t.name + " in two parts");
                part_of_[&t] = (int) i;
            }
    }
    // another file's tensors beside the model's (an MTP-only GGUF: the nextn block apart from a trunk quantized without
    // it); a name the model already has stays the model's.  Its metadata is read through the file returned.
    const strata::GgufFile& add_part(const std::string& path) {
        parts_.push_back(std::make_unique<strata::GgufFile>(path));
        const int i = (int) parts_.size() - 1;
        for (const auto& t : parts_[i]->tensors())
            if (by_name_.emplace(t.name, &t).second) part_of_[&t] = i;
        return *parts_[i];
    }
    const strata::TensorInfo* find(const std::string& name) const {
        auto it = by_name_.find(name);
        return it == by_name_.end() ? nullptr : it->second;
    }
    const uint8_t* tensor_data(const strata::TensorInfo& t) const { return parts_[part_of_.at(&t)]->tensor_data(t); }
    const strata::MetaValue* get(const std::string& key) const { return parts_[0]->get(key); }
    bool get_full(const std::string& key, strata::MetaValue& v) const { return parts_[0]->get_full(key, v); }
    size_t parts() const { return parts_.size(); }
    const strata::GgufFile& first() const { return *parts_[0]; }
    std::vector<const strata::GgufFile*> others() const {
        std::vector<const strata::GgufFile*> v;
        for (size_t i = 1; i < parts_.size(); ++i) v.push_back(parts_[i].get());
        return v;
    }

private:
    std::vector<std::unique_ptr<strata::GgufFile>> parts_;
    std::unordered_map<std::string, const strata::TensorInfo*> by_name_;
    std::unordered_map<const strata::TensorInfo*, int> part_of_;
};

static int meta_i(const Gguf& g, const std::string& key, long dflt = -1) {
    const strata::MetaValue* v = g.get(key);
    if (!v || !v->is_num()) {
        if (dflt < 0) die("missing metadata " + key);
        return (int) dflt;
    }
    return (int) v->num();
}
static double meta_f(const Gguf& g, const std::string& key, double dflt = NAN) {
    const strata::MetaValue* v = g.get(key);
    if (!v || !v->is_num()) {
        if (std::isnan(dflt)) die("missing metadata " + key);
        return dflt;
    }
    return v->num();
}

// a row of a tensor, dequantized on the host (the embedding of a token)
static bool dequant_row(int type, const uint8_t* p, int n, float* out) {
    using namespace strata;
    auto blocks = [&](int be, int bb, void (*f)(const uint8_t*, float*)) {
        for (int b = 0; b < n / be; ++b) f(p + (size_t) b * bb, out + (size_t) b * be);
    };
    switch (type) {
    case 0: dequantize_f32(p, out, n); return true;
    case 1: dequantize_f16(p, out, n); return true;
    case 30: dequantize_bf16(p, out, n); return true;
    case 2: blocks(32, 18, dequantize_q4_0); return true;
    case 6: blocks(32, 22, dequantize_q5_0); return true;
    case 8: blocks(32, 34, dequantize_q8_0); return true;
    case 20: blocks(32, 18, dequantize_iq4_nl); return true;
    case 11: blocks(256, 110, dequantize_q3_K); return true;
    case 12: blocks(256, 144, dequantize_q4_K); return true;
    case 13: blocks(256, 176, dequantize_q5_K); return true;
    case 14: blocks(256, 210, dequantize_q6_K); return true;
    case 23: blocks(256, 136, dequantize_iq4_xs); return true;
    case 3:
    case 7: {   // Q4_1 / Q5_1: d * code + m
        const int bb = type == 3 ? 20 : 24;
        for (int b = 0; b < n / 32; ++b) {
            const uint8_t* blk = p + (size_t) b * bb;
            const float d = fp16_to_fp32(read_u16(blk)), m = fp16_to_fp32(read_u16(blk + 2));
            uint32_t qh = 0;
            if (type == 7) std::memcpy(&qh, blk + 4, 4);
            const uint8_t* qs = blk + (type == 3 ? 4 : 8);
            for (int j = 0; j < 16; ++j) {
                int a = qs[j] & 0xF, c = qs[j] >> 4;
                if (type == 7) { a |= ((qh >> j) & 1) << 4; c |= ((qh >> (j + 16)) & 1) << 4; }
                out[b * 32 + j] = d * a + m;
                out[b * 32 + j + 16] = d * c + m;
            }
        }
        return true;
    }
    default: return false;
    }
}

static int block_elems(int type) {
    int e = 0, b = 0;
    return strata::block_geometry((uint32_t) type, e, b) ? e : 0;
}

// ---- the decode's experts with no stop on the host (Engine::dev_pass) ---------------------------------------------
// A pass of up to cpu_max_t tokens picks its experts on the GPU (k_route_dev), computes the ones in the cache in one
// grouped launch (native_expert_grouped) and hands the others to the CPU lane through mapped host memory: the bell
// below, which a host thread (Engine::bell_serve) waits on while the GPU goes on.  k_moe_mix then waits for the
// CPU's rows - only when the pass had any - and sums each token's experts.  No layer waits for the host, so the CPU
// computes a layer's missing experts while the GPU runs the cached ones, and nothing is launched from the host
// between a layer's router and its experts.  (Basalt's hand-off, jesdga95/basalt src/models/gemma4/experts.cpp, MIT.)
struct Bell {
    alignas(64) uint32_t ring;    // 1 once a layer's choices and inputs are out, for the host
    uint32_t ticket, T, layer;
    alignas(64) uint32_t done;    // the ticket, once the host's rows are in
    uint32_t abort;               // non-zero: every wait gives up
};
constexpr int kRouteMaxE = 256;

__device__ __forceinline__ uint32_t vload(const uint32_t* p) { return *(const volatile uint32_t*) p; }
__device__ __forceinline__ void vstore(uint32_t* p, uint32_t v) { *(volatile uint32_t*) p = v; }

// One block of 256 threads.  For each token: the top K of the router's NE logits (ties: the lower index, as the
// host's stable order), softmax over them (over all with !norm_topk) times the expert's down scale and wsc.  A sigmoid
// router (sigmoid: DeepSeek V3, GLM, Flint, Ling) picks by sigmoid(logit) + ebias[e] (ebias: exp_probs_b, or null),
// only among the n_group_used groups of NE / n_group experts whose two best such scores sum highest (n_group > 1:
// DeepSeek V3's group-limited routing, as llama.cpp's build_moe_ffn), and weighs a pick by its sigmoid without the
// bias, over the picks' sum (norm_topk; at least 2^-14, llama.cpp's clamp).  Then the
// pairs (token t, rank j) = p = t K + j go to the GPU (pgpu[p] = 1) when their expert is in the cache (tab != 0), or
// all of them in a layer the CPU lane does not compute (pcie: the GPU reads those off the card from mapped host memory
// over PCIe).  The GPU's grouped by expert in expert order (gptr / gdptr its gate-up and down rows), each group's entries in pair order
// (ent_tok = t, ent_dst = p); toff[t] = whether token t has a pair on the CPU.  When any has, the choices (-1 where
// the GPU's), the weights and the experts' inputs z go out to the host and the bell rings.  log gets the choices
// (the cache learns from them after the pass).
// list2 != 0: the experts read over PCIe are a second list of groups, its pointers and starts from index list2 on (ng[1] of them), so
// that the cached experts do not wait for it; the first nstage point at the staging slots (stage, stage_slot bytes
// each) that k_stage_experts fills from host memory - sid their experts, ng[2] how many - and any past them are read
// in place.
__device__ __forceinline__ float route_sig(float x) { return 1.0f / (1.0f + expf(-x)); }

// The mover's side of a decode pass (Engine::move_serve): the GPU asks for experts here, in mapped host memory, and a
// host thread copies them into slots of VRAM with the copy engine, which takes none of the GPU's cores.  split_*: the
// layer being picked needs them and waits, those guessed and still on their way too; ahead_*: a guess for the next one.
// A tag that changed is a request.
constexpr int kMoveMax = 16, kMoveCounts = 6;
struct Moves {
    alignas(64) uint32_t split_tag, split_layer, split_n, ahead_tag, ahead_layer, ahead_n;
    uint32_t picked;                              // the last layer picked + 1: guesses for it are late
    alignas(64) int32_t split_e[kMoveMax];
    int32_t split_at[kMoveMax];                   // (slots)
    uint32_t split_want[kMoveMax];                // (the tag each is waited for with)
    alignas(64) int32_t ahead_e[kMoveMax];
    int32_t ahead_at[kMoveMax];
    alignas(64) float cost[4];                    // us a layer and us a MB: the CPU's, then the copies' (LineFit)
};
// Slot i is at base + i slot; what was last asked for has landed in it once got[i], which the copy engine writes after
// the expert, is want[i].  count: guesses asked for, landed and used, still on their way and waited for, the picked
// layer's own, waits given up, and the waits' 1024s of clocks.
struct Mover {
    unsigned long long base = 0;
    size_t slot = 0;
    int n = 0;
    uint32_t *want = nullptr, *got = nullptr, *tag = nullptr;   // (tag: the splits' last, the guesses')
    unsigned long long* count = nullptr;
    Moves* mail = nullptr;
};
// The next layer's likely experts, picked and asked for by the route's second block: al the guessed logits, tab that
// layer's row of the table, atab the same with the experts asked for in it, at most n in the slots first ..
struct Ahead {
    int n = 0, first = 0, layer = 0;
    const float *al = nullptr, *ebias = nullptr;
    const unsigned long long* tab = nullptr;
    unsigned long long* atab = nullptr;
};
// How many of a layer's r experts off the card come over PCIe while the CPU computes the others, `most` at most: as many
// as end the two together (mb: an expert's MB; Moves::cost), or with f > 0 always r f - 0.3.
struct Split {
    int first = 0, most = 0;   // (its slots)
    float f = 0.0f, mb = 0.0f;
    int32_t *at = nullptr, *e = nullptr;   // the slots the layer waits for, and their experts
    // k_stage_experts copies them, not the mover: the layer's us from its picks to the copy's start and the copy's us a
    // MB, lately, and when the last picks, copy start and copy end were (ns)
    float* gpu = nullptr;
    unsigned long long* when = nullptr;
};
__device__ __forceinline__ unsigned long long gpu_ns() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
    return t;
}

// Those of the next layer's likely experts that are not on the card, the best ranks first, asked of the mover.  Only
// among each token's best K; a group-limited router's groups are not looked at.
__device__ __forceinline__ void route_ahead(const Ahead& ah, int T, int NE, int K, int sigmoid, const Mover& mv) {
    __shared__ short best[32 * 8];   // [rank][token]
    const int lane = threadIdx.x & 31;
    for (int t = threadIdx.x >> 5; t < T; t += blockDim.x >> 5) {
        const float* r = ah.al + (size_t) t * NE;
        uint32_t taken = 0;
        for (int j = 0; j < K; ++j) {
            float bv = -INFINITY;
            int bi = 0x7fffffff;
            for (int i = 0, e = lane; e < NE; ++i, e += 32) {
                const float v = sigmoid ? route_sig(r[e]) + (ah.ebias ? ah.ebias[e] : 0.0f) : r[e];
                if (!((taken >> i) & 1u) && (v > bv || (v == bv && e < bi))) { bv = v; bi = e; }
            }
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if ((bi & 31) == lane) taken |= 1u << (bi >> 5);
            if (lane == 0) best[j * T + t] = (short) (bi < NE ? bi : -1);
        }
    }
    for (int e = threadIdx.x; e < NE; e += blockDim.x) ah.atab[e] = ah.tab[e];
    __syncthreads();
    if (threadIdx.x != 0) return;
    const uint32_t tag = mv.tag[1] + 1;
    int n = 0;
    for (int i = 0; i < K * T && n < ah.n; ++i) {
        const int e = best[i];
        if (e < 0 || ah.atab[e] != 0) continue;
        ah.atab[e] = mv.base + (ah.first + n) * mv.slot;
        mv.want[ah.first + n] = tag;
        mv.mail->ahead_e[n] = e;
        mv.mail->ahead_at[n] = ah.first + n;
        ++n;
    }
    if (!n) return;
    mv.tag[1] = tag;
    mv.count[0] += n;
    mv.mail->ahead_layer = (uint32_t) ah.layer;
    mv.mail->ahead_n = (uint32_t) n;
    __threadfence_system();
    vstore(&mv.mail->ahead_tag, tag);
}

__global__ void __launch_bounds__(256) k_route_dev(const float* __restrict__ rl, int T, int NE, int K, int norm_topk,
                                                   int sigmoid, const float* __restrict__ ebias, int n_group,
                                                   int n_group_used,
                                                   const float* __restrict__ dscale, float wsc,
                                                   const unsigned long long* __restrict__ tab,
                                                   const uint8_t* hgu, size_t gub, const uint8_t* hdn, size_t dnb,
                                                   size_t dn_off, bool pcie,
                                                   int list2, uint8_t* stage, size_t stage_slot, int nstage,
                                                   int32_t* __restrict__ sid, Mover mv, Split sp, Ahead ah,
                                                   bool guessed,
                                                   const float* __restrict__ z, int E, int layer,
                                                   int32_t* __restrict__ pid, float* __restrict__ pw,
                                                   int32_t* __restrict__ pgpu, int32_t* __restrict__ toff,
                                                   unsigned long long* __restrict__ gptr,
                                                   unsigned long long* __restrict__ gdptr, int32_t* __restrict__ gst,
                                                   int32_t* __restrict__ ng, int32_t* __restrict__ etok,
                                                   int32_t* __restrict__ edst, int32_t* m_pid, float* m_pw, float* m_z,
                                                   Bell* bell, uint32_t* seq, int32_t* __restrict__ log) { STRATA_PDL_ENTRY();
    if (blockIdx.x == 1) {
        route_ahead(ah, T, NE, K, sigmoid, mv);
        return;
    }
    __shared__ int cnt[kRouteMaxE], coff[kRouteMaxE], start[kRouteMaxE];
    __shared__ unsigned char pc[kRouteMaxE];
    __shared__ short on_way[kRouteMaxE];            // the slot an expert is on its way to, or asked for in (-1: none)
    __shared__ unsigned long long tb[kRouteMaxE];   // the layer's row of the table, as it is now
    __shared__ int any_off;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    for (int e = threadIdx.x; e < NE; e += blockDim.x) {
        cnt[e] = 0; coff[e] = 0; pc[e] = 0;
        unsigned long long te = tab[e];
        on_way[e] = -1;
        if (te >= mv.base && te < mv.base + mv.n * mv.slot) {
            const int i = (int) ((te - mv.base) / mv.slot);
            on_way[e] = (short) i;
            if (vload(mv.got + i) != mv.want[i]) te = 0;
        }
        tb[e] = te;
    }
    if (threadIdx.x == 0) {
        any_off = 0;
        if (mv.n) vstore(&mv.mail->picked, (uint32_t) (layer + 1));
    }
    __syncthreads();
    const int gsz = sigmoid && n_group > 1 ? NE / n_group : 0;
    for (int t = warp; t < T; t += nw) {
        const float* r = rl + (size_t) t * NE;
        float top0 = 0.0f, sum = 0.0f, mine = 0.0f;
        uint32_t taken = 0;   // (bit i: the lane's expert lane + 32 i, picked)
        // a sigmoid router's selection score
        auto key = [&](int e) { return route_sig(r[e]) + (ebias ? ebias[e] : 0.0f); };
        uint32_t groups = 0xffffffffu;   // (bit g: group g's experts may be picked)
        if (gsz) {   // the n_group_used groups whose two best scores sum highest (ties: the lower group), lane g's g
            float gs = -INFINITY;
            if (lane < n_group) {
                float b0 = -INFINITY, b1 = -INFINITY;
                for (int q = 0; q < gsz; ++q) {
                    const float v = key(lane * gsz + q);
                    if (v > b0) { b1 = b0; b0 = v; } else if (v > b1) { b1 = v; }
                }
                gs = b0 + b1;
            }
            groups = 0;
            for (int u = 0; u < n_group_used; ++u) {
                float bv = gs;
                int bl = lane < n_group && !((groups >> lane) & 1u) ? lane : 0x7fffffff;
                if (bl == 0x7fffffff) bv = -INFINITY;
                for (int o = 16; o > 0; o >>= 1) {
                    const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                    const int ol = __shfl_xor_sync(0xffffffffu, bl, o);
                    if (ov > bv || (ov == bv && ol < bl)) { bv = ov; bl = ol; }
                }
                if (bl < 32) groups |= 1u << bl;
            }
        }
        for (int j = 0; j < K; ++j) {
            float bv = -INFINITY;
            int bi = 0x7fffffff;
            for (int i = 0, e = lane; e < NE; ++i, e += 32) {
                const bool tk = (taken >> i) & 1u;
                const float v = !sigmoid ? r[e] : gsz && !((groups >> (e / gsz)) & 1u) ? -INFINITY : key(e);
                if (!tk && (v > bv || (v == bv && e < bi))) { bv = v; bi = e; }
            }
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if ((bi & 31) == lane) taken |= 1u << (bi >> 5);
            if (j == 0) top0 = bv;
            const float pr = sigmoid ? route_sig(r[bi]) : expf(bv - top0);
            sum += pr;
            if (lane == j) { mine = pr; pid[t * K + j] = bi; }
            if (lane == 0) log[t * K + j] = bi;
        }
        if (sigmoid) {
            sum = norm_topk ? fmaxf(sum, 6.103515625e-5f) : 1.0f;
        } else if (!norm_topk) {
            float all = 0.0f;
            for (int e = lane; e < NE; e += 32) all += expf(r[e] - top0);
            for (int o = 16; o > 0; o >>= 1) all += __shfl_xor_sync(0xffffffffu, all, o);
            sum = all;
        }
        __syncwarp();
        if (lane < K) {
            const int e = pid[t * K + lane];
            pw[t * K + lane] = mine / sum * dscale[e] * wsc;
            atomicAdd(tb[e] ? &cnt[e] : &coff[e], 1);
        }
    }
    __syncthreads();
    if (pcie)
        for (int e = threadIdx.x; e < NE; e += blockDim.x) pc[e] = coff[e] ? 1 : 0;
    if ((sp.most || guessed) && threadIdx.x == 0) {
        // the experts on their way first, then those with the most tokens, which cost the CPU most
        int off[kRouteMaxE], n = 0, used = 0, fly = 0, ask = 0;
        for (int e = 0; e < NE; ++e) {
            if (coff[e]) off[n++] = e;
            else if (cnt[e] && on_way[e] >= 0) ++used;
        }
        int take = min(sp.most, (int) floorf(n * sp.f + 0.2f));
        if (sp.most && n && sp.f <= 0.0f) {
            alignas(16) float c[4];
            float least = INFINITY;
            *(float4*) c = __ldcv((const float4*) mv.mail->cost);
            if (sp.gpu) { c[2] = sp.gpu[0] + 30.0f; c[3] = sp.gpu[1]; }
            for (int p = 0; p <= min(sp.most, n); ++p) {
                const float us = fmaxf(p < n ? c[0] + (n - p) * sp.mb * c[1] : 0.0f, p ? c[2] + p * sp.mb * c[3] : 0.0f);
                if (us < least) { least = us; take = p; }
            }
        }
        for (int a = 0; a < take; ++a) {
            int best = a;
            const auto worth = [&](int e) { return coff[e] + (on_way[e] >= 0 ? 1000 : 0); };
            for (int b = a + 1; b < n; ++b)
                if (worth(off[b]) > worth(off[best])) best = b;
            const int e = off[best];
            off[best] = off[a];
            off[a] = e;
            pc[e] = 1;
            if (sp.gpu) continue;
            if (on_way[e] >= 0) {
                ++fly;   // (asked for again: the mover drops a guess it gets to after this)
            } else {
                on_way[e] = (short) (sp.first + ask++);
                mv.want[on_way[e]] = mv.tag[0] + 1;
            }
            mv.mail->split_e[a] = e;
            mv.mail->split_at[a] = on_way[e];
            mv.mail->split_want[a] = mv.want[on_way[e]];
        }
        if (take > 0 && !sp.gpu) {
            const uint32_t tag = ++mv.tag[0];
            mv.mail->split_layer = (uint32_t) layer;
            mv.mail->split_n = (uint32_t) take;
            __threadfence_system();
            vstore(&mv.mail->split_tag, tag);
        }
        mv.count[1] += used;
        mv.count[2] += fly;
        mv.count[3] += ask;
    }
    __syncthreads();
    // each expert's entries (start: their first, by an exclusive scan in expert order) and its group (gi: a scan of
    // the experts that have any) - in parallel, one thread an expert (a serial loop on one thread took ~27 us a layer)
    __shared__ int gi[kRouteMaxE];
    for (int e = threadIdx.x; e < kRouteMaxE; e += blockDim.x) {
        const unsigned long long te = e < NE ? tb[e] : 0ull;
        tb[e] = te;
        const int ne = e < NE ? (te ? cnt[e] : (pc[e] ? coff[e] : 0)) : 0;
        const int sh = list2 && !te ? 16 : 0;   // (the second list's counts in the high halves: one scan for both)
        start[e] = ne << sh;
        gi[e] = (ne ? 1 : 0) << sh;
    }
    __syncthreads();
    for (int d = 1; d < kRouteMaxE; d <<= 1) {   // (inclusive scans of both)
        int vs = 0, vg = 0;
        const int e = threadIdx.x;
        if (e < kRouteMaxE && e >= d) { vs = start[e - d]; vg = gi[e - d]; }
        __syncthreads();
        if (e < kRouteMaxE && e >= d) { start[e] += vs; gi[e] += vg; }
        __syncthreads();
    }
    const int all_e = start[kRouteMaxE - 1], all_g = gi[kRouteMaxE - 1];
    const int n1 = all_e & 0xffff;   // (the second list's entries come after the first's)
    __syncthreads();
    for (int e = threadIdx.x; e < NE; e += blockDim.x) {
        const int ne = tb[e] ? cnt[e] : (pc[e] ? coff[e] : 0);
        const bool second = list2 && !tb[e];
        const int st = second ? n1 + (start[e] >> 16) - ne : (start[e] & 0xffff) - ne;
        const int q = (second ? gi[e] >> 16 : gi[e] & 0xffff) - 1, g = second ? list2 + q : q;
        if (ne) {
            if (second && sp.most && !sp.gpu) {
                const unsigned long long at = mv.base + on_way[e] * mv.slot;
                gptr[g] = at;
                gdptr[g] = at + dn_off;
                sp.at[q] = on_way[e];
                sp.e[q] = e;
            } else if (second && q < nstage) {
                const unsigned long long at = (unsigned long long) (stage + (size_t) q * stage_slot);
                gptr[g] = at;
                gdptr[g] = at + dn_off;
                sid[q] = e;
            } else {
                gptr[g] = tb[e] ? tb[e] : (unsigned long long) (hgu + (size_t) e * gub);
                gdptr[g] = tb[e] ? tb[e] + dn_off : (unsigned long long) (hdn + (size_t) e * dnb);
            }
            gst[g] = st;
        }
        start[e] = st;   // (back to each expert's first entry)
    }
    if (threadIdx.x == 0) {
        gst[all_g & 0xffff] = n1;
        ng[0] = all_g & 0xffff;
        if (list2) {
            gst[list2 + (all_g >> 16)] = n1 + (all_e >> 16);
            ng[1] = all_g >> 16;
            ng[2] = min(all_g >> 16, nstage);
        }
    }
    __syncthreads();
    for (int p = threadIdx.x; p < T * K; p += blockDim.x) {   // the entries, in pair order within a group
        const int e = pid[p];
        const bool gpu = tb[e] != 0 || pc[e];
        pgpu[p] = gpu ? 1 : 0;
        if (!gpu) continue;
        int before = 0;   // (the pairs before p with the same expert)
        for (int q = 0; q < p; ++q) before += pid[q] == e;
        const int at = start[e] + before;
        etok[at] = p / K;
        edst[at] = p;
    }
    __syncthreads();
    for (int t = threadIdx.x; t < T; t += blockDim.x) {
        bool off = false;
        for (int j = 0; j < K; ++j) off |= pgpu[t * K + j] == 0;
        toff[t] = off ? 1 : 0;
        if (off) any_off = 1;
    }
    __syncthreads();
    if (sp.gpu && threadIdx.x == 0) sp.when[0] = sp.when[1] = sp.when[2] = gpu_ns();
    if (!any_off) return;
    __shared__ uint32_t ticket;
    if (threadIdx.x == 0) {
        ticket = *seq + 1;
        if (!ticket) ticket = 1;
        *seq = ticket;
    }
    for (int p = threadIdx.x; p < T * K; p += blockDim.x) { m_pid[p] = pgpu[p] ? -1 : pid[p]; m_pw[p] = pw[p]; }
    for (int i = threadIdx.x; i < T * E; i += blockDim.x) m_z[i] = z[i];
    __syncthreads();
    if (threadIdx.x == 0) {
        bell->ticket = ticket;
        bell->T = (uint32_t) T;
        bell->layer = (uint32_t) layer;
        __threadfence_system();
        vstore(&bell->ring, 1u);
        __threadfence_system();
    }
}

// The experts read over PCIe, from mapped host memory into their staging slots, 16 bytes a read with every thread's read
// in flight at once: a copy's speed (~22 GB/s on a PCIe 5.0 x8 link), where the matmuls reading the experts in place
// get ~8.  On the GPU, as the experts are picked there and no copy can be queued from the host for them.  (As the
// Qwen4 engine's fetch_blobs, src/kernels/cuda/verify_kernels.cu.)
__global__ void __launch_bounds__(256) k_stage_experts(const int32_t* __restrict__ sid, const int32_t* __restrict__ ng,
                                                       const uint8_t* hgu, size_t gub, const uint8_t* hdn, size_t dnb,
                                                       uint8_t* __restrict__ stage, size_t stage_slot, size_t dn_off,
                                                       Split sp) {
    if (sp.gpu && blockIdx.x == 0 && threadIdx.x == 0) sp.when[1] = gpu_ns();
    const uint32_t wg = (uint32_t) (gub / 16), per = wg + (uint32_t) (dnb / 16), all = (uint32_t) ng[2] * per;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < all; i += gridDim.x * blockDim.x) {
        const uint32_t q = i / per, o = i - q * per;
        const size_t e = (size_t) sid[q];
        const bool up = o < wg;
        const uint4* src = up ? (const uint4*) (hgu + e * gub) + o : (const uint4*) (hdn + e * dnb) + (o - wg);
        uint8_t* slot = stage + (size_t) q * stage_slot;
        *(up ? (uint4*) slot + o : (uint4*) (slot + dn_off) + (o - wg)) = *src;
    }
    if (sp.gpu && threadIdx.x == 0 && ng[2] > 0) atomicMax(sp.when + 2, gpu_ns());
}

// A layer's router on T tokens' inputs x (rl [T][NE], the sums k_mv_plain's, bit for bit), each row of W read once for
// all of them; and the next layer's on the same inputs (al, G: k_guess_weights).  A warp a row.
template <int T>
__global__ void __launch_bounds__(256) k_routers(const float* __restrict__ W, const __half* __restrict__ G,
                                                 const float* __restrict__ x, int E, int NE, float* __restrict__ rl,
                                                 float* __restrict__ al) { STRATA_PDL_ENTRY();
    const int lane = threadIdx.x & 31;
    int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.0f;
    const bool next = row >= NE;
    if (next) {
        row -= NE;
        if (row >= NE || !G) return;
        const __half* w = G + (size_t) row * E;
        for (int i = lane; i < E; i += 32) {
            const float v = __half2float(w[i]);
#pragma unroll
            for (int t = 0; t < T; ++t) acc[t] += v * x[(size_t) t * E + i];
        }
    } else {
        const float* w = W + (size_t) row * E;
        for (int i = lane; i < E; i += 32) {
            const float v = w[i];
#pragma unroll
            for (int t = 0; t < T; ++t) acc[t] += v * x[(size_t) t * E + i];
        }
    }
    float* to = next ? al : rl;
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float v = warp_sum(acc[t]);
        if (lane == 0) to[(size_t) t * NE + row] = v;
    }
}
// G = the next layer's router W for this layer's router input: that input is a norm of the residual after the attention
// times w_this, the next one's would be the same norm times w_next.  (What the next layer's own input will be, less what
// this layer's experts and the next attention add: the best K still hold 60 to 87% of the K it then picks.)
__global__ void k_guess_weights(const float* __restrict__ W, const float* __restrict__ w_next,
                                const float* __restrict__ w_this, int E, int NE, __half* __restrict__ G) {
    const int e = blockIdx.x;
    for (int i = threadIdx.x; i < E; i += blockDim.x) {
        const float d = w_this[i];
        G[(size_t) e * E + i] = __float2half(d != 0.0f ? W[(size_t) e * E + i] * w_next[i] / d : 0.0f);
    }
}

// Waits for the picked layer's experts that come over PCIe (ng[1] of them, sp's; gptr / gdptr: their groups' pointers).
// One that takes longer than any copy does is read in place from mapped host memory: slow, but the pass goes on.
__global__ void k_wait_landed(const int32_t* __restrict__ ng, unsigned long long* __restrict__ gptr,
                              unsigned long long* __restrict__ gdptr, const uint8_t* hgu, size_t gub, const uint8_t* hdn,
                              size_t dnb, Mover mv, Split sp) {
    if (threadIdx.x != 0) return;
    const long long t0 = clock64();
    bool late = false;
    for (int q = 0; q < ng[1]; ++q)
        while (vload(mv.got + sp.at[q]) != mv.want[sp.at[q]]) {
            if (clock64() - t0 > 20000000ll) {   // (some 10 ms)
                gptr[q] = (unsigned long long) (hgu + (size_t) sp.e[q] * gub);
                gdptr[q] = (unsigned long long) (hdn + (size_t) sp.e[q] * dnb);
                late = true;
                break;
            }
            __nanosleep(200);
        }
    if (late) ++mv.count[4];
    mv.count[5] += (unsigned long long) (clock64() - t0) >> 10;
}

// Block t: token t's experts, sum_j w * out of its pairs on the GPU, plus the host's rows (their sum, already
// weighted) once the bell says they are in - only for a token with a pair off the card.
// (blockIdx.y: a slice of the row - the host's rows are read over PCIe, each read a round trip, so more blocks keep
// more of them in flight; E a multiple of 4: 16 bytes a read)
__global__ void __launch_bounds__(256) k_moe_mix(const int32_t* __restrict__ pgpu, const float* __restrict__ pw,
                                                 const float* __restrict__ eo,
                                                 const int32_t* __restrict__ toff, const float* m_moe, Bell* bell,
                                                 const uint32_t* seq, float* __restrict__ moe, int K, int E, Split sp,
                                                 const int32_t* __restrict__ ng) { STRATA_PDL_ENTRY();
    const int t = blockIdx.x;
    if (sp.gpu && t == 0 && blockIdx.y == 0 && threadIdx.x == 0) {
        sp.gpu[0] += 0.1f * ((float) (sp.when[1] - sp.when[0]) * 1e-3f - sp.gpu[0]);
        if (ng[2] > 0 && sp.when[2] > sp.when[1])
            sp.gpu[1] += 0.05f * ((float) (sp.when[2] - sp.when[1]) * 1e-3f / (ng[2] * sp.mb) - sp.gpu[1]);
    }
    const bool off = toff[t] != 0;
    if (off) {
        if (threadIdx.x == 0) {
            const uint32_t want = *seq;
            while (vload(&bell->done) != want && vload(&bell->abort) == 0) __nanosleep(200);
            __threadfence_system();
        }
        __syncthreads();
    }
    const int n4 = E / 4, per = (n4 + gridDim.y - 1) / gridDim.y, i0 = blockIdx.y * per, i1 = min(n4, i0 + per);
    for (int i = i0 + threadIdx.x; i < i1; i += blockDim.x) {
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int j = 0; j < K; ++j) {
            const int p = t * K + j;
            if (pgpu[p]) {
                const float4 v = ((const float4*) (eo + (size_t) p * E))[i];
                const float w = pw[p];
                acc.x += w * v.x; acc.y += w * v.y; acc.z += w * v.z; acc.w += w * v.w;
            }
        }
        if (off) {
            const float4 h = __ldcv((const float4*) (m_moe + (size_t) t * E) + i);
            acc.x += h.x; acc.y += h.y; acc.z += h.z; acc.w += h.w;
        }
        ((float4*) (moe + (size_t) t * E))[i] = acc;
    }
}

__global__ void k_zero(float* x, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = 0.0f;
}

// A small host-to-device copy done by a kernel reading mapped host memory: a decode pass's few inputs (its embedding,
// its position, the cache's table) do not queue on the copy engine behind the cache's admissions (tens of MB a token,
// which held each token's first copy ~4 ms on an RTX 5070 Laptop).
__global__ void k_copy(uint32_t* __restrict__ dst, const uint32_t* __restrict__ src, size_t n) {   // (n words, 16 bytes at a time when it can)
    const size_t at = blockIdx.x * (size_t) blockDim.x + threadIdx.x, step = (size_t) gridDim.x * blockDim.x;
    if (((n & 3) | ((uintptr_t) dst & 15) | ((uintptr_t) src & 15)) == 0)
        for (size_t i = at; i < n / 4; i += step) ((uint4*) dst)[i] = ((const uint4*) src)[i];
    else
        for (size_t i = at; i < n; i += step) dst[i] = src[i];
}
__global__ void k_copy_mapped(uint32_t* __restrict__ dst, const uint32_t* src, size_t n) {
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x)
        dst[i] = __ldcv(src + i);
}

struct Engine {
    std::unique_ptr<Gguf> g;
    strata::core::ModelSpec spec;
    Cfg c;
    std::vector<Layer> L;
    const strata::TensorInfo* embd = nullptr;
    DW head;
    bool head_tied = false;   // (head is token_embd: the MTP drafter's inputs can be read from it on the GPU)
    const float* out_norm = nullptr;
    const float* rope_freqs = nullptr;
    cudaStream_t s = nullptr;
    int max_ctx = 4096;
    size_t vram_weights = 0;
    // --attn-blocks 1: the attention through the shared GQA block (src/blocks/attn_blocks.cu, the ModelSpec's layer)
    // instead of this engine's own kernels - the same cache, the same numbers to rounding: the A/B that checks the
    // block on a real model
    bool attn_blocks = false;
    // --arch-untested: an architecture not in load()'s checked list, composed from its ModelSpec all the same
    bool any_arch = false;
    // --mtp-nextn 1: a GGUF's own MTP block (nextn_predict_layers: DeepSeek V3, GLM-4.x, Ling 2 ...) as the
    // drafter.  The block is one more layer of the model's kinds, run by the same code as the others (its experts in
    // the same cache, the CPU lane beside it), after the model's own: layer n_trunk.  nextn_want asks, nx says it runs.
    bool nextn_want = false, nx = false;
    std::string nextn_file;   // --mtp-nextn FILE: the block from an MTP-only GGUF (the model's own file has none)
    int n_trunk = 0;
    bool arch_checked = true;   // (false: its architecture is not in kChecked - the server checks it, PPL)
    std::string arch_name;
    void* blk_scratch = nullptr;
    // pictures (--serve --vision): a pass's rows that come from the vision encoder (unscaled, in place of the token's
    // embedding; nullptr: the token's), and the image's positions in the pass (its tokens attend both ways on the
    // sliding layers)
    std::vector<const float*> row_over;
    int span_lo = -1, span_hi = -1;

    // activations
    // a pass of up to `chunk` tokens goes through the model layer by layer: activations [chunk][width]
    int chunk = 64, logit_rows = 1;
    float *h, *x, *q, *kk, *vv, *att, *o, *a, *y, *g1, *u1, *m1, *mlp, *rt, *rl, *z, *gu, *act, *eo, *moe, *f, *logits;
    float *zg;               // an expert's tokens' inputs, gathered
    int* d_rows;             // the layer's experts' token lists, on the device
    float* d_wts;            //   and their weights
    void* q8;                // Q8_1 scratch
    float *h_logits = nullptr, *h_rl = nullptr, *h_embd = nullptr;   // pinned host
    float* h_embd_d = nullptr;   // (h_embd is mapped: its device address)
    // ... by a kernel whatever their size: a prompt layer's token lists (up to 1 MB), which on the copy engine waited for
    // every copy of an expert queued before them, the next layer's included - 42 ms a layer on Gemma 4's 8K prompt
    void h2d_kernel(void* dst, const void* host_d, size_t bytes) {
        const size_t n = bytes / 4;
        k_copy_mapped<<<(unsigned) std::min<size_t>((n + 255) / 256, 64), 256, 0, s>>>((uint32_t*) dst,
                                                                                     (const uint32_t*) host_d, n);
    }
    // bytes (a multiple of 4) from mapped host memory to the device on s: by a kernel when small, else a copy
    void h2d_small(void* dst, const void* host, const void* host_d, size_t bytes) {
        if (bytes <= ((size_t) 256 << 10) && host_d) {
            h2d_kernel(dst, host_d, bytes);
        } else {
            CK(cudaMemcpyAsync(dst, host, bytes, cudaMemcpyHostToDevice, s));
        }
    }
    int *h_rows = nullptr, *h_rows_d = nullptr;   // (mapped, as h_grp: _d their device addresses)
    float *h_wts = nullptr, *h_wts_d = nullptr;
    // A prompt pass's experts run group_n at a time (group_experts): gathered from their slots side by side into g_stage,
    // one MMQ launch for their gate / up products and one for their down's, instead of 7 launches an expert, each too
    // small to fill the GPU
    int group_n = 16;
    size_t group_stride = 0;          // the widest layer's grp_stride
    int grp_borrow = 0;               // the slots a pass of `chunk` tokens or fewer lends for it; 0: no groups in those
    bool grouping = false;            // this pass has g_stage and d_grp
    uint8_t* g_stage = nullptr;       // (in the cache's last slots, as a big pass's other buffers)
    int *d_grp = nullptr, *h_grp = nullptr, *h_grp_d = nullptr;   // the groups' rows, weights, bounds and tokens, 4 bytes each
    long grouped_experts = 0;
    // (a pick's token, row, weight, distinct token and first row; an expert's bound, and two ends a group)
    size_t group_ints(int T) const { return (size_t) 5 * T * c.n_used + 3 * (size_t) c.n_expert + 8; }

    // the expert cache: slots in VRAM, least recently used out.  Slots come in classes by size (cls_size, largest
    // first, laid out in that order): a layer's experts go into slots of its class or a larger one, so a model whose
    // one layer has bigger experts (Gemma 4 26B's UD-Q4_K_XL: 1 layer of 4.8 MB, 29 of 3.7) does not make every slot
    // that big.  slot_bytes: the largest.
    uint8_t* cache = nullptr;
    size_t slot_bytes = 0, cache_bytes = 0;
    int n_slots = 0;
    std::vector<size_t> cls_size, slot_off;
    std::vector<int> slot_cls, layer_cls, cls_first;   // cls_first: a class's first slot, [n_cls] = n_slots
    uint8_t* slot_ptr(int sl) const { return sl < n_main ? cache + slot_off[sl] : kv_ptr[sl - n_main]; }
    // The full-attention layers' K and V hold every position of --max-context (32K in the app: 640 MB on Gemma 4
    // 26B), filled from the start: the positions a conversation has not reached hold expert slots of the smallest
    // class (n_main on: kv_ptr, the address; kv_pos, the slot's first position) until it reaches them.  Before a pass
    // of positions pos0 .. pos0 + T - 1, a slot from before pos0 + T + kv_head goes back to the KV cache (its expert
    // out of the cache); one from past pos0 + T + 2 kv_head is lent again (after a new conversation's shorter start:
    // the positions past pos0 hold nothing that is read again).
    int n_main = 0;   // the slots in `cache`
    std::vector<uint8_t*> kv_ptr;
    std::vector<int> kv_pos;
    std::vector<char> kv_live;
    int kv_head = 512;
    long kv_back = 0, kv_again = 0;
    bool fits(int sl, int key) const { return slot_cls[sl] <= layer_cls[key / c.n_expert]; }
    std::list<int> lru;                                       // keys, most recent first
    std::unordered_map<int, std::pair<int, std::list<int>::iterator>> where;   // key -> (slot, lru position)
    std::vector<int> slot_key;
    std::vector<int> free_slots;                              // empty slots, the next one to take last
    long hits = 0, misses = 0, cpu_experts = 0, admitted = 0;
    double copy_bytes = 0;
    // the CPU lane (cpu_lane.hpp): in a pass of at most cpu_max_t tokens, an expert not in the cache is computed by
    // the CPU from host memory while the GPU runs the cached ones; its copy goes to the cache on a stream of its own
    // (at most admit_per_layer a layer), so the cache keeps learning
    std::unique_ptr<g4cpu::Pool> pool;
    static constexpr int kLaneSpin = 2000;   // (us: longer than a layer's gap, so the lane's threads sleep only after a pass)
    bool lane_on = true;    // a request's cpu_lane=0 (tools/calibrate.py): this request's misses copied, not computed
    int cpu_max_t = 4;
    static constexpr int admit_per_layer = 2;
    // A prompt's pass of more than cpu_max_t tokens (up to `chunk`, not a big pass): the experts missing from the cache
    // that few of its tokens picked go to the CPU lane too, while the others are copied - the fewest tokens first,
    // as long as the lane's estimated time stays under the copies' left (a copy: an expert's bytes at the link's
    // measured speed; a lane job: an average of the lane's last such passes, per job).  A short prompt uses most of a
    // layer's experts with a token or two each: copying all of them cost a model 2.5x its VRAM most of its prefill.
    // An expert with up to lane_prompt of the pass's tokens may go to the lane.  The split follows measured times, so
    // MANTISSA_G4_ADMIT_MAX=0, for a run that repeats, turns it off: every missing expert copied.
    int lane_prompt = 16, lane_rows = 0;
    double lane_job_s = 0;   // (the lane's measured seconds a job, 0 until a prompt pass has run on it)
    double pcie_gbs = 0;     // (the link's speed host to GPU, measured at load; 0: not measured)
    long lane_prompt_jobs = 0;
    // --overlap 1 (the default): a layer's missing experts are copied on the copy stream, all queued at once, while the
    // compute stream does the cached ones first (0: each copied on the compute stream just before it is used)
    bool overlap = true;
    cudaStream_t cs = nullptr;                 // the cache's admissions
    std::vector<cudaEvent_t> slot_ev;          // a slot's admission copy, done
    std::vector<char> slot_pending;
    float *h_z = nullptr, *h_moe = nullptr, *d_moe_cpu = nullptr;
    cudaEvent_t ev_now = nullptr, ev_next = nullptr;
    int cpu_threads = -1;   // -1: half the hardware threads; 0: no CPU lane

    // dumps
    // --profile: the GPU synchronized after each part of a layer, the wall time of each summed (slower, but says where
    // a token's time goes)
    bool profile = false;
    // attention (its output projection), dense MLP, router (to the host and back), experts, the rest, head, attention's
    // q / k / v projections with their norms and rotary, attention's kernel (the KV store and the scores)
    double prof[8] = {};
    double bell_cpu_s = 0;   // the CPU lane's time in dev passes (the bell's thread)
    long bell_rings = 0;     // the layers it computed something for
    double dev_learn_s = 0, dev_host_s = 0;   // dev passes: dev_learn, and from there to the launch
    double prof_t = 0;
    void mark(int part) {
        if (!profile) return;
        CK(cudaStreamSynchronize(s));
        const double t = now_s();
        prof[part] += t - prof_t;
        prof_t = t;
    }
    std::string dump_dir;
    // --trace: the experts each token picked, a record per pass: int32 pos0, int32 T, then [layer][T][n_used] uint8
    // (tools/gemma4/cache_sim.py replays it under other cache policies)
    FILE* trace = nullptr;
    std::vector<uint8_t> trace_buf;
    std::vector<std::vector<float>> dump_out;   // per layer, [T][n_embd]
    std::vector<float> dump_logits;

    const strata::TensorInfo* T(const std::string& name, bool required = true) {
        const strata::TensorInfo* t = g->find(name);
        if (!t && required) die("missing tensor " + name);
        return t;
    }

    const float* upload_f32(const std::string& name, int n_expect = -1, bool required = true) {
        const strata::TensorInfo* t = T(name, required);
        if (!t) return nullptr;
        const int n = (int) t->elements();
        if (n_expect >= 0 && n != n_expect) die(name + ": " + std::to_string(n) + " values, " + std::to_string(n_expect) + " expected");
        std::vector<float> v(n);
        if (!dequant_row((int) t->type, g->tensor_data(*t), n, v.data())) die(name + ": type " + t->type_name());
        float* d = nullptr;
        CK(cudaMalloc(&d, (size_t) n * 4));
        CK(cudaMemcpy(d, v.data(), (size_t) n * 4, cudaMemcpyHostToDevice));
        vram_weights += (size_t) n * 4;
        return d;
    }

    std::vector<float> host_f32(const std::string& name) {
        const strata::TensorInfo* t = T(name);
        std::vector<float> v(t->elements());
        if (!dequant_row((int) t->type, g->tensor_data(*t), (int) v.size(), v.data())) die(name + ": type " + t->type_name());
        return v;
    }

    std::map<std::string, std::pair<int, size_t>> dense_kinds;   // (MANTISSA_G4_VRAM_INFO: the GPU's weights by type)
    DW upload_w(const std::string& name, bool required = true) {
        DW w;
        const strata::TensorInfo* t = T(name, required);
        if (!t) return w;
        if (t->shape.size() != 2) die(name + " is not 2-D");
        w.n_in = (int) t->shape[0];
        w.n_out = (int) t->shape[1];
        w.type = (int) t->type;
        const bool plain = w.type == 0 || w.type == 1 || w.type == 30;
        const int be = block_elems(w.type);
        if (!plain && !(k::native_mmvq_supported(w.type) && be > 0 && w.n_in % be == 0)) {
            // no kernel for this type at this width: F16 on the GPU
            std::vector<float> row(w.n_in);
            std::vector<__half> hv((size_t) w.n_in * w.n_out);
            const size_t rb = strata::ggml_row_bytes(t->type, t->shape[0]);
            for (int r = 0; r < w.n_out; ++r) {
                if (!dequant_row(w.type, g->tensor_data(*t) + (size_t) r * rb, w.n_in, row.data()))
                    die(name + ": no kernel and no dequantizer for " + t->type_name());
                for (int i = 0; i < w.n_in; ++i) hv[(size_t) r * w.n_in + i] = __float2half(row[i]);
            }
            void* d = nullptr;
            CK(cudaMalloc(&d, hv.size() * 2));
            CK(cudaMemcpy(d, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice));
            vram_weights += hv.size() * 2;
            auto& dk = dense_kinds[std::string(t->type_name()) + " as F16"];
            ++dk.first;
            dk.second += hv.size() * 2;
            w.p = d;
            w.type = 1;
            std::fprintf(stderr, "gemma4: %s (%s) as F16\n", name.c_str(), t->type_name());
            return w;
        }
        const size_t bytes = strata::ggml_row_bytes(t->type, t->shape[0]) * t->shape[1], pad = mm_pad(w.type);
        void* d = nullptr;
        CK(cudaMalloc(&d, bytes + pad));
        CK(cudaMemcpy(d, g->tensor_data(*t), bytes, cudaMemcpyHostToDevice));
        g4cpu::drop_mapped(g->tensor_data(*t), bytes);
        if (pad) CK(cudaMemset((uint8_t*) d + bytes, 0, pad));   // (MMQ's reads past the last row: see dn_off)
        vram_weights += bytes + pad;
        auto& dk = dense_kinds[t->type_name()];
        ++dk.first;
        dk.second += bytes + pad;
        w.p = d;
        return w;
    }

    // A weight as Q4_0, whatever the file's type (rows of whole 32s): each row's values in 32-value blocks, the scale
    // the block's largest magnitude over -8, as ggml's quantize_row_q4_0.  For the MTP drafter's head, whose guesses
    // the target checks anyway: half a Q8_0 head's bytes read a guess.
    DW upload_q4_0(const std::string& name) {
        const strata::TensorInfo* t = T(name, true);
        if (t->shape.size() != 2 || t->shape[0] % 32 != 0) return upload_w(name);
        DW w;
        w.n_in = (int) t->shape[0];
        w.n_out = (int) t->shape[1];
        w.type = 2;
        const size_t rb_in = strata::ggml_row_bytes(t->type, t->shape[0]), rb = (size_t) w.n_in / 32 * 18;
        std::vector<uint8_t> q(rb * w.n_out);
        std::vector<float> row(w.n_in);
        for (int r = 0; r < w.n_out; ++r) {
            if (!dequant_row((int) t->type, g->tensor_data(*t) + (size_t) r * rb_in, w.n_in, row.data()))
                return upload_w(name);
            uint8_t* o = q.data() + (size_t) r * rb;
            for (int b0 = 0; b0 < w.n_in; b0 += 32, o += 18) {
                float amax = 0, mx = 0;
                for (int i = 0; i < 32; ++i)
                    if (std::fabs(row[b0 + i]) > amax) { amax = std::fabs(row[b0 + i]); mx = row[b0 + i]; }
                const float d = mx / -8.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
                const __half hd = __float2half(d);
                std::memcpy(o, &hd, 2);
                for (int i = 0; i < 16; ++i) {
                    const int lo = std::min(15, (int) (row[b0 + i] * id + 8.5f));
                    const int hi = std::min(15, (int) (row[b0 + 16 + i] * id + 8.5f));
                    o[2 + i] = (uint8_t) (lo | (hi << 4));
                }
            }
        }
        const size_t pad = mm_pad(w.type);
        void* d = nullptr;
        CK(cudaMalloc(&d, q.size() + pad));
        CK(cudaMemcpy(d, q.data(), q.size(), cudaMemcpyHostToDevice));
        if (pad) CK(cudaMemset((uint8_t*) d + q.size(), 0, pad));
        vram_weights += q.size() + pad;
        auto& dk = dense_kinds[std::string(t->type_name()) + " as Q4_0"];
        ++dk.first;
        dk.second += q.size() + pad;
        w.p = d;
        std::fprintf(stderr, "gemma4: %s (%s) as Q4_0\n", name.c_str(), t->type_name());
        return w;
    }

    // The prompt's products (a pass of at least mm_min tokens): a quantized weight through llama.cpp's MMQ kernels
    // (int8 tensor cores; the activations rounded to q8_1 as native_mmvq rounds them), an F32 / F16 / BF16 one through
    // cuBLAS - rather than native_mmvq 8 columns at a time, which reads the weight again for every 8 tokens.
    // MANTISSA_G4_MMQ=0: native_mmvq for every pass, as before.
    bool use_mmq = false, use_blas = false;
    bool mm_experts = true;         // the experts' products too (not when they are read in place over PCIe)
    static constexpr int mm_min = 16;
    cublasHandle_t blas = nullptr;
    void* mm_half = nullptr;        // a pass's columns in FP16 / BF16 (cuBLAS)
#if defined(G4_MMQ)
    std::unique_ptr<strata::prefill::mmq::Context> mmq_ctx;
    void* mq_x = nullptr;           // a pass's columns as MMQ's q8_1 blocks
    int32_t* mq_ids = nullptr;      // the identity row map (MMQ's MoE mode writes through it), + IDS_PAD
    int32_t* mq_bnd = nullptr;      // pairs {0, r} at 2r: a product over r rows reads bounds mq_bnd + 2r
#endif
    // the zeros a quantized matrix MMQ reads is followed by (512 values of a row, as llama.cpp pads its tensors)
    static size_t mm_pad(int type) {
        return type == 0 || type == 1 || type == 30 ? 0 : strata::ggml_row_bytes(type, 512);
    }
    static bool mmq_type(int type) {
#if defined(G4_MMQ)
        return strata::prefill::mmq::supported(type) || strata::prefill::mmq::supported_extra(type);
#else
        (void) type;
        return false;
#endif
    }
    void mm_init(int rows, int wide) {
        const char* env = std::getenv("MANTISSA_G4_MMQ");
        if (env && std::atoi(env) == 0) {
            std::fprintf(stderr, "gemma4: MANTISSA_G4_MMQ=0 - every product on native_mmvq\n");
            return;
        }
        const size_t wide_p = (size_t) (wide + 511) / 512 * 512;
#if defined(G4_MMQ)
        namespace mq = strata::prefill::mmq;
        mmq_ctx = std::make_unique<mq::Context>();
        CK(cudaMalloc(&mq_x, mq::q8_bytes(rows, (int64_t) wide_p)));
        const int64_t nid = (int64_t) rows + mq::IDS_PAD;
        CK(cudaMalloc(&mq_ids, (size_t) nid * 4));
        mq::iota(mq_ids, nid, s);
        std::vector<int32_t> bnd((size_t) 2 * (rows + 1));
        for (int r = 0; r <= rows; ++r) { bnd[2 * r] = 0; bnd[2 * r + 1] = r; }
        CK(cudaMalloc(&mq_bnd, bnd.size() * 4));
        CK(cudaMemcpy(mq_bnd, bnd.data(), bnd.size() * 4, cudaMemcpyHostToDevice));
        vram_weights += mq::q8_bytes(rows, (int64_t) wide_p) + (size_t) nid * 4 + bnd.size() * 4;
        use_mmq = true;
#endif
        if (cublasCreate(&blas) == CUBLAS_STATUS_SUCCESS && cublasSetStream(blas, s) == CUBLAS_STATUS_SUCCESS) {
            CK(cudaMalloc(&mm_half, (size_t) rows * wide_p * 2));
            vram_weights += (size_t) rows * wide_p * 2;
            use_blas = true;
        }
        std::fprintf(stderr, "gemma4: passes of %d tokens or more: %s, %s\n", mm_min,
                     use_mmq ? "quantized weights on MMQ" : "quantized weights on native_mmvq (no MMQ in this build)",
                     use_blas ? "F32 / F16 / BF16 on cuBLAS" : "F32 / F16 / BF16 a column at a time");
    }
    // Y [ncols][n_out] = W X for a plain (F32 / F16 / BF16) W, through cuBLAS: false when it cannot
    bool mm_plain(const void* p, int type, int n_in, int n_out, const float* xin, float* yout, int ncols) {
        if (!use_blas || ncols < mm_min) return false;
        const float one = 1.0f, zero = 0.0f;
        cublasStatus_t st;
        if (type == 0) {
            st = cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, n_out, ncols, n_in, &one, (const float*) p, n_in, xin, n_in,
                             &zero, yout, n_out);
        } else {
            const size_t n = (size_t) ncols * n_in;
            const cudaDataType_t dt = type == 1 ? CUDA_R_16F : CUDA_R_16BF;
            if (type == 1) k_to_f16<<<(unsigned) ((n + TB - 1) / TB), TB, 0, s>>>(xin, (__half*) mm_half, n);
            else k_to_bf16<<<(unsigned) ((n + TB - 1) / TB), TB, 0, s>>>(xin, (__nv_bfloat16*) mm_half, n);
            st = cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, n_out, ncols, n_in, &one, p, dt, n_in, mm_half, dt, n_in,
                              &zero, yout, CUDA_R_32F, n_out, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        }
        if (st != CUBLAS_STATUS_SUCCESS) die("cuBLAS: a product failed (" + std::to_string((int) st) + ")");
        return true;
    }
    // Y [ncols][n_out] = W X for a quantized W, through MMQ: false when it cannot
    bool mm_q(const void* p, int type, int n_in, int n_out, const float* xin, float* yout, int ncols) {
#if defined(G4_MMQ)
        if (!use_mmq || ncols < mm_min || !mmq_type(type)) return false;
        namespace mq = strata::prefill::mmq;
        mq::quantize(xin, nullptr, mq_x, type, n_in, n_in, ncols, s);
        mq::Product pr;
        pr.w = p; pr.type = type; pr.w_rows = n_out; pr.w_cols = n_in;
        pr.expert_bytes = mq::matrix_bytes(type, n_out, n_in);
        pr.n = 1; pr.xq = mq_x; pr.bounds = mq_bnd + 2 * ncols; pr.ids = mq_ids;
        pr.total_rows = ncols; pr.max_rows = ncols; pr.dst = yout; pr.ld_dst = n_out;
        mmq_ctx->run(pr, s);
        return true;
#else
        (void) p; (void) type; (void) n_in; (void) n_out; (void) xin; (void) yout; (void) ncols;
        return false;
#endif
    }

    // A pass of mm_min tokens or more: its attention on tensor cores, for heads of 64, 128, 256 or 512; false:
    // k_attn's.  prompt_attn.cuh's kernel, or on a card before sm_80 k_attn_tc when it has the shared memory.
    // MANTISSA_G4_ATTN_TC=0: k_attn for every pass; 1: k_attn_tc.
    int attn_tc_on = -1, sm_count = 1;
    template <int D>
    bool attn_prompt(const float* qq, const Layer& l, float* out, int T, int pos0) {
        const int Hq = c.n_head, rep = Hq / l.Hk;
        int hb = 1;   // (the query heads a block takes: what they share, the KV head's keys and values, is read once)
        while (hb < g4pa::NQ && rep % (2 * hb) == 0) hb *= 2;
        const int tb = g4pa::NQ / hb;
        const size_t tok = (size_t) Hq * D;
        g4pa::k_prompt_attn<D><<<dim3((T + tb - 1) / tb, Hq / hb), D / 2, sizeof(g4pa::Smem<D / 64>), s>>>(
            {qq, tok, D}, (const uint16_t*) l.Kc, (const uint16_t*) l.Vc, {out, tok, D}, T, Hq, l.Hk, hb, pos0,
            l.swa ? c.window : 0, l.slots, l.sinks, {nullptr, 0, 0}, nullptr);
        return true;
    }

    // MLA's attention of a prompt pass (DeepSeek 2, GLM-4.7-Flash), what strata::blocks::mla_forward computes: the
    // projections on MMQ, W_kb and W_vb on cuBLAS, a head a batch, and the attention in the latent space on
    // prompt_attn.cuh's kernel, chunk tokens at a time in blk_scratch.  MANTISSA_G4_ATTN_TC below 2: the block's.
    struct MlaRows {
        float *hn, *qa, *q, *kva, *q2, *qlat, *olat;
        __half* qn;
        size_t bytes;
    };
    static MlaRows mla_rows(const strata::core::AttnSpec& at, int E, int n, void* base) {
        const size_t N = (size_t) n, H = (size_t) at.n_head, R = (size_t) at.kv_lora_rank, Dv = (size_t) at.head_v;
        size_t off = 0;
        auto take = [&](size_t b) {
            float* p = (float*) ((uint8_t*) base + off);
            off = (off + b + 255) / 256 * 256;
            return p;
        };
        MlaRows r;
        r.hn = take(N * E * 4);
        r.qa = take(N * std::max(1, at.q_lora_rank) * 4);
        r.q = take(N * H * std::max({(size_t) at.head_k * 4, R * 2, Dv * 4}));   // (then olat in FP16, then the values)
        r.kva = take(N * (R + at.head_rope) * 4);
        r.qn = (__half*) take(N * H * (at.head_k - at.head_rope) * 2);
        r.q2 = take(N * H * at.head_rope * 4);
        r.qlat = take(N * H * std::max(R, Dv) * 4);                              // (then the values by head)
        r.olat = take(N * H * R * 4);
        r.bytes = off;
        return r;
    }
    bool mla_prompt_ok(const strata::core::AttnSpec& at) {
        return use_mmq && use_blas && prompt_attn_on() == 2 && at.kv_lora_rank == 512 &&
               (at.head_rope == 32 || at.head_rope == 64);
    }
    template <int DR>
    void mla_attn(const MlaRows& r, const strata::blocks::MlaCache& mc, int H, int n, int pos0) {
        int hb = 1;
        while (hb < g4pa::NQ && H % (2 * hb) == 0) hb *= 2;
        const int tb = g4pa::NQ / hb;
        g4pa::k_prompt_attn<512, DR, true><<<dim3((n + tb - 1) / tb, H / hb), 256, sizeof(g4pa::Smem<8, DR>), s>>>(
            {r.qlat, 512, (size_t) n * 512}, (const uint16_t*) mc.latent, nullptr, {r.olat, 512, (size_t) n * 512}, n, H, 1,
            hb, pos0, 0, mc.slots, nullptr, {r.q2, DR, (size_t) n * DR}, (const uint16_t*) mc.k_rope);
    }
    void mla_prompt(int li, int T, int pos0) {
        const Layer& l = L[li];
        const strata::core::AttnSpec& at = spec.layers[(size_t) li].attn;
        const strata::blocks::MlaWeights& w = l.mw;
        const int E = c.n_embd, H = at.n_head, R = at.kv_lora_rank, rope = at.head_rope, nope = at.head_k - rope, Dv = at.head_v;
        const float scale = at.scale > 0 ? at.scale : 1.0f / std::sqrt((float) at.head_k), one = 1.0f, zero = 0.0f;
        const double* inv = rope_inv_of(false, rope, at.rope.base, nullptr);
        auto product = [&](const strata::blocks::Linear& m, const float* in, float* out, int n) {
            mv_raw(m.w, m.type, m.n_in, m.n_out, in, out, n);
        };
        // y [H][n][rows] = W[h] [rows][cols] x [H][n][cols]
        auto by_head = [&](const void* W, int rows, int cols, const __half* in, float* out, int n, const float* alpha) {
            const cublasStatus_t st = cublasGemmStridedBatchedEx(
                blas, CUBLAS_OP_T, CUBLAS_OP_N, rows, n, cols, alpha, W, CUDA_R_16F, cols, (long long) rows * cols, in,
                CUDA_R_16F, cols, (long long) n * cols, &zero, out, CUDA_R_32F, rows, (long long) n * rows, H,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            if (st != CUBLAS_STATUS_SUCCESS) die("cuBLAS: MLA's heads failed (" + std::to_string((int) st) + ")");
        };
        for (int t0 = 0; t0 < T; t0 += chunk) {
            const int n = std::min(chunk, T - t0), p0 = pos0 + t0;
            const MlaRows r = mla_rows(at, E, n, blk_scratch);
            const float* in = h + (size_t) t0 * E;
            float* out = o + (size_t) t0 * E;
            rms(in, w.attn_norm, r.hn, E, n);
            if (at.q_lora_rank > 0) {
                product(w.q_a, r.hn, r.qa, n);
                rms(r.qa, w.q_a_norm, r.qa, at.q_lora_rank, n);
                product(w.q_b, r.qa, r.q, n);
            } else {
                product(w.q, r.hn, r.q, n);
            }
            product(w.kv_a, r.hn, r.kva, n);
            // (the check's copies, in the buffer's second half: the products' own checks use the first)
            const size_t nq = (size_t) n * H * at.head_k, nk = (size_t) n * (R + rope), nv = (size_t) n * H * Dv;
            const bool checked = check_on() && (size_t) n * E * 3 <= chk_cap / 2 && nq + nk + 2 * nv <= chk_cap / 2;
            float *cq = chk_buf + chk_cap / 2, *ck = cq + nq, *cv = ck + nk, *cref = cv + nv;
            if (checked) {
                CK(cudaMemcpyAsync(cq, r.q, nq * 4, cudaMemcpyDeviceToDevice, s));
                CK(cudaMemcpyAsync(ck, r.kva, nk * 4, cudaMemcpyDeviceToDevice, s));
            }
            k_mla_kv<<<n, TB, 0, s>>>(r.kva, w.kv_a_norm, c.eps, (__half*) l.mc.latent, (__half*) l.mc.k_rope, R, rope, p0,
                                      l.mc.slots, inv, at.rope.neox);
            k_mla_q<<<n, TB, 0, s>>>(r.q, r.qn, r.q2, n, H, nope, rope, p0, scale, inv, at.rope.neox);
            by_head(w.k_b, R, nope, r.qn, r.qlat, n, &scale);
            if (rope == 64) mla_attn<64>(r, l.mc, H, n, p0);
            else mla_attn<32>(r, l.mc, H, n, p0);
            const size_t nl = (size_t) n * H * R;
            k_to_f16<<<(unsigned) ((nl + TB - 1) / TB), TB, 0, s>>>(r.olat, (__half*) r.q, nl);
            by_head(w.v_b, Dv, R, (const __half*) r.q, r.qlat, n, &one);
            k_heads_back<<<n, TB, 0, s>>>(r.qlat, r.q, n, H, Dv);
            if (checked) CK(cudaMemcpyAsync(cv, r.q, nv * 4, cudaMemcpyDeviceToDevice, s));
            product(w.o, r.q, out, n);
            if (checked) {   // (against the block's; the cache is then the block's too)
                // Counted: the attention from the same products of q and kv, up to the values o reads (the products have
                // their own checks).  Told apart at the end: the whole layer, whose five products round their inputs to 8
                // bits each its own way, and the block against itself with its input moved by a millionth.
                const size_t nE = (size_t) n * E;
                float *in2 = chk_buf + nE, *moved = in2 + nE;
                const strata::blocks::MlaGiven same{cq, ck, cref};
                k_nudge<<<(unsigned) ((nE + TB - 1) / TB), TB, 0, s>>>(in, in2, nE);
                if (!strata::blocks::mla_forward(at, E, c.eps, w, L[li].mc, in, nullptr, n, p0, blk_scratch, s, nullptr, &same))
                    die("layer " + std::to_string(li) + ": the MLA block refused it");
                chk_mla[0].add(check_cmp(cv, cref, nv, "MLA attention", li, n, p0, H));
                if (!strata::blocks::mla_forward(at, E, c.eps, w, L[li].mc, in2, moved, n, p0, blk_scratch, s) ||
                    !strata::blocks::mla_forward(at, E, c.eps, w, L[li].mc, in, chk_buf, n, p0, blk_scratch, s))
                    die("layer " + std::to_string(li) + ": the MLA block refused it");
                chk_mla[1].add(check_diff(out, chk_buf, nE));
                chk_mla[2].add(check_diff(moved, chk_buf, nE));
            }
        }
    }
    // A decode pass's attention on the same kernel, its keys split over as many blocks as the GPU runs at once (Dec): what
    // the heads of a KV head and the pass's tokens share is read once, where k_attn_dec reads it once each - a full layer
    // of Gemma 4 26B-A4B after 8,000 tokens took 1 ms of a round's 46.  keys: how many the pass may see; last: the last
    // position read.  false: the others' (no tensor cores, a pass the sums' buffer is short for)
    template <int D, int DR = 0>
    bool attn_split(const g4pa::RowsIn& qq, const void* K, const void* V, float* out, int T, int Hq, int Hk, int pos0,
                    int window, int ring, int keys, const int* dpos, int last, float scale, const float* sinks,
                    const g4pa::RowsIn& q2 = {nullptr, 0, 0}, const void* K2 = nullptr) {
        if (prompt_attn_on() != 2) return false;
        const int rep = Hq / Hk;
        int hb = 1, xy = 1 << 30;   // (a block's heads, a divisor of those that share a KV head: the fewest blocks)
        for (int b = 1; b <= std::min(rep, g4pa::NQ); ++b)
            if (const int tb = g4pa::NQ / b, blocks = (T + tb - 1) / tb * (Hq / b); rep % b == 0 && blocks < xy) hb = b, xy = blocks;
        constexpr int per_sm = D == 512 ? 1 : D == 256 ? 3 : 6;   // (blocks at once on an SM, by their shared memory)
        const int n = std::max(1, std::min({(sm_count * per_sm + xy - 1) / xy, kAttnSplits,
                                            (keys + g4pa::kSplitKeys - 1) / g4pa::kSplitKeys}));
        if (n > 1 && (size_t) T * Hq * n * (D + 2) > attn_part_cap) return false;
        g4pa::Dec dec;
        dec.part = n > 1 ? attn_part : nullptr;
        dec.pos = dpos;
        dec.n = n;
        dec.last = last;
        dec.scale = scale;
        const int tb = g4pa::NQ / hb;
        strata::kernels::pdl::launch(g4pa::k_prompt_attn<D, DR, true, true>, dim3((T + tb - 1) / tb, Hq / hb, n), dim3(D / 2),
                                     sizeof(g4pa::Smem<D / 64, DR>), s, qq, (const uint16_t*) K, (const uint16_t*) V,
                                     g4pa::RowsOut{out, (size_t) Hq * D, (size_t) D}, T, Hq, Hk, hb, pos0, window, ring, sinks, q2,
                                     (const uint16_t*) K2, dec);
        if (n > 1) strata::kernels::pdl::launch(k_attn_merge, dim3(Hq, T), dim3(TB), 0, s, attn_part, out, Hq, D, n, sinks);
        return true;
    }
    bool attn_split_d(int D, const float* qq, const void* K, const void* V, float* out, int T, int Hq, int Hk, int pos0,
                      int window, int ring, int keys, const int* dpos, int last, const float* sinks) {
        const g4pa::RowsIn r{qq, (size_t) Hq * D, (size_t) D};
        switch (D) {
        case 64: return attn_split<64>(r, K, V, out, T, Hq, Hk, pos0, window, ring, keys, dpos, last, 1.0f, sinks);
        case 128: return attn_split<128>(r, K, V, out, T, Hq, Hk, pos0, window, ring, keys, dpos, last, 1.0f, sinks);
        case 256: return attn_split<256>(r, K, V, out, T, Hq, Hk, pos0, window, ring, keys, dpos, last, 1.0f, sinks);
        case 512: return attn_split<512>(r, K, V, out, T, Hq, Hk, pos0, window, ring, keys, dpos, last, 1.0f, sinks);
        default: return false;
        }
    }
    // MLA's, for the block's forward of a decode pass (mla_forward's hook)
    bool mla_split(const strata::core::AttnSpec& at, const strata::blocks::MlaCache& mc, const float* qlat, const float* qrope,
                   float* olat, float scale, int T, int pos0, int keys, const int* dpos) {
        if (at.kv_lora_rank != 512 || T > cpu_max_t) return false;
        const int H = at.n_head;
        const g4pa::RowsIn q{qlat, (size_t) H * 512, 512}, q2{qrope, (size_t) H * at.head_k, (size_t) at.head_k};
        if (at.head_rope == 64)
            return attn_split<512, 64>(q, mc.latent, nullptr, olat, T, H, 1, pos0, 0, mc.slots, keys, dpos, 0x7fffffff, scale,
                                       nullptr, q2, mc.k_rope);
        if (at.head_rope == 32)
            return attn_split<512, 32>(q, mc.latent, nullptr, olat, T, H, 1, pos0, 0, mc.slots, keys, dpos, 0x7fffffff, scale,
                                       nullptr, q2, mc.k_rope);
        return false;
    }
    template <int D>
    bool attn_tc_d(const float* qq, const Layer& l, float* out, int T, int pos0) {
        static int ok = -1;   // (per D: the shared memory asked for once)
        const size_t sm = attn_tc_smem(D);
        if (ok < 0) {
            int dev = 0, optin = 0;
            cudaGetDevice(&dev);
            cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
            ok = (size_t) optin >= sm + 2 * AQ * 4 &&
                 cudaFuncSetAttribute(k_attn_tc<D>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm) == cudaSuccess;
            if (!ok) cudaGetLastError();
        }
        if (!ok) return false;
        const int Hq = c.n_head;
        k_attn_tc<D><<<dim3((T + AQ - 1) / AQ, Hq), 128, sm, s>>>(qq, l.Kc, l.Vc, out, T, Hq, l.Hk, Hq / l.Hk, pos0,
                                                                  l.swa ? c.window : 0, l.slots, l.sinks);
        return true;
    }
    // (a block's shared memory past the 48 KB a kernel gets unasked: heads of 512)
    template <int DR, bool LO, bool DEC = false>
    static bool attn_prompt_ready() {
        const bool ok = cudaFuncSetAttribute(g4pa::k_prompt_attn<512, DR, LO, DEC>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                             (int) sizeof(g4pa::Smem<8, DR>)) == cudaSuccess;
        if (!ok) cudaGetLastError();
        return ok;
    }
    int prompt_attn_on() {
        if (attn_tc_on < 0) {
            const char* env = std::getenv("MANTISSA_G4_ATTN_TC");
            attn_tc_on = env ? std::atoi(env) : 2;
            int dev = 0, major = 0;
            cudaGetDevice(&dev);
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
            cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev);
            if (attn_tc_on > 1)
                attn_tc_on = major >= 8 && attn_prompt_ready<0, true>() && attn_prompt_ready<32, true>() &&
                                     attn_prompt_ready<64, true>() && attn_prompt_ready<32, false>() &&
                                     attn_prompt_ready<64, false>() && attn_prompt_ready<0, true, true>() &&
                                     attn_prompt_ready<32, true, true>() && attn_prompt_ready<64, true, true>()
                                 ? 2 : 1;
        }
        return attn_tc_on;
    }
    bool attn_tc(const float* qq, const Layer& l, float* out, int T, int pos0) {
        if (prompt_attn_on() <= 0 || T < mm_min) return false;
        if (attn_tc_on == 2) switch (l.D) {
        case 64: return attn_prompt<64>(qq, l, out, T, pos0);
        case 128: return attn_prompt<128>(qq, l, out, T, pos0);
        case 256: return attn_prompt<256>(qq, l, out, T, pos0);
        case 512: return attn_prompt<512>(qq, l, out, T, pos0);
        default: return false;
        }
        switch (l.D) {
        case 64: return attn_tc_d<64>(qq, l, out, T, pos0);
        case 128: return attn_tc_d<128>(qq, l, out, T, pos0);
        case 256: return attn_tc_d<256>(qq, l, out, T, pos0);
        case 512: return attn_tc_d<512>(qq, l, out, T, pos0);
        default: return false;
        }
    }

    // Y = W X over ncols columns (X [ncols][n_in], Y [ncols][n_out]): a pass of mm_min tokens or more on MMQ / cuBLAS,
    // a shorter one on native_mmvq 8 columns at a time
    // same_x: xin is what the last product read, unchanged since (q, k and v of one input; the gate and up): its
    // int8 copy is used again when that product left it (one quantizing kernel, not three)
    void mv(const DW& w, const float* xin, float* yout, int ncols = 1, bool same_x = false) {
        mv_raw(w.p, w.type, w.n_in, w.n_out, xin, yout, ncols, same_x);
    }
    // Matrices that read the same x (q, k and v; a gate and its up), those of a type in one launch: the bits mv gives, and
    // the GPU not empty between them
    struct Out { const DW* w; float* y; };
    bool join_on = true;
    bool later_on = true;   // (a trial's switch: a pass's admissions queued after its launch)
    bool chain_on = true;   // (a trial's switch: a decode pass's small kernels fused - k_plain_mid, k_plain_end, MlaPass)
    double2* mla_tab = nullptr;   // [cpu_max_t][head_rope / 2]: a decode pass's angles for the MLA layers like mla_at
    const strata::core::AttnSpec* mla_at = nullptr;
    bool pdl_on = true;   // (a trial's switch: a kernel launched while the one before ends, pdl.hpp)
    void mv_same(std::initializer_list<Out> to, const float* xin, int ncols) {
        const Out* o = to.begin();
        const int n = (int) to.size();
        q8_from = nullptr;
        uint32_t done = 0;
        for (int i = 0; i < n; ++i) {
            if (done >> i & 1u) continue;
            const DW& w = *o[i].w;
            k::MmvqPart part[3];
            uint32_t group = 0;
            int ng = 0;
            for (int j = i; j < n && ng < 3; ++j)
                if (!(done >> j & 1u) && o[j].w->type == w.type && o[j].w->n_in == w.n_in) {
                    part[ng++] = {o[j].w->p, o[j].y, o[j].w->n_out};
                    group |= 1u << j;
                }
            if (ng > 1 && join_on && ncols <= 8 && k::native_mmvq_joins(w.type, w.n_in)) {
                quant(xin, w.n_in, ncols, true);
                if (k::native_mmvq_join(w.type, part, ng, q8, w.n_in, ncols, s)) { done |= group; continue; }
            }
            mv(w, xin, o[i].y, ncols, q8_from == xin);
        }
    }
    // x's int8 copy in q8, unless it is there (same_x: x is what it was)
    void quant(const float* x, int n_in, int cols, bool same_x) {
        if (same_x && q8_from == x && q8_nin == n_in && q8_cols == cols) return;
        k::native_quantize_q8_1(x, q8, n_in, cols, s);
        q8_from = x;
        q8_nin = n_in;
        q8_cols = cols;
    }
    // MANTISSA_G4_JOIN=2 (a trial's check): every layer's joined products against each alone, bit for bit, and both times
    void join_check() {
        std::vector<std::vector<DW>> sets;
        auto dw = [](const strata::blocks::Linear& l) { DW d; d.p = l.w; d.type = l.type; d.n_in = l.n_in; d.n_out = l.n_out; return d; };
        for (const Layer& l : L) {
            if (l.mla) sets.push_back({l.mw.q_a.w ? dw(l.mw.q_a) : dw(l.mw.q), dw(l.mw.kv_a)});
            else if (l.has_v) sets.push_back({l.q, l.k, l.v});
            else sets.push_back({l.q, l.k});
            if (l.gate.p) sets.push_back({l.gate, l.up});
            if (l.shg.p) sets.push_back({l.shg, l.shu});
        }
        size_t in = 0, out = 0;
        for (const auto& v : sets) {
            size_t o = 0;
            for (const DW& w : v) in = std::max(in, (size_t) w.n_in), o += (size_t) w.n_out;
            out = std::max(out, o);
        }
        std::vector<float> xs(in * 8), a(out * 8), b(out * 8);
        std::mt19937 rng(1);
        for (float& v : xs) v = (float) ((int) (rng() % 4001) - 2000) / 1000.0f;
        float *x = nullptr, *y = nullptr;
        CK(cudaMalloc(&x, xs.size() * 4));
        CK(cudaMalloc(&y, a.size() * 4));
        CK(cudaMemcpy(x, xs.data(), xs.size() * 4, cudaMemcpyHostToDevice));
        const bool was = join_on;
        for (const int T : {1, 5}) {
            double ms[2] = {0, 0};
            long other = 0, joined = 0, n = 0;
            for (const auto& v : sets) {
                size_t total = 0;
                Out o[3];
                for (size_t i = 0; i < v.size(); ++i) { o[i] = {&v[i], y + total * T}; total += (size_t) v[i].n_out; }
                auto run = [&](bool on, std::vector<float>& to) {
                    join_on = on;
                    auto one = [&] { v.size() == 3 ? mv_same({o[0], o[1], o[2]}, x, T) : mv_same({o[0], o[1]}, x, T); };
                    one();
                    CK(cudaStreamSynchronize(s));
                    const double t0 = now_s();
                    for (int i = 0; i < 20; ++i) one();
                    CK(cudaStreamSynchronize(s));
                    ms[on] += (now_s() - t0) / 20 * 1e3;
                    CK(cudaMemcpy(to.data(), y, total * T * 4, cudaMemcpyDeviceToHost));
                };
                run(false, a);
                run(true, b);
                joined += v[0].type == v[1].type && k::native_mmvq_joins(v[0].type, v[0].n_in);
                n += (long) (total * T);
                for (size_t i = 0; i < total * T; ++i) other += std::memcmp(&a[i], &b[i], 4) != 0;
            }
            std::fprintf(stderr, "gemma4: join check: %d tokens, %zu groups of products, %ld joined: %ld of %ld values with other bits; %.3f ms each alone, %.3f joined\n",
                         T, sets.size(), joined, other, n, ms[0], ms[1]);
        }
        join_on = was;
        CK(cudaFree(x));
        CK(cudaFree(y));
    }
    // MANTISSA_G4_JOIN=2: a decode pass's fused small kernels (chain_on) against the ones they stand for, on made-up rows:
    // the first MLA layer's attention with a pass's angles and normed input, and both ends of the feed-forward
    void chain_check() {
        const int E = c.n_embd;
        std::mt19937 rng(2);
        std::vector<float> host((size_t) 5 * E * 5);
        for (float& v : host) v = (float) ((int) (rng() % 4001) - 2000) / 500.0f;
        float* d = nullptr;   // five rows in, then the outputs of the two ways
        CK(cudaMalloc(&d, host.size() * 4 * 2));
        CK(cudaMemcpy(d, host.data(), host.size() * 4, cudaMemcpyHostToDevice));
        const size_t row = (size_t) 5 * E;
        float *in = d, *in2 = d + row, *in3 = d + 2 * row, *out = d + 5 * row;
        auto other = [&](const float* a, const float* b, size_t n) {
            std::vector<float> x(n), y(n);
            CK(cudaStreamSynchronize(s));
            CK(cudaMemcpy(x.data(), a, n * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(y.data(), b, n * 4, cudaMemcpyDeviceToHost));
            long k = 0;
            for (size_t i = 0; i < n; ++i) k += std::memcmp(&x[i], &y[i], 4) != 0;
            return k;
        };
        const auto add = [&](const float* a, const float* b, float* y, int T) {
            strata::kernels::pdl::launch(k_add, dim3(nblk(T * E)), dim3(TB), 0, s, a, b, y, T * E);
        };
        for (const int T : {1, std::max(2, std::min(5, cpu_max_t))}) {
            const size_t n = (size_t) T * E;
            const float* w = L[0].attn_norm;
            add(in, in2, out, T);
            rms(out, w, out + row, E, T);
            strata::kernels::pdl::launch(k_plain_mid, dim3(T), dim3(TB), 0, s, in, in2, out + 2 * row, w, out + 3 * row, E, c.eps);
            long bad = other(out, out + 2 * row, n) + other(out + row, out + 3 * row, n);
            add(in2, in3, out, T);
            add(in, out, out, T);
            rms(out, w, out + row, E, T);
            strata::kernels::pdl::launch(k_plain_end, dim3(T), dim3(TB), 0, s, in, in2, in3, out + 2 * row, E, c.eps, w, out + 3 * row);
            bad += other(out, out + 2 * row, n) + other(out + row, out + 3 * row, n);
            size_t values = 4 * n;
            double ms[2] = {0, 0};
            if (mla_tab && T <= cpu_max_t) {
                int li = 0;
                while (!L[li].mla) ++li;
                Layer& l = L[li];
                rms(in, l.attn_norm, out + 2 * row, E, T);
                for (const int on : {0, 1}) {
                    strata::blocks::MlaPass ready;
                    if (on) ready = {mla_tab, out + 2 * row};
                    auto one = [&] {
                        if (on) strata::blocks::mla_angles(*mla_at, mla_tab, T, 0, nullptr, s);
                        if (!strata::blocks::mla_forward(spec.layers[li].attn, E, c.eps, l.mw, l.mc, in, out + on * row, T, 0, blk_scratch, s,
                                                         nullptr, nullptr, {}, &ready))
                            die("the chain check: the MLA block refused it");
                    };
                    one();
                    CK(cudaStreamSynchronize(s));
                    const double t0 = now_s();
                    for (int i = 0; i < 40; ++i) one();
                    CK(cudaStreamSynchronize(s));
                    ms[on] = (now_s() - t0) / 40 * 1e3;
                }
                bad += other(out, out + row, n);
                values += n;
            }
            std::fprintf(stderr, "gemma4: chain check: %d tokens: %ld of %zu values with other bits; an MLA attention %.3f ms, %.3f fused\n",
                         T, bad, values, ms[0], ms[1]);
        }
        CK(cudaFree(d));
    }
    const float* q8_from = nullptr;   // what q8 holds: mv_vec's input, its width and columns
    int q8_nin = 0, q8_cols = 0;
    void mv_raw(const void* p, int type, int n_in, int n_out, const float* xin, float* yout, int ncols = 1,
                bool same_x = false) {
        if (!same_x) q8_from = nullptr;   // (another input, or the same place written again)
        if (ncols >= mm_min) {
            const bool plain = type == 0 || type == 1 || type == 30;
            if (plain ? mm_plain(p, type, n_in, n_out, xin, yout, ncols) : mm_q(p, type, n_in, n_out, xin, yout, ncols)) {
                if (check_on()) check_mm(p, type, n_in, n_out, xin, yout, ncols);
                return;
            }
        }
        mv_vec(p, type, n_in, n_out, xin, yout, ncols, same_x);
    }

    // MANTISSA_G4_CHECK=1 (a debugging aid, slow): every product and attention of a pass of mm_min tokens or more done
    // again the old way and compared; the ones that differ by more than 2% of their largest value, or hold a NaN, are
    // printed (the first 40), and a count at the end.
    int chk = -1;
    float* chk_buf = nullptr;
    size_t chk_cap = 0;
    float* chk_dev = nullptr;   // max |a - b|, max |b|, NaNs in a
    long chk_n = 0, chk_bad = 0;
    const char* chk_what = "";
    int chk_layer = -1;
    float chk_tol = 0.02f;          // MANTISSA_G4_CHECK_TOL
    bool check_on() {
        if (chk < 0) {
            const char* env = std::getenv("MANTISSA_G4_CHECK");
            chk = env && std::atoi(env) != 0;
            if (const char* t = std::getenv("MANTISSA_G4_CHECK_TOL")) chk_tol = (float) std::atof(t);
            if (chk) {
                chk_cap = (size_t) 64 << 20;   // floats
                CK(cudaMalloc(&chk_buf, chk_cap * 4));
                CK(cudaMalloc(&chk_dev, 16));
            }
        }
        return chk == 1;
    }
    struct CheckSum {   // the comparisons' largest differences, each over its reference's largest value
        long n = 0;
        double sum = 0, worst = 0;
        void add(const std::array<float, 3>& d) {
            const double r = d[1] > 0 ? d[0] / d[1] : 0;
            ++n, sum += r, worst = std::max(worst, r);
        }
    } chk_mla[3];
    std::array<float, 3> check_diff(const float* got, const float* ref, size_t n) {   // max |diff|, max |ref|, NaN
        CK(cudaMemsetAsync(chk_dev, 0, 16, s));
        k_cmp<<<(unsigned) std::min<size_t>((n + TB - 1) / TB, 4096), TB, 0, s>>>(got, ref, n, chk_dev);
        std::array<float, 3> h3{};
        CK(cudaMemcpyAsync(h3.data(), chk_dev, 12, cudaMemcpyDeviceToHost, s));
        CK(cudaStreamSynchronize(s));
        return h3;
    }
    std::array<float, 3> check_cmp(const float* got, const float* ref, size_t n, const char* kind, int a0, int a1, int a2, int a3) {
        const std::array<float, 3> h3 = check_diff(got, ref, n);
        ++chk_n;
        const bool bad = h3[2] > 0 || h3[0] > chk_tol * h3[1];
        if (bad && chk_bad++ < 40)
            std::fprintf(stderr, "gemma4: check layer %d %s %s (%d %d %d %d): max |diff| %.4g of max %.4g, NaN %.0f\n",
                         chk_layer, kind, chk_what, a0, a1, a2, a3, h3[0], h3[1], h3[2]);
        return h3;
    }
    void check_mm(const void* p, int type, int n_in, int n_out, const float* xin, const float* y, int ncols) {
        const size_t n = (size_t) ncols * n_out;
        if (n > chk_cap) return;
        mv_vec(p, type, n_in, n_out, xin, chk_buf, ncols);
        check_cmp(y, chk_buf, n, "product", type, n_in, n_out, ncols);
    }

    // Y = W X the decode's way: native_mmvq 8 columns at a time (F32 / F16 / BF16: a column at a time)
    void mv_vec(const void* p, int type, int n_in, int n_out, const float* xin, float* yout, int ncols,
                bool same_x = false) {
        for (int c0 = 0; c0 < ncols; c0 += 8) {
            const int nc = std::min(8, ncols - c0);
            const float* xc = xin + (size_t) c0 * n_in;
            float* yc = yout + (size_t) c0 * n_out;
            switch (type) {
            case 0:
            case 1:
            case 30:
                for (int j = 0; j < nc; ++j) {
                    const float* xj = xc + (size_t) j * n_in;
                    float* yj = yc + (size_t) j * n_out;
                    if (type == 0) k_mv_plain<float><<<(n_out + 7) / 8, 256, 0, s>>>((const float*) p, xj, yj, n_in, n_out);
                    else if (type == 1) k_mv_plain<__half><<<(n_out + 7) / 8, 256, 0, s>>>((const __half*) p, xj, yj, n_in, n_out);
                    else k_mv_plain<__nv_bfloat16><<<(n_out + 7) / 8, 256, 0, s>>>((const __nv_bfloat16*) p, xj, yj, n_in, n_out);
                }
                break;
            default:
                if (!(same_x && ncols <= 8 && q8_from == xc && q8_nin == n_in && q8_cols == nc)) {
                    k::native_quantize_q8_1(xc, q8, n_in, nc, s);
                    q8_from = xc;
                    q8_nin = n_in;
                    q8_cols = nc;
                }
                k::native_mmvq(type, p, q8, yc, n_in, n_out, nc, s);
            }
        }
    }

    // The vocabulary's matrix in two passes (head_passes.cuh): the best kHeadWant words of a row get their exact score, the
    // bits native_mmvq would give them; a sampler looks at 64.  MANTISSA_G4_HEAD2=0: read whole.
    static constexpr int kHeadWant = 8192;
    uint32_t* d_head_count = nullptr;
    // w's bytes laid out for it, where it has a type and a size the passes take
    void head_lay(DW& w) {
        const int nsb = w.n_in / 256, tiles = w.n_out / g4hd::ROWS;
        if (w.tiles || w.n_in % 256 || w.n_out % g4hd::ROWS || w.n_out < 4 * kHeadWant || ((uintptr_t) w.p & 15)) return;
        if (w.type == 8) w.tiles = g4hd::lay<g4hd::Q8>(w.p, nsb, tiles, s);
        else if (w.type == 13) w.tiles = g4hd::lay<g4hd::Q5>(w.p, nsb, tiles, s);
        else if (w.type == 14) w.tiles = g4hd::lay<g4hd::Q6>(w.p, nsb, tiles, s);
        else if (w.type == 2) w.tiles = g4hd::lay<g4hd::Q4>(w.p, nsb, tiles, s);
        if (!w.tiles || d_head_count) return;
        CK(cudaMalloc(&d_head_count, g4hd::COUNTS * 4));
        CK(cudaMemsetAsync(d_head_count, 0, g4hd::COUNTS * 4, s));
    }
    // the model's own, its MTP block's and its MTP drafter's, at the end of the load
    std::vector<uint8_t> head_file[3];   // MANTISSA_G4_HEAD2=2, a test: the file's bytes, so that a request may change way
    void head_start() {
        const char* v = std::getenv("MANTISSA_G4_HEAD2");
        const int way = v ? std::atoi(v) : 1;
        if (way == 0) return;
        const bool one = nx_head.p == head.p;
        DW* w[3] = {&head, one ? nullptr : &nx_head, nullptr};   // (the MTP drafter's reads one row at a time: 0.55 ms whole, 0.69 in two passes)
        for (int i = 0; i < 3; ++i) {
            if (!w[i] || !w[i]->p || w[i]->n_in % 256) continue;
            if (way == 2) {
                head_file[i].resize(k::native_mmvq_weight_bytes(w[i]->type, w[i]->n_in, w[i]->n_out));
                CK(cudaMemcpy(head_file[i].data(), w[i]->p, head_file[i].size(), cudaMemcpyDeviceToHost));
                head_check(*w[i], head_file[i]);
            } else
                head_lay(*w[i]);
        }
        if (one) nx_head = head;
        if (head.tiles) std::fprintf(stderr, "gemma4: the vocabulary's matrix (%s) read in two passes\n", strata::ggml_type_name(head.type));
    }
    void head_way(bool two) {
        if (head_file[0].empty() || two == head.tiles) return;
        CK(cudaStreamSynchronize(s));
        const bool one = nx_head.p == head.p;
        DW* w[3] = {&head, one ? nullptr : &nx_head, nullptr};   // (the MTP drafter's reads one row at a time: 0.55 ms whole, 0.69 in two passes)
        for (int i = 0; i < 3; ++i) {
            if (head_file[i].empty()) continue;
            if (two) { head_lay(*w[i]); continue; }
            CK(cudaMemcpy((void*) w[i]->p, head_file[i].data(), head_file[i].size(), cudaMemcpyHostToDevice));
            w[i]->tiles = false;
        }
        if (one) nx_head = head;
    }
    // MANTISSA_G4_HEAD2=2: the two passes' scores of eight of the table's own rows against native_mmvq's, and both ways' times
    void head_check(DW& w, const std::vector<uint8_t>& file) {
        const int N = w.n_out, E = w.n_in, C = g4hd::COLS;
        std::vector<float> in((size_t) C * E), a((size_t) C * N), b((size_t) C * N);
        const size_t rb = file.size() / N;
        for (int c = 0; c < C; ++c)
            if (!dequant_row(w.type, file.data() + (size_t) (1000 + 7919 * c) * rb, E, in.data() + (size_t) c * E)) return;
        float *x = nullptr, *y = nullptr;
        CK(cudaMalloc(&x, in.size() * 4));
        CK(cudaMalloc(&y, a.size() * 4));
        CK(cudaMemcpy(x, in.data(), in.size() * 4, cudaMemcpyHostToDevice));
        const auto time = [&](int rows) {
            for (int i = 0; i < 3; ++i) head_mv(w, x, y, rows, false, false);
            CK(cudaStreamSynchronize(s));
            const double t0 = now_s();
            for (int i = 0; i < 40; ++i) head_mv(w, x, y, rows, false, false);
            CK(cudaStreamSynchronize(s));
            return (now_s() - t0) / 40 * 1e3;
        };
        double ms[2][3];
        const int rows[3] = {1, 3, 5};
        for (int i = 0; i < 3; ++i) ms[0][i] = time(rows[i]);
        mv_vec(w.p, w.type, E, N, x, y, C);
        CK(cudaStreamSynchronize(s));
        CK(cudaMemcpy(a.data(), y, a.size() * 4, cudaMemcpyDeviceToHost));
        head_lay(w);
        if (w.tiles) {
            for (int i = 0; i < 3; ++i) ms[1][i] = time(rows[i]);
            long other[2] = {0, 0}, kept = 0, lost = 0;
            for (const bool all : {true, false}) {
                head_mv(w, x, y, C, all, false);
                CK(cudaStreamSynchronize(s));
                CK(cudaMemcpy(b.data(), y, b.size() * 4, cudaMemcpyDeviceToHost));
                for (int c = 0; c < C; ++c) {
                    const float *p = a.data() + (size_t) c * N, *q = b.data() + (size_t) c * N;
                    std::vector<float> best(p, p + N);
                    std::nth_element(best.begin(), best.begin() + 63, best.end(), std::greater<float>());
                    for (int r = 0; r < N; ++r) {
                        const bool out = !all && q[r] == -INFINITY;
                        lost += out && p[r] >= best[63];
                        kept += !all && !out;
                        other[all ? 0 : 1] += !out && std::memcmp(p + r, q + r, 4) != 0;
                    }
                }
            }
            std::fprintf(stderr, "gemma4: head check: %s %d x %d: %ld of %ld scores with other bits, %ld of the %ld kept a row; %ld of the best 64 lost; "
                         "ms for 1, 3, 5 rows: %.3f %.3f %.3f whole, %.3f %.3f %.3f in two passes\n", strata::ggml_type_name(w.type), E, N, other[0],
                         (long) C * N, other[1], kept / C, lost, ms[0][0], ms[0][1], ms[0][2], ms[1][0], ms[1][1], ms[1][2]);
        }
        cudaFree(x);
        cudaFree(y);
    }
    // logits = head x, for rows rows: all of them exact, or the kHeadWant best and -inf (`keep`: their rough score) for the others
    void head_mv(const DW& w, const float* xin, float* y, int rows, bool all, bool keep) {
        if (!w.tiles) return mv(w, xin, y, rows);
        q8_from = nullptr;
        for (int c = 0; c < rows; c += g4hd::COLS) {
            const int nc = std::min(g4hd::COLS, rows - c), want = all ? w.n_out : kHeadWant;
            float* yc = y + (size_t) c * w.n_out;
            k::native_quantize_q8_1(xin + (size_t) c * w.n_in, q8, w.n_in, nc, s);
            if (w.type == 8) g4hd::logits<g4hd::Q8>(w.p, q8, w.n_in / 256, w.n_out, nc, want, keep, yc, d_head_count, s);
            else if (w.type == 13) g4hd::logits<g4hd::Q5>(w.p, q8, w.n_in / 256, w.n_out, nc, want, keep, yc, d_head_count, s);
            else if (w.type == 2) g4hd::logits<g4hd::Q4>(w.p, q8, w.n_in / 256, w.n_out, nc, want, keep, yc, d_head_count, s);
            else g4hd::logits<g4hd::Q6>(w.p, q8, w.n_in / 256, w.n_out, nc, want, keep, yc, d_head_count, s);
        }
    }

    void rms(const float* xin, const float* w, float* yout, int n, int rows = 1, float scale = 1.0f) {
        strata::kernels::pdl::launch(k_rms, dim3(rows), dim3(TB), 0, s, xin, w, yout, n, c.eps, scale);
    }

    void load(const std::string& path, double cache_gb) {
        g = std::make_unique<Gguf>(path);
        const strata::MetaValue* arch = g->get("general.architecture");
        // The engine composes each layer from its ModelSpec (src/core/model_spec.cpp): GQA, sliding GQA or MLA attention
        // (src/blocks), a dense, routed or routed + shared-expert feed-forward, a softmax or sigmoid router; Gemma 4 has
        // its own path besides (its norms, its dense MLP beside the experts, GELU).  The architectures below are the
        // ones checked against llama.cpp (gpu-job's moe part: the same tokens); another whose layers are all of these
        // kinds is tried with --arch-untested, and the layer checks below still stop it at a block it does not take.
        static const char* const kChecked[] = {"gemma4", "qwen3moe", "deepseek2"};
        const std::string an = arch ? arch->s : std::string("?");
        if (std::find(std::begin(kChecked), std::end(kChecked), an) == std::end(kChecked) && !any_arch)
            die("architecture " + an + ": not checked in this engine yet (it runs gemma4, qwen3moe and deepseek2; "
                "--arch-untested tries it when its layers are of the kinds the engine composes - tools/gguf_inspect.py)");
        arch_checked = std::find(std::begin(kChecked), std::end(kChecked), an) != std::end(kChecked);
        arch_name = an;
        const std::string A = arch->s + ".";
        c.gemma = arch->s == "gemma4";
        // the layers as ModelSpec reads them (src/core/model_spec.cpp: the description the engines share), checked
        // against what this engine runs: sliding and full GQA layers, each with a MoE and a dense block beside it
        std::string err;
        if (!strata::core::read_model_spec(g->first(), spec, err, g->others())) die(err);
        c.n_embd = spec.n_embd;
        n_trunk = spec.n_layer;
        if (nextn_want && !c.gemma && !nextn_file.empty()) {   // (the block's layer as that file describes it)
            strata::core::ModelSpec ms;
            std::string merr;
            const strata::GgufFile& mf = g->add_part(nextn_file);
            if (!strata::core::read_model_spec(mf, ms, merr)) die(nextn_file + ": " + merr);
            // (its layer after the model's: counted as an MTP layer, or as one more layer by a file that does not say)
            std::vector<strata::core::LayerSpec> all = ms.layers;
            all.insert(all.end(), ms.nextn_layers.begin(), ms.nextn_layers.end());
            if (ms.arch != spec.arch || ms.n_embd != spec.n_embd || (int) all.size() <= spec.n_layer ||
                all[(size_t) spec.n_layer].attn.kind == strata::core::AttnKind::None)
                die(nextn_file + ": not an MTP block for this model (" + ms.arch + ", no layer " +
                    std::to_string(spec.n_layer) + " with attention)");
            spec.nextn_layers.assign(all.begin() + spec.n_layer, all.end());
        }
        if (nextn_want && !c.gemma && !spec.nextn_layers.empty()) {
            const std::string np = "blk." + std::to_string(spec.n_layer) + ".nextn.";
            if (g->find(np + "eh_proj.weight") && g->find(np + "enorm.weight") && g->find(np + "hnorm.weight")) {
                spec.layers.push_back(spec.nextn_layers[0]);
                nx = true;
            } else {
                std::fprintf(stderr, "gemma4: the GGUF's MTP block has no %seh_proj / enorm / hnorm: no MTP\n", np.c_str());
            }
        }
        c.n_layers = (int) spec.layers.size();   // (with the MTP block: the model's layers and it)
        c.eps = spec.eps;
        c.softcap = spec.logit_softcap;
        c.emb_scale = spec.embed_scaled ? std::sqrt((float) c.n_embd) : 1.0f;
        if (const strata::MetaValue* rs = g->get(A + "rope.scaling.type"))
            if (rs->s == "yarn" && meta_f(*g, A + "rope.scaling.factor", 1.0f) > 1.0f)
                die("YaRN rope scaling (" + A + "rope.scaling.factor): not in this engine yet");
        if (c.gemma && meta_i(*g, A + "attention.shared_kv_layers", 0)) die("shared KV layers (Gemma 4 E2B / E4B): not in this engine yet");
        if (c.gemma && meta_i(*g, A + "embedding_length_per_layer_input", 0)) die("per-layer embeddings (Gemma 4 E2B / E4B): not in this engine yet");
        for (int i = 0; i < c.n_layers; ++i) {
            const strata::core::LayerSpec& ls = spec.layers[(size_t) i];
            const strata::core::AttnSpec& at = ls.attn;
            const bool sw = at.kind == strata::core::AttnKind::Sliding;
            const bool mla = at.kind == strata::core::AttnKind::Mla && !c.gemma;
            if (!sw && !mla && at.kind != strata::core::AttnKind::Full)
                die("layer " + std::to_string(i) + ": " + strata::core::name(at.kind) + " attention, not this engine's");
            const bool dense = ls.ffn.kind == strata::core::FfnKind::Dense && !c.gemma;
            if (ls.ffn.kind != strata::core::FfnKind::Moe && !dense)
                die("layer " + std::to_string(i) + ": a dense layer, not in this engine yet (it is made for the mixture-of-experts ones)");
            if (!c.gemma) {
                if (!mla && (at.head_v != at.head_k || at.v_is_k || at.output_gate))   // (sinks: the shared block's)
                    die("layer " + std::to_string(i) + ": an attention form this engine does not take yet");
                c.silu = ls.ffn.act == strata::core::Activation::SwiGlu;
                if (!c.silu) die("an activation other than SwiGLU in a non-Gemma model");
                if (!dense) {
                    c.norm_topk = ls.ffn.norm_topk;
                    c.sigmoid = ls.ffn.gating == strata::core::Gating::Sigmoid;
                    c.w_scale = ls.ffn.weights_scale;
                    c.n_group = ls.ffn.n_group;
                    c.n_group_used = ls.ffn.n_group_used;
                }
            }
            if (i == 0 || c.n_head == 0) c.n_head = at.n_head;
            if (at.n_head != c.n_head) die("layer " + std::to_string(i) + ": " + std::to_string(at.n_head) + " heads");
            c.n_head_kv.push_back(at.n_head_kv);
            c.swa.push_back(sw);
            if (!mla) {   // (a kind's rope: its layers', a NoPE layer's 0 aside - Flint's full layers)
                (sw ? c.head_swa : c.head_full) = at.head_k;
                if (at.rope.n_rot) (sw ? c.rot_swa : c.rot_full) = at.rope.n_rot;
                (sw ? c.base_swa : c.base_full) = at.rope.base;
            }
            if (sw) c.window = at.window;
            if (ls.ffn.kind == strata::core::FfnKind::Moe) {
                c.n_expert = ls.ffn.n_expert;
                c.n_used = ls.ffn.n_used;
            }
        }
        if (c.n_used > 64) die("more than 64 experts a token");
        if (c.n_group > 1 && (!c.sigmoid || c.n_group > 32 || c.n_expert % c.n_group || c.n_expert / c.n_group < 2 ||
                              c.n_group_used * (c.n_expert / c.n_group) < c.n_used))
            die("group-limited routing of " + std::to_string(c.n_expert) + " experts in " + std::to_string(c.n_group) +
                " groups" + (c.sigmoid ? "" : " with a softmax router") + ": not in this engine yet");
        if (c.gemma && (!c.head_full || !c.head_swa)) die("a Gemma 4 with only sliding or only full layers: not in this engine yet");
        // The engine's own attention (its fused QKV kernel, tensor cores, the big prompt passes, the KV cache lent to
        // the experts) for the other models too, when every GQA layer is of the forms its kernels take: Q / K norms
        // or none, NEOX or NORM rope or none, V as wide as K, sinks or none, no output gate, one head width and one rope
        // width a kind of layer.  Else the shared GQA block (src/blocks), as with --attn-blocks 1.
        if (!c.gemma && !attn_blocks) {
            std::string why;
            for (int i = 0; i < c.n_layers && why.empty(); ++i) {
                const strata::core::AttnSpec& at = spec.layers[(size_t) i].attn;
                if (at.kind == strata::core::AttnKind::Mla) continue;
                const bool sw = at.kind == strata::core::AttnKind::Sliding;
                const int head = sw ? c.head_swa : c.head_full, rot = sw ? c.rot_swa : c.rot_full;
                if (at.head_v != at.head_k || at.v_is_k || at.output_gate)
                    why = "layer " + std::to_string(i) + "'s attention form";
                else if (at.head_k != head || at.head_k > 32 * ADPL || at.head_k % 32)
                    why = "layer " + std::to_string(i) + "'s head width " + std::to_string(at.head_k);
                else if (at.rope.n_rot && (at.rope.n_rot != rot || at.rope.n_rot % 2 || at.rope.n_rot / 2 > 256))
                    why = "layer " + std::to_string(i) + "'s rope over " + std::to_string(at.rope.n_rot) + " dims";
                else if (at.rope.base != (sw ? c.base_swa : c.base_full))
                    why = "layer " + std::to_string(i) + "'s rope base";
            }
            if (!why.empty()) {
                attn_blocks = true;
                std::fprintf(stderr, "gemma4: the attention through the shared GQA block (%s)\n", why.c_str());
            }
        }
        embd = T("token_embd.weight");
        c.n_vocab = (int) embd->shape[1];

        CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
        const double t0 = now_s();
        head_tied = !g->find("output.weight");
        head = upload_w(head_tied ? "token_embd.weight" : "output.weight");
        out_norm = upload_f32("output_norm.weight", c.n_embd);
        const strata::TensorInfo* rf = g->find("rope_freqs.weight");
        if (rf) rope_freqs = upload_f32("rope_freqs.weight");

        L.resize(c.n_layers);
        size_t host_bytes = 0;
        // the experts in pinned memory up to a cap, the rest pageable (the CPU lane computes those): under Windows
        // pinned memory comes out of the GPU's shared memory, half the RAM, and past it the driver had no VRAM left -
        // Flint 1.1's 20 GB of experts on the 31 GB laptop ended in a CUDA out of memory at load, while Qwen3-30B's
        // 15.5 GiB all pinned ran. So the cap is half the RAM less 0.5 GiB, and a layer whose pinning takes VRAM away
        // is pinned no more (the rest pageable). Pinned layers pay: on that laptop with none pinned GLM-4.7-Flash's
        // prefill fell 2-3x and its decode 10%, and Qwen3's code decode lost 13% with 12.5 of its 15.5 GiB pinned.
        // MANTISSA_PIN_LIMIT_GB sets the cap (0: none pinned)
        size_t pin_cap = SIZE_MAX, pinned_bytes = 0;
#if defined(_WIN32)
        if (const uint64_t ram = g4cpu::ram_bytes(); ram > (2ull << 30)) pin_cap = (size_t) (ram / 2 - (512ull << 20));
#endif
        if (const char* v = std::getenv("MANTISSA_PIN_LIMIT_GB"); v && *v && std::atof(v) >= 0)
            pin_cap = (size_t) (std::atof(v) * 1073741824.0);
        for (int i = 0; i < c.n_layers; ++i) {
            Layer& l = L[i];
            const std::string p = "blk." + std::to_string(i) + ".";
            l.swa = c.swa[i];
            l.Hk = c.n_head_kv[i];
            l.D = l.swa ? c.head_swa : c.head_full;
            const strata::core::LayerSpec& lsp = spec.layers[(size_t) i];
            l.mla = lsp.attn.kind == strata::core::AttnKind::Mla;
            l.dense = lsp.ffn.kind == strata::core::FfnKind::Dense;
            l.attn_norm = upload_f32(p + "attn_norm.weight", c.n_embd);
            if (l.mla) {   // (the block's weights; its cache: a latent row and a rope key a position, FP16)
                const strata::core::AttnSpec& at = lsp.attn;
                auto lin = [](const DW& w) { return strata::blocks::Linear{w.p, w.type, w.n_in, w.n_out}; };
                if (at.q_lora_rank > 0) {
                    l.mw.q_a = lin(upload_w(p + "attn_q_a.weight"));
                    l.mw.q_b = lin(upload_w(p + "attn_q_b.weight"));
                    l.mw.q_a_norm = upload_f32(p + "attn_q_a_norm.weight", at.q_lora_rank);
                } else {
                    l.mw.q = lin(upload_w(p + "attn_q.weight"));
                }
                l.mw.kv_a = lin(upload_w(p + "attn_kv_a_mqa.weight"));
                l.mw.kv_a_norm = upload_f32(p + "attn_kv_a_norm.weight", at.kv_lora_rank);
                l.mw.o = lin(upload_w(p + "attn_output.weight"));
                l.mw.attn_norm = l.attn_norm;
                // W_kb [n_head][kv_lora_rank][nope] and W_vb [n_head][head_v][kv_lora_rank], as F16 whatever the file has
                auto f16_of = [&](const std::string& name, size_t expect) -> const void* {
                    const strata::TensorInfo* t = T(name);
                    const size_t n = t->elements(), row = t->shape[0], rows = n / row;
                    if (n != expect) die(name + ": " + std::to_string(n) + " values, " + std::to_string(expect) + " expected");
                    const size_t rb = strata::ggml_row_bytes(t->type, row);
                    std::vector<float> f(row);
                    std::vector<__half> hv(n);
                    for (size_t r = 0; r < rows; ++r) {
                        if (!dequant_row((int) t->type, g->tensor_data(*t) + r * rb, (int) row, f.data()))
                            die(name + ": no dequantizer for " + t->type_name());
                        for (size_t j = 0; j < row; ++j) hv[r * row + j] = __float2half(f[j]);
                    }
                    void* d = nullptr;
                    CK(cudaMalloc(&d, n * 2));
                    CK(cudaMemcpy(d, hv.data(), n * 2, cudaMemcpyHostToDevice));
                    vram_weights += n * 2;
                    return d;
                };
                const size_t H = (size_t) at.n_head, R = (size_t) at.kv_lora_rank;
                l.mw.k_b = f16_of(p + "attn_k_b.weight", H * R * (size_t) (at.head_k - at.head_rope));
                l.mw.v_b = f16_of(p + "attn_v_b.weight", H * R * (size_t) at.head_v);
                l.mw.kb_type = l.mw.vb_type = 1;
                l.mc.slots = max_ctx;
                CK(cudaMalloc(&l.mc.latent, (size_t) max_ctx * R * 2));
                CK(cudaMalloc(&l.mc.k_rope, (size_t) max_ctx * at.head_rope * 2));
                vram_weights += (size_t) max_ctx * (R + at.head_rope) * 2;
                l.Hk = 0;   // (no K / V cache of the GQA kind)
            } else {
                l.q = upload_w(p + "attn_q.weight");
                l.k = upload_w(p + "attn_k.weight");
                l.has_v = g->find(p + "attn_v.weight") != nullptr;
                if (l.has_v) l.v = upload_w(p + "attn_v.weight");
                l.o = upload_w(p + "attn_output.weight");
                if (l.q.n_out != c.n_head * l.D || l.k.n_out != l.Hk * l.D) die(p + "attention widths do not match the metadata");
                l.q_norm = upload_f32(p + "attn_q_norm.weight", l.D, c.gemma);
                l.k_norm = upload_f32(p + "attn_k_norm.weight", l.D, c.gemma);
                if (lsp.attn.sinks) l.sinks = upload_f32(p + "attn_sinks.weight", c.n_head);   // (Flint, gpt-oss)
                const strata::core::AttnSpec& at = lsp.attn;
                l.rot = at.rope.n_rot;
                if (!c.gemma) {   // (Gemma 4: all three normed, NEOX, scale 1 - the defaults)
                    l.norms = (l.q_norm ? 1 : 0) | (l.k_norm ? 2 : 0) | (at.v_norm ? 4 : 0);
                    l.neox = at.rope.neox ? 1 : 0;
                    l.qscale = at.scale > 0 ? at.scale : 1.0f / std::sqrt((float) l.D);
                }
            }
            l.ffn_norm = upload_f32(p + "ffn_norm.weight", c.n_embd);
            if (c.gemma) {
                l.post_attn = upload_f32(p + "post_attention_norm.weight", c.n_embd);
                l.post_ffw = upload_f32(p + "post_ffw_norm.weight", c.n_embd);
                l.post_ffw1 = upload_f32(p + "post_ffw_norm_1.weight", c.n_embd);
                l.post_ffw2 = upload_f32(p + "post_ffw_norm_2.weight", c.n_embd);
                l.pre_ffw2 = upload_f32(p + "pre_ffw_norm_2.weight", c.n_embd);
                l.gate = upload_w(p + "ffn_gate.weight");
                l.up = upload_w(p + "ffn_up.weight");
                l.down = upload_w(p + "ffn_down.weight");
                c.n_ff = std::max(c.n_ff, l.gate.n_out);
                l.router_scale = upload_f32(p + "ffn_gate_inp.scale", c.n_embd);
                l.out_scale = upload_f32(p + "layer_output_scale.weight", 1, false);
            }
            if (l.dense) {   // (a dense SwiGLU layer: DeepSeek's first ones)
                l.gate = upload_w(p + "ffn_gate.weight");
                l.up = upload_w(p + "ffn_up.weight");
                l.down = upload_w(p + "ffn_down.weight");
                c.n_ff = std::max(c.n_ff, l.gate.n_out);
            } else {
                l.router = upload_w(p + "ffn_gate_inp.weight");
                if (l.router.n_out != c.n_expert) die(p + "ffn_gate_inp: " + std::to_string(l.router.n_out) + " experts");
                if (g->find(p + "ffn_down_exps.scale")) l.down_scale = host_f32(p + "ffn_down_exps.scale");
                else l.down_scale.assign(c.n_expert, 1.0f);
                // the experts: gate and up in one tensor (Gemma 4's ffn_gate_up_exps) or two (each expert's gate rows then
                // its up rows, laid out here as the one tensor would be: the same kernels then read either)
                const strata::TensorInfo* gu = T(p + "ffn_gate_up_exps.weight", false);
                const strata::TensorInfo* ge = gu ? nullptr : T(p + "ffn_gate_exps.weight");
                const strata::TensorInfo* ue = gu ? nullptr : T(p + "ffn_up_exps.weight");
                const strata::TensorInfo* dn = T(p + "ffn_down_exps.weight");
                const strata::TensorInfo* g0 = gu ? gu : ge;
                if (g0->shape.size() != 3 || dn->shape.size() != 3 || (int) g0->shape[2] != c.n_expert || (int) dn->shape[2] != c.n_expert)
                    die(p + "experts' tensors are not [*, *, n_expert]");
                if (ue && (ue->shape != ge->shape || ue->type != ge->type))
                    die(p + "the experts' gate in " + ge->type_name() + " and up in " + ue->type_name() +
                        ": different types are not in this engine yet");
                const int ffe = gu ? (int) gu->shape[1] / 2 : (int) ge->shape[1];
                if ((int) g0->shape[0] != c.n_embd || (int) dn->shape[0] != ffe || (int) dn->shape[1] != c.n_embd)
                    die(p + "experts' shapes do not match");
                c.n_ff_exp = std::max(c.n_ff_exp, ffe);
                l.gu_type = (int) g0->type;
                l.dn_type = (int) dn->type;
                for (int ty : {l.gu_type, l.dn_type})
                    if (!(ty == 0 || ty == 1 || ty == 30 || k::native_mmvq_supported(ty)))
                        die(p + "experts in " + strata::ggml_type_name(ty) + ": no GPU kernel for it yet");
                const size_t half = gu ? 0 : strata::ggml_row_bytes(ge->type, ge->shape[0]) * ge->shape[1];   // gate or up
                l.gu_bytes = gu ? strata::ggml_row_bytes(gu->type, gu->shape[0]) * gu->shape[1] : 2 * half;
                l.dn_bytes = strata::ggml_row_bytes(dn->type, dn->shape[0]) * dn->shape[1];
                const size_t all = (l.gu_bytes + l.dn_bytes) * c.n_expert;
                auto fill_gu = [&](uint8_t* dst) {
                    if (gu) { std::memcpy(dst, g->tensor_data(*gu), l.gu_bytes * c.n_expert); return; }
                    for (int e = 0; e < c.n_expert; ++e) {
                        std::memcpy(dst + (size_t) e * l.gu_bytes, g->tensor_data(*ge) + (size_t) e * half, half);
                        std::memcpy(dst + (size_t) e * l.gu_bytes + half, g->tensor_data(*ue) + (size_t) e * half, half);
                    }
                };
                void* hp = nullptr;
                size_t vfree0 = 0, vfree1 = 0, vtot = 0;
                if (pinned_bytes + all <= pin_cap) {
                    cudaMemGetInfo(&vfree0, &vtot);
                    if (cudaHostAlloc(&hp, all, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
                        cudaGetLastError();
                        hp = nullptr;
                    } else if (cudaMemGetInfo(&vfree1, &vtot) == cudaSuccess && vfree1 + (256ull << 20) < vfree0) {
                        // (the pin took VRAM: the shared memory is spent - give it back, the rest pageable)
                        std::fprintf(stderr, "gemma4: pinned memory took VRAM at layer %d (%.0f -> %.0f MiB free): "
                                     "the experts from here on are pageable\n", i, vfree0 / 1048576.0, vfree1 / 1048576.0);
                        cudaFreeHost(hp);
                        hp = nullptr;
                        pin_cap = pinned_bytes;
                    }
                }
                if (hp) {
                    pinned_bytes += all;
                    l.pinned = true;
                    l.host_gu = (uint8_t*) hp;
                    l.host_dn = l.host_gu + l.gu_bytes * c.n_expert;
                    fill_gu(l.host_gu);
                    std::memcpy(l.host_dn, g->tensor_data(*dn), l.dn_bytes * c.n_expert);
                    for (const strata::TensorInfo* t : {gu, ge, ue, dn})
                        if (t) g4cpu::drop_mapped(g->tensor_data(*t), strata::ggml_row_bytes(t->type, t->shape[0]) * t->shape[1] * t->shape[2]);
                } else if (gu) {
                    cudaGetLastError();
                    l.host_gu = const_cast<uint8_t*>(g->tensor_data(*gu));   // (the file's mapping: slower copies)
                    l.host_dn = const_cast<uint8_t*>(g->tensor_data(*dn));
                } else {
                    cudaGetLastError();
                    l.host_own.resize(l.gu_bytes * c.n_expert);   // (gate and up side by side: a copy of the file's)
                    fill_gu(l.host_own.data());
                    for (const strata::TensorInfo* t : {ge, ue}) g4cpu::drop_mapped(g->tensor_data(*t), half * c.n_expert);
                    l.host_gu = l.host_own.data();
                    l.host_dn = const_cast<uint8_t*>(g->tensor_data(*dn));
                }
                host_bytes += all;
                // (a slot: gate/up, zeros, down, zeros - MMQ reads a row 256 values at a time, so past a matrix whose
                // rows are not whole 256s: the zeros make that read count nothing, as llama.cpp's padding does)
                l.dn_off = (l.gu_bytes + mm_pad(l.gu_type) + 255) / 256 * 256;
                l.slot_need = (l.dn_off + l.dn_bytes + mm_pad(l.dn_type) + 255) / 256 * 256;
                slot_bytes = std::max(slot_bytes, l.slot_need);
                if (mmq_type(l.gu_type) && mmq_type(l.dn_type)) {
                    const size_t unit = std::lcm(std::lcm((size_t) 16, (size_t) strata::ggml_row_bytes(l.gu_type, 256)),
                                                 (size_t) strata::ggml_row_bytes(l.dn_type, 256));
                    if (unit <= (size_t) 1 << 18) l.grp_stride = (l.slot_need + unit - 1) / unit * unit;
                }
                if (lsp.ffn.n_shared > 0) {   // (the shared experts: one SwiGLU, n_shared x n_ff_shexp wide)
                    l.shg = upload_w(p + "ffn_gate_shexp.weight");
                    l.shu = upload_w(p + "ffn_up_shexp.weight");
                    l.shd = upload_w(p + "ffn_down_shexp.weight");
                    c.n_ff = std::max(c.n_ff, l.shg.n_out);
                }
                if (lsp.ffn.expert_bias) l.exp_bias = host_f32(p + "exp_probs_b.bias");
            }
            // the KV cache
            l.slots = l.swa ? std::min(c.window + chunk, max_ctx) : max_ctx;   // (a pass's tokens beyond the window)
            if (!l.mla) {
                CK(cudaMalloc(&l.Kc, (size_t) l.slots * l.Hk * l.D * 2));
                CK(cudaMalloc(&l.Vc, (size_t) l.slots * l.Hk * l.D * 2));
                vram_weights += (size_t) l.slots * l.Hk * l.D * 4;
            }
        }

        if (nx) load_nextn();
        // activations
        const int qmax = c.n_head * std::max(c.head_full, c.head_swa);
        const int wide = std::max({c.n_embd, qmax, c.n_ff, 2 * c.n_ff_exp, c.n_expert});
        int wide_mla = 0;   // (MLA's products, at most chunk tokens each: mla_prompt)
        for (int li = 0; li < c.n_layers; ++li)
            if (const strata::core::AttnSpec& at = spec.layers[(size_t) li].attn; L[li].mla)
                wide_mla = std::max({wide_mla, at.q_lora_rank, at.n_head * std::max(at.head_k, at.head_v)});
        act_wide_mla = std::max(wide, wide_mla);
        int kvmax = 0;
        for (const Layer& l : L) kvmax = std::max(kvmax, l.Hk * l.D);
        // each as wide as what it holds (a pass of chunk rows): at passes of 256,
        // 64 MB rather than 184 at the widest for all - the rest goes to the expert cache
        act_qmax = qmax;
        act_kvmax = kvmax;
        act_wide = wide;
        size_t act_bytes = 0;
        for (auto& [b, w] : act_bufs()) {
            CK(cudaMalloc(b, (size_t) chunk * w * 4));
            act_bytes += (size_t) chunk * w * 4;
        }
        CK(cudaMalloc(&rl, (size_t) chunk * c.n_expert * 4));
        act_bytes += (size_t) chunk * c.n_expert * 4;
        CK(cudaMalloc(&logits, (size_t) logit_rows * c.n_vocab * 4));
        CK(cudaMalloc(&q8, k::native_q8_1_bytes(((act_wide_mla + 255) / 256) * 256, 8)));
        mm_init(chunk, act_wide_mla);
        if (attn_blocks || std::any_of(L.begin(), L.end(), [](const Layer& l) { return l.mla; })) {   // (MLA: the block's)
            size_t sb = 0;
            for (int li = 0; li < c.n_layers; ++li)
                sb = std::max(sb, L[li].mla ? std::max(strata::blocks::mla_scratch_bytes(spec.layers[li].attn, c.n_embd, chunk),
                                                       mla_rows(spec.layers[li].attn, c.n_embd, chunk, nullptr).bytes)
                                            : strata::blocks::gqa_scratch_bytes(spec.layers[li].attn, c.n_embd, chunk));
            CK(cudaMalloc(&blk_scratch, sb));
            act_bytes += sb;
        }
        CK(cudaMalloc(&d_rows, (size_t) chunk * c.n_used * 4));
        CK(cudaMalloc(&d_wts, (size_t) chunk * c.n_used * 4));
        CK(cudaHostAlloc(&h_logits, (size_t) logit_rows * c.n_vocab * 4, 0));
        CK(cudaMalloc(&d_amax, (size_t) logit_rows * 4));
        CK(cudaHostAlloc(&h_amax, (size_t) logit_rows * 4, 0));
        CK(cudaMalloc(&d_best, (size_t) std::max(1, logit_rows) * kBestParts * sizeof(float4)));
        CK(cudaMalloc(&d_aprob, (size_t) logit_rows * 4));
        CK(cudaHostAlloc(&h_aprob, (size_t) logit_rows * 4, 0));
        CK(cudaMalloc(&d_topv, (size_t) logit_rows * kTopK * 4));
        CK(cudaMalloc(&d_topi, (size_t) logit_rows * kTopK * 4));
        CK(cudaHostAlloc(&h_topv, (size_t) logit_rows * kTopK * 4, 0));
        CK(cudaHostAlloc(&h_topi, (size_t) logit_rows * kTopK * 4, 0));
        if (const char* v = std::getenv("MANTISSA_G4_TOPK_CHECK")) topk_check = std::atoi(v) != 0;
        // (the host's side of a pass: as many rows as the biggest prompt pass may take)
        const int hrows = std::max(chunk, pchunk < 0 ? kBigMax : pchunk);
        CK(cudaHostAlloc(&h_rl, (size_t) hrows * c.n_expert * 4, 0));
        CK(cudaHostAlloc(&h_embd, (size_t) hrows * c.n_embd * 4, cudaHostAllocMapped));
        CK(cudaHostGetDevicePointer((void**) &h_embd_d, h_embd, 0));
        CK(cudaHostAlloc(&h_rows, (size_t) hrows * c.n_used * 4, cudaHostAllocMapped));
        CK(cudaHostAlloc(&h_wts, (size_t) hrows * c.n_used * 4, cudaHostAllocMapped));
        CK(cudaHostGetDevicePointer((void**) &h_rows_d, h_rows, 0));
        CK(cudaHostGetDevicePointer((void**) &h_wts_d, h_wts, 0));
        if (!use_mmq || !mm_experts) group_n = 0;
        if (group_n > 1) {
            for (const Layer& l : L) group_stride = std::max(group_stride, l.grp_stride);
            CK(cudaHostAlloc(&h_grp, group_ints(hrows) * 4, cudaHostAllocMapped));
            CK(cudaHostGetDevicePointer((void**) &h_grp_d, h_grp, 0));
#if defined(G4_MMQ)
            strata::prefill::mmq::set_whole_tiles(true);   // (an expert's bits independent of the launch's others)
#endif
        }
        vram_weights += act_bytes + (size_t) logit_rows * c.n_vocab * 4;

        stage_init();
        // the expert cache: what VRAM is left, less a margin
        size_t free_b = 0, total_b = 0;
        CK(cudaMemGetInfo(&free_b, &total_b));
        size_t margin = (size_t) 450 << 20;   // (MANTISSA_G4_VRAM_MARGIN_MB: what the cache leaves free by default; at 350
        // the RTX 5070 Laptop 8 GB peaked at 7,268 of 8,151 MiB with MTP)
        if (const char* v = std::getenv("MANTISSA_G4_VRAM_MARGIN_MB")) margin = (size_t) std::max(0, std::atoi(v)) << 20;
        size_t want = cache_gb < 0 ? (free_b > margin ? free_b - margin : 0) : (size_t) (cache_gb * (1u << 30));
        want = std::min(want, free_b > ((size_t) 300 << 20) ? free_b - ((size_t) 300 << 20) : 0);
        plan_slots(want);
        bool all_pinned = true;
        for (auto& l : L) all_pinned &= l.dense || l.pinned;   // (a dense layer has no experts to pin)
        if (n_slots == 0 && !all_pinned) die("no room for an expert cache, and the experts are not in pinned memory");
        if (n_slots == 0) mm_experts = false;   // (experts read in place over PCIe: no padding after them for MMQ)
        if (n_slots > 0) {
            CK(cudaMalloc(&cache, cache_bytes));
            slot_key.assign(n_slots, -1);
            for (int sl = n_slots - 1; sl >= 0; --sl) free_slots.push_back(sl);
            slot_ev.resize(n_slots);
            for (auto& ev : slot_ev) CK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
            slot_pending.assign(n_slots, 0);
            // the copy stream (--overlap's copies, the CPU lane's admissions)
            CK(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking));
            CK(cudaEventCreateWithFlags(&ev_now, cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&ev_next, cudaEventDisableTiming));
        }
        // the CPU lane
        if (cpu_threads < 0) cpu_threads = std::max(1, (int) std::thread::hardware_concurrency() / 2);
        // a layer whose experts' types the CPU lane does not compute (MXFP4; any without a kernel): its experts off
        // the card read in place over PCIe by the GPU, the others' on the CPU - before, one such layer turned the
        // lane off for the whole model
        bool cpu_types = false;
        std::string gpu_only;
        for (size_t li = 0; li < L.size(); ++li) {
            Layer& l = L[li];
            if (l.dense) continue;
            l.cpu_ok = lane_types(l);
            cpu_types |= l.cpu_ok;
            if (!l.cpu_ok) gpu_only += (gpu_only.empty() ? "" : ",") + std::to_string(li);
        }
        if (!gpu_only.empty() && cpu_threads > 0)
            std::fprintf(stderr, "gemma4: layers %s: experts of a type the CPU lane does not compute, read over PCIe\n",
                         gpu_only.c_str());
        if (!cpu_types && cpu_threads > 0) std::fprintf(stderr, "gemma4: the CPU lane is off - the experts' types are GPU-only\n");
        // experts in pageable memory (pinned memory refused; the file's mapping): the lane still computes them, the
        // GPU only never reads them in place - a layer of them the lane does not compute keeps it off
        bool lane_reach = true;
        for (const Layer& l : L)
            if (!l.dense && !l.pinned && !l.cpu_ok) lane_reach = false;
        if (cpu_threads > 0 && n_slots > 0 && !all_pinned && cpu_types)
            std::fprintf(stderr, "gemma4: experts in pageable memory: %s\n",
                         lane_reach ? "the CPU lane computes the missing ones, none read over PCIe"
                                    : "the CPU lane is off - a layer of them has a type it does not compute");
        if (cpu_threads > 0 && n_slots > 0 && lane_reach && cpu_types && g4cpu::available()) {
            // (the lane's threads where the OS puts them: tied to the fastest cores, a phase waited for whichever worker
            // a driver or another program had taken the core of)
            pool = std::make_unique<g4cpu::Pool>(cpu_threads);
            pool->set_spin_us(kLaneSpin);
            if (const char* v = std::getenv("MANTISSA_G4_REST")) rest_mode = std::max(0, std::min(std::atoi(v), 2));
            rest_set(rest_mode);
            // (mapped: dev_pass's kernels write the experts' inputs and read the CPU's rows in place)
            if (const char* v = std::getenv("MANTISSA_G4_ADMIT_MAX"); v && std::atoi(v) <= 0) lane_prompt = 0;
            lane_rows = lane_prompt > 0 ? std::max(cpu_max_t, chunk) : cpu_max_t;
            CK(cudaHostAlloc(&h_z, (size_t) lane_rows * c.n_embd * 4, cudaHostAllocMapped));
            CK(cudaHostAlloc(&h_moe, (size_t) lane_rows * c.n_embd * 4, cudaHostAllocMapped));
            CK(cudaMalloc(&d_moe_cpu, (size_t) lane_rows * c.n_embd * 4));
        }
        big_plan(hrows);
        kv_lend_setup();
        dev_init();
        if (!attn_blocks && c.rot_swa / 2 <= 256 && c.rot_full / 2 <= 256)
            CK(cudaMalloc(&rope_tab, (size_t) 2 * cpu_max_t * 256 * sizeof(double2)));
        for (int li = 0; li < n_trunk && !mla_at; ++li)
            if (L[li].mla) mla_at = &spec.layers[li].attn;
        if (mla_at) CK(cudaMalloc(&mla_tab, (size_t) cpu_max_t * std::max(1, mla_at->head_rope / 2) * sizeof(double2)));
        if (const char* v = std::getenv("MANTISSA_G4_LANE_SKIP")) lane_skip = std::atoi(v) != 0;
        int widest = std::max(c.head_full, c.head_swa);
        for (const Layer& l : L) if (l.mla) widest = std::max(widest, 512);   // (its latent rows: mla_split)
        attn_part_cap = (size_t) cpu_max_t * c.n_head * kAttnSplits * (widest + 2);
        CK(cudaMalloc(&attn_part, attn_part_cap * 4));
        std::fprintf(stderr, "gemma4: CPU lane %s\n", pool ? ("on, " + std::to_string(pool->size()) + " threads, passes of up to " +
                                                             std::to_string(cpu_max_t) + " tokens" +
                                                             (lane_prompt > 0 ? ", in a prompt's the experts with up to " +
                                                                                    std::to_string(lane_prompt) + " tokens"
                                                                              : std::string())).c_str()
                                                       : "off");
        // the link's speed, host to device, from pinned memory (what a missed expert costs)
        // (from the first layer whose experts are pinned: with a cap, or the first layers dense, it need not be 0)
        pcie_gbs = 0;
        const Layer* pl = nullptr;
        for (const Layer& l : L)
            if (!l.dense && l.pinned) { pl = &l; break; }
        if (n_slots > 0 && pl) {
            const size_t n = std::min<size_t>(slot_bytes * 16, cache_bytes);
            CK(cudaMemcpyAsync(cache, pl->host_gu, std::min(n, pl->gu_bytes * c.n_expert), cudaMemcpyHostToDevice, s));
            CK(cudaStreamSynchronize(s));
            const double t1 = now_s();
            for (int r = 0; r < 4; ++r)
                CK(cudaMemcpyAsync(cache, pl->host_gu, std::min(n, pl->gu_bytes * c.n_expert), cudaMemcpyHostToDevice, s));
            CK(cudaStreamSynchronize(s));
            pcie_gbs = 4.0 * std::min(n, pl->gu_bytes * c.n_expert) / (now_s() - t1) / 1e9;
        }
        // (zeros: every slot's MMQ padding, the probe's bytes gone)
        if (n_slots > 0) {
            CK(cudaMemsetAsync(cache, 0, cache_bytes, s));
            CK(cudaStreamSynchronize(s));
        }
        if (pl) std::fprintf(stderr, "gemma4: host to GPU %.1f GB/s\n", pcie_gbs);
        else std::fprintf(stderr, "gemma4: host to GPU not measured, no experts in pinned memory\n");
        // the experts the last runs used most, after the zeros: before them (as up to 60f52cee) the cache's map said
        // they were there while their slots held zeros - and the probe's bytes - so a warm start answered wrong
        if (const char* v = std::getenv("MANTISSA_G4_WARM"); v && *v) warm_path = v;
        warm_load();
        if (const char* v = std::getenv("MANTISSA_G4_CACHE_CHECK")) cache_check_on = std::atoi(v) != 0;
        cache_check("after the load");
        if (std::getenv("MANTISSA_G4_VRAM_INFO")) {   // where VRAM goes, and the experts' sizes against a slot's
            size_t kv = 0;
            std::map<std::string, int> kinds;
            for (const Layer& l : L) {
                if (!l.mla) kv += (size_t) l.slots * l.Hk * l.D * 4;
                if (l.dense || l.gu_bytes == 0) continue;
                const std::string k = "gu type " + std::to_string(l.gu_type) + " dn type " + std::to_string(l.dn_type) +
                                      ", " + std::to_string(l.dn_off + l.dn_bytes) + " bytes";
                ++kinds[k];
            }
            size_t fb = 0, tb = 0;
            cudaMemGetInfo(&fb, &tb);
            std::fprintf(stderr, "gemma4 vram: KV %.0f MiB, activations %.0f MiB, a slot %zu bytes, free now %.0f MiB of %.0f\n",
                         kv / 1048576.0, act_bytes / 1048576.0, slot_bytes, fb / 1048576.0, tb / 1048576.0);
            for (size_t k = 0; k < cls_size.size(); ++k)
                std::fprintf(stderr, "gemma4 vram: %d slots of %zu bytes\n", cls_first[k + 1] - cls_first[k], cls_size[k]);
            for (auto& [k, n] : kinds) std::fprintf(stderr, "gemma4 vram: %d layers' experts: %s\n", n, k.c_str());
            for (auto& [k, v] : dense_kinds)
                std::fprintf(stderr, "gemma4 vram: %d weights in %s, %.0f MiB\n", v.first, k.c_str(), v.second / 1048576.0);
        }
        std::fprintf(stderr,
                     "gemma4: %d layers, %d wide, %d experts (%d a token), vocab %d; on the GPU %.2f GiB of weights + KV, "
                     "an expert cache of %d slots (%.2f GiB, %.1f%% of the experts); experts in host memory %.2f GiB (%.2f pinned); "
                     "loaded in %.1f s\n",
                     c.n_layers, c.n_embd, c.n_expert, c.n_used, c.n_vocab, vram_weights / 1073741824.0, n_slots,
                     cache_bytes / 1073741824.0, 100.0 * n_slots / (c.n_layers * c.n_expert),
                     host_bytes / 1073741824.0, pinned_bytes / 1073741824.0, now_s() - t0);
        if (std::getenv("MANTISSA_G4_LANE_BENCH")) lane_bench();
    }

    // The slot to give up is the one whose expert has the least use, counted with a decay (x0.98 a pass: a growing
    // increment, renormalized before it overflows) - tools/gemma4/cache_sim.py's lfu (measured on an RTX 5060 at 6.7
    // GB/s: decode +1.5 to +14% over the least recently used on four kinds of prompt, prefill +21%).  An expert the
    // current layer has touched is never the one (its weights are about to be read).
    static constexpr double lfu_decay = 0.98;
    std::vector<double> score;          // [layer * n_expert + e]
    std::vector<long> touched;          // the layer pass that last touched a key
    double score_inc = 1.0;
    long epoch = 0;
    void count_use(int key) {
        if (score.empty()) { score.assign((size_t) c.n_layers * c.n_expert, 0.0); touched.assign(score.size(), -1); }
        score[key] += score_inc;
    }
    // A prompt's pass counts as its tokens would one at a time: an expert n of its T tokens picked gets n / T a token,
    // the earlier counts fading T times. Counted once a pass, all of a layer's experts came out of a long prompt equal,
    // and the answer began with whatever the last layers had left in the cache. Once the prompt is read the cache takes
    // the experts it used most (settle)
    void count_prompt(int key, int n, int T) {
        if (score.empty()) { score.assign((size_t) c.n_layers * c.n_expert, 0.0); touched.assign(score.size(), -1); }
        const double passes = (1.0 - std::pow(lfu_decay, T)) / (1.0 - lfu_decay);
        score[key] += score_inc * n / T * passes;
    }
    void next_pass(int n = 1) {
        score_inc /= std::pow(lfu_decay, n);
        if (score_inc > 1e200) {
            for (double& v : score) v /= score_inc;
            score_inc = 1.0;
        }
    }

    // ---- prompt passes bigger than `chunk` -----------------------------------------------------------------------
    // A prompt is read in passes of up to pchunk tokens (--prompt-chunk), not `chunk`'s: a pass copies a layer's experts
    // to the GPU once for all its tokens, and one of 256 tokens already uses nearly all of them - so a prompt read 256
    // tokens at a time copied every expert of the model again for every 256 tokens.  The big pass's buffers live in the
    // expert cache's last n_borrow slots, lent for the pass (its copies go through the cache and evict its experts
    // anyway); a sliding layer's attention goes `chunk` tokens at a time (its KV ring holds window + chunk positions);
    // while a layer's experts run, the next layer's are copied.  The engine's own attention only
    // (Gemma 4 and the models whose layers it takes; the shared GQA block and MLA keep passes of `chunk`), not with
    // --dump.
    static constexpr int kBigMax = 4096;
    int pchunk = -1;          // --prompt-chunk: -1 the largest that leaves the cache two layers of experts (at most
                              // kBigMax); 0 off
    int n_borrow = 0;         // the slots a big pass borrows
    bool big = false;         // a big pass is running
    int act_qmax = 0, act_kvmax = 0, act_wide = 0, act_wide_mla = 0;
    std::vector<std::pair<float**, int>> act_bufs() {
        // each as wide as what it holds (a pass of chunk rows): at passes of 256,
        // 64 MB rather than 184 at the widest for all - the rest goes to the expert cache
        return {{&h, c.n_embd}, {&x, c.n_embd}, {&q, act_qmax}, {&kk, act_kvmax}, {&vv, act_kvmax}, {&att, act_qmax},
                {&o, c.n_embd}, {&a, c.n_embd}, {&y, c.n_embd}, {&g1, c.n_ff}, {&u1, c.n_ff}, {&m1, c.n_ff},
                {&mlp, c.n_embd}, {&rt, c.n_embd}, {&z, c.n_embd}, {&gu, 2 * c.n_ff_exp}, {&act, c.n_ff_exp},
                {&eo, c.n_embd}, {&moe, c.n_embd}, {&f, c.n_embd}, {&zg, c.n_embd}};
    }
    // a pass's buffers for R rows carved from base (nullptr: only the bytes counted); -> the bytes
    size_t big_layout(int R, uint8_t* base) {
        size_t off = 0;
        auto take = [&](size_t b) -> void* {
            off = (off + 255) / 256 * 256;
            void* p = base ? base + off : nullptr;
            off += b;
            return p;
        };
        for (auto& [b, w] : act_bufs()) {
            void* p = take((size_t) R * w * 4);
            if (base) *b = (float*) p;
        }
        void* p = take((size_t) R * c.n_expert * 4);
        if (base) rl = (float*) p;
        p = take((size_t) R * c.n_used * 4);
        if (base) d_rows = (int*) p;
        p = take((size_t) R * c.n_used * 4);
        if (base) d_wts = (float*) p;
        const size_t wide_p = (size_t) (act_wide + 511) / 512 * 512, wide_m = (size_t) (act_wide_mla + 511) / 512 * 512;
#if defined(G4_MMQ)
        if (use_mmq) {
            namespace mq = strata::prefill::mmq;
            p = take(std::max(mq::q8_bytes(R, (int64_t) wide_p), mq::q8_bytes(chunk, (int64_t) wide_m)));
            if (base) mq_x = p;
            p = take((size_t) (R + mq::IDS_PAD) * 4);
            if (base) mq_ids = (int32_t*) p;
            p = take((size_t) 2 * (R + 1) * 4);
            if (base) mq_bnd = (int32_t*) p;
        }
#endif
        if (use_blas) {
            p = take(std::max((size_t) R * wide_p, (size_t) chunk * wide_m) * 2);
            if (base) mm_half = p;
        }
        if (group_n > 1 && group_stride > 0) {
            p = take((size_t) group_n * group_stride);
            if (base) g_stage = (uint8_t*) p;
            p = take(group_ints(R) * 4);
            if (base) d_grp = (int*) p;
        }
        return off;
    }
    // The cache's slots in want bytes: as many of each class as each of its layers gets in an equal share, the largest
    // classes at least a layer of experts and 16 more (a prompt pass holds a whole layer's), the smallest the rest.
    // One class, of the largest size, when the classes would not hold more slots.
    void plan_slots(size_t want) {
        const int cap_all = c.n_layers * c.n_expert;
        std::vector<size_t> sizes;
        for (const Layer& l : L)
            if (!l.dense && l.slot_need > 0) sizes.push_back(l.slot_need);
        std::sort(sizes.begin(), sizes.end(), std::greater<size_t>());
        sizes.erase(std::unique(sizes.begin(), sizes.end()), sizes.end());
        auto one_class = [&] {
            cls_size = {slot_bytes};
            const int n = slot_bytes ? (int) std::min<size_t>(want / slot_bytes, cap_all) : 0;
            cls_first = {0, n};
        };
        if (sizes.size() <= 1) {
            one_class();
        } else {
            const int K = (int) sizes.size();
            std::vector<int> nl(K, 0);
            size_t per_set = 0;   // the bytes of one slot for each MoE layer
            for (const Layer& l : L) {
                if (l.dense || l.slot_need == 0) continue;
                const int k = (int) (std::find(sizes.begin(), sizes.end(), l.slot_need) - sizes.begin());
                ++nl[k];
                per_set += l.slot_need;
            }
            const int each = (int) (want / per_set);
            std::vector<int> n(K);
            for (int k = 0; k < K; ++k) n[k] = each * nl[k];
            const int floor_n = c.n_expert + 16;
            int above = 0;   // the slots of the classes before k (all of them hold k's experts too)
            for (int k = 0; k + 1 < K; ++k) {
                n[k] = std::max(n[k], floor_n - above);
                above += n[k];
            }
            size_t used = 0;
            for (int k = 0; k + 1 < K; ++k) used += (size_t) n[k] * sizes[k];
            n[K - 1] = used >= want ? 0 : (int) ((want - used) / sizes[K - 1]);
            int total = 0;
            for (int k = 0; k < K; ++k) total += n[k];
            const int single = (int) std::min<size_t>(want / slot_bytes, cap_all);
            if (n[K - 1] < 2 * c.n_expert + 16 || total <= single) {
                one_class();
            } else {
                if (total > cap_all) n[K - 1] -= total - cap_all;
                cls_size = sizes;
                cls_first.assign(K + 1, 0);
                for (int k = 0; k < K; ++k) cls_first[k + 1] = cls_first[k] + n[k];
            }
        }
        n_slots = n_main = cls_first.back();
        layer_cls.assign(c.n_layers, 0);
        for (int li = 0; li < c.n_layers; ++li) {
            const size_t need = L[li].slot_need;
            int k = 0;   // the smallest class that holds it
            for (int j = 0; j < (int) cls_size.size(); ++j)
                if (cls_size[j] >= need) k = j;
            layer_cls[li] = k;
        }
        slot_off.assign(n_slots, 0);
        slot_cls.assign(n_slots, 0);
        cache_bytes = 0;
        for (int k = 0; k < (int) cls_size.size(); ++k)
            for (int sl = cls_first[k]; sl < cls_first[k + 1]; ++sl) {
                slot_off[sl] = cache_bytes;
                slot_cls[sl] = k;
                cache_bytes += cls_size[k];
            }
    }
    // the largest pass (of kBigMax, 3072, 2048 ... above chunk) whose buffers leave the cache 2 layers of experts and 16
    void big_plan(int hrows) {
        bool can = pchunk != 0 && n_slots > 0 && overlap && !attn_blocks && dump_dir.empty();
        for (int li = 0; li < c.n_layers; ++li) can &= !L[li].mla || mla_prompt_ok(spec.layers[(size_t) li].attn);
        const int want = std::min(hrows, pchunk < 0 ? kBigMax : pchunk);
        pchunk = 0;
        // (lent from the last class's slots, the smallest)
        const size_t last = cls_size.empty() ? 0 : cls_size.back();
        const auto lendable = [&](int nb) {
            // (with classes: while a layer of the last class runs, the next one's copies may spill into the larger
            // slots; the slots above a layer's worth there must hold that spill, or a larger class's layer after it
            // would find its slots taken)
            const int above = cls_first[cls_size.size() - 1], n_last = n_slots - above;
            return cls_size.size() == 1 ? n_slots - nb >= 2 * c.n_expert + 16
                                        : n_last - nb + (above - c.n_expert) >= 2 * c.n_expert + 16;
        };
        if (group_n > 1 && group_stride > 0 && n_slots > 0 && overlap && last > 0) {
            const int nb = (int) ((group_layout(nullptr) + 256 + last - 1) / last);
            if (lendable(nb)) grp_borrow = nb;
        }
        if (can)
            for (int R : {want, 3072, 2048, 1536, 1024, 768, 512}) {
                if (R > want || R <= chunk) continue;
                const int nb = (int) ((big_layout(R, nullptr) + 256 + last - 1) / last);
                if (lendable(nb)) {
                    pchunk = R;
                    n_borrow = nb;
                    break;
                }
            }
        if (pchunk > 0)
            std::fprintf(stderr, "gemma4: prompt passes of up to %d tokens, their buffers in %d of the cache's slots while "
                                 "they run; the next layer's experts copied ahead\n", pchunk, n_borrow);
        else
            std::fprintf(stderr, "gemma4: prompt passes of %d tokens\n", chunk);
    }
    // the passes this engine reads a prompt in: pchunk tokens, or chunk's
    int pass_tokens(bool all_logits) const { return pchunk > 0 && !all_logits && dump_dir.empty() ? pchunk : chunk; }
    std::vector<void*> big_saved;
    float *big_h_small = nullptr, *big_x_small = nullptr;
    std::vector<void**> big_ptrs() {
        std::vector<void**> v;
        for (auto& [b, w] : act_bufs()) v.push_back((void**) b);
        v.push_back((void**) &rl);
        v.push_back((void**) &d_rows);
        v.push_back((void**) &d_wts);
        v.push_back((void**) &g_stage);
        v.push_back((void**) &d_grp);
#if defined(G4_MMQ)
        v.push_back(&mq_x);
        v.push_back((void**) &mq_ids);
        v.push_back((void**) &mq_bnd);
#endif
        v.push_back(&mm_half);
        return v;
    }
    // the cache's slots from first to n_main lent: their experts out of it, any copy into them landed; -> their memory
    uint8_t* lend_slots(int first) {
        CK(cudaStreamSynchronize(cs));
        for (int sl = first; sl < n_main; ++sl) {
            const int key = slot_key[sl];
            if (key >= 0) {
                auto it = where.find(key);
                if (it != where.end() && it->second.first == sl) {
                    lru.erase(it->second.second);
                    where.erase(it);
                }
                slot_key[sl] = -1;
            }
            slot_pending[sl] = 0;
        }
        free_slots.erase(std::remove_if(free_slots.begin(), free_slots.end(), [&](int sl) { return sl >= first && sl < n_main; }),
                         free_slots.end());
        return (uint8_t*) (((uintptr_t) slot_ptr(first) + 255) / 256 * 256);
    }
    // ... and back, empty and zeroed - their MMQ padding: a copy into one waits for this pass's kernels, as any admission
    // does
    void slots_back(int first) {
        CK(cudaMemsetAsync(slot_ptr(first), 0, cache_bytes - slot_off[first], s));
        if ((int) slot_shape.size() < n_slots) slot_shape.resize((size_t) n_slots, kShapeAny);
        std::fill(slot_shape.begin() + first, slot_shape.begin() + n_main, kShapeZeros);
        for (int sl = n_main - 1; sl >= first; --sl) free_slots.push_back(sl);
    }
    // a pass of `chunk` tokens or fewer: its own buffers, but the groups' in lent slots
    size_t group_layout(uint8_t* base) {
        const size_t st = ((size_t) group_n * group_stride + 255) / 256 * 256;
        if (base) {
            g_stage = base;
            d_grp = (int*) (base + st);
        }
        return st + group_ints(chunk) * 4;
    }
    void group_begin() {
        group_layout(lend_slots(n_main - grp_borrow));
        grouping = true;
    }
    void group_end() {
        slots_back(n_main - grp_borrow);
        grouping = false;
    }
    void big_begin(int T) {
        uint8_t* base = lend_slots(n_main - n_borrow);
        big_saved.clear();
        for (void** p : big_ptrs()) big_saved.push_back(*p);
        big_h_small = h;
        big_x_small = x;
        big_layout(pchunk, base);
        grouping = group_n > 1 && group_stride > 0;
#if defined(G4_MMQ)
        if (use_mmq) {
            strata::prefill::mmq::iota(mq_ids, (int64_t) T + strata::prefill::mmq::IDS_PAD, s);
            k_bounds<<<nblk(T + 1), TB, 0, s>>>(mq_bnd, T + 1);
        }
#endif
        big = true;
    }
    // the pass's last row (its hidden state, after the final norm) back where keep_hidden reads it, the buffers back
    void big_end(int T, bool logits_done) {
        if (logits_done) {
            CK(cudaMemcpyAsync(big_x_small, x, (size_t) c.n_embd * 4, cudaMemcpyDeviceToDevice, s));
            CK(cudaMemcpyAsync(big_h_small, h + (size_t) (T - 1) * c.n_embd, (size_t) c.n_embd * 4,
                               cudaMemcpyDeviceToDevice, s));
        }
        const std::vector<void**> ps = big_ptrs();
        for (size_t i = 0; i < ps.size(); ++i) *ps[i] = big_saved[i];
        slots_back(n_main - n_borrow);
        grouping = false;
        big = false;
    }

    // the KV cache's unused positions as slots (n_main on), all lent at first
    void kv_lend_setup() {
        n_main = n_slots;
        if (n_slots == 0 || attn_blocks) return;
        const int kc = (int) cls_size.size() - 1;
        const size_t sz = cls_size[kc];
        const int cap = c.n_layers * c.n_expert - n_main;
        const auto lend = [&](void* buf, size_t row, int rows) {   // (row: a position's bytes)
            if (!buf || rows < max_ctx) return;
            for (size_t off = ((size_t) 2 * kv_head * row + 255) / 256 * 256;
                 off + sz <= (size_t) rows * row && (int) kv_ptr.size() < cap; off = (off + sz + 255) / 256 * 256) {
                kv_ptr.push_back((uint8_t*) buf + off);
                kv_pos.push_back((int) (off / row));
            }
        };
        for (int li = 0; li < (int) L.size(); ++li) {
            const Layer& l = L[li];
            if (l.mla) {   // (its latent rows, and the rope keys the heads share)
                lend(l.mc.latent, (size_t) spec.layers[li].attn.kv_lora_rank * 2, l.mc.slots);
                lend(l.mc.k_rope, (size_t) spec.layers[li].attn.head_rope * 2, l.mc.slots);
                for (int i = mla_kv.empty() ? 0 : mla_kv.back().first + 1; i < (int) kv_ptr.size(); ++i) mla_kv.push_back({i, kv_pos[i]});
            } else if (!l.swa) {
                lend(l.Kc, (size_t) l.Hk * l.D * 2, l.slots);
                lend(l.Vc, (size_t) l.Hk * l.D * 2, l.slots);
            }
        }
        const int n = (int) kv_ptr.size();
        if (n == 0) return;
        n_slots += n;
        slot_key.resize(n_slots, -1);
        slot_cls.resize(n_slots, kc);
        slot_off.resize(n_slots, 0);
        slot_pending.resize(n_slots, 0);
        slot_ev.resize(n_slots);
        for (int sl = n_main; sl < n_slots; ++sl) CK(cudaEventCreateWithFlags(&slot_ev[sl], cudaEventDisableTiming));
        kv_live.assign(n, 1);
        // (taken after the cache's own: free_for takes from the back)
        std::vector<int> fr;
        for (int sl = n_slots - 1; sl >= n_main; --sl) fr.push_back(sl);
        free_slots.insert(free_slots.begin(), fr.begin(), fr.end());
        std::fprintf(stderr, "gemma4: %d more slots in the KV cache's positions past %d, until a conversation reaches them\n",
                     n, *std::min_element(kv_pos.begin(), kv_pos.end()));
    }
    // What the load left free of the VRAM, known only at its end (the cache's margin is taken before the drafter's weights and
    // the decode's buffers), as more slots, beside the KV cache's: an expert in VRAM is one less for the CPU, pass after pass.
    // MANTISSA_G4_VRAM_KEEP_MB: what stays free (none: no such slots)
    int rest_at = 0, rest_n = 0;   // (where they begin in kv_ptr)
    void cache_rest() {
        const char* v = std::getenv("MANTISSA_G4_VRAM_KEEP_MB");
        if (!v || !*v || n_slots == 0 || attn_blocks || cls_size.empty()) return;
        const size_t keep = (size_t) std::max(0, std::atoi(v)) << 20, sz = cls_size.back();
        CK(cudaStreamSynchronize(s));
        size_t free0 = 0, free1 = 0, total = 0;
        CK(cudaMemGetInfo(&free0, &total));
        int n = (int) std::min<size_t>(free0 > keep ? (free0 - keep) / sz : 0, (size_t) std::max(0, c.n_layers * c.n_expert - n_slots));
        uint8_t* p = nullptr;
        while (n > 0 && cudaMalloc(&p, (size_t) n * sz) != cudaSuccess) { cudaGetLastError(); n -= (n + 7) / 8; }
        if (n > 0) {
            CK(cudaMemsetAsync(p, 0, (size_t) n * sz, s));
            CK(cudaStreamSynchronize(s));
            rest_at = (int) kv_ptr.size();
            rest_n = n;
            const int at = n_slots;
            for (int i = 0; i < n; ++i) { kv_ptr.push_back(p + (size_t) i * sz); kv_pos.push_back(INT_MAX / 2); }
            n_slots += n;
            slot_key.resize(n_slots, -1);
            slot_cls.resize(n_slots, (int) cls_size.size() - 1);
            slot_off.resize(n_slots, 0);
            slot_pending.resize(n_slots, 0);
            slot_ev.resize(n_slots);
            for (int sl = at; sl < n_slots; ++sl) CK(cudaEventCreateWithFlags(&slot_ev[sl], cudaEventDisableTiming));
            kv_live.resize(kv_ptr.size(), 1);
            std::vector<int> fr;
            for (int sl = n_slots - 1; sl >= at; --sl) fr.push_back(sl);
            free_slots.insert(free_slots.begin(), fr.begin(), fr.end());
        }
        CK(cudaMemGetInfo(&free1, &total));
        std::fprintf(stderr, "gemma4: %d more slots in the VRAM the load left: %.0f MiB free, now %.0f of %.0f\n", n, free0 / 1048576.0,
                     free1 / 1048576.0, total / 1048576.0);
    }
    std::vector<std::pair<int, int>> mla_kv;   // (the MLA layers' lent slots, and their first positions)
    void lend_use(bool on) {
        for (const auto& [i, pos] : mla_kv) kv_pos[(size_t) i] = on ? pos : 0;
    }
    void rest_use(bool on) {   // (a test's switch: from the next pass on, kv_fit does it)
        for (int i = 0; i < rest_n; ++i) kv_pos[(size_t) (rest_at + i)] = on ? INT_MAX / 2 : 0;
    }
    // before a pass whose last position is end - 1: the lent slots it may reach back to the KV cache, the ones far
    // past it lent again
    void kv_fit(int end) {
        for (int i = 0; i < (int) kv_ptr.size(); ++i) {
            const int sl = n_main + i;
            if (kv_live[i] && kv_pos[i] < end + kv_head) {
                if (slot_pending[sl]) {   // (an admission into it: landed before the pass writes its positions)
                    CK(cudaStreamWaitEvent(s, slot_ev[sl], 0));
                    slot_pending[sl] = 0;
                }
                if (const int key = slot_key[sl]; key >= 0) {
                    auto it = where.find(key);
                    if (it != where.end() && it->second.first == sl) {
                        lru.erase(it->second.second);
                        where.erase(it);
                    }
                    slot_key[sl] = -1;
                }
                free_slots.erase(std::remove(free_slots.begin(), free_slots.end(), sl), free_slots.end());
                CK(cudaMemsetAsync(kv_ptr[i], 0, cls_size[slot_cls[sl]], s));   // (no expert's bytes read as keys)
                kv_live[i] = 0;
                ++kv_back;
            } else if (!kv_live[i] && kv_pos[i] >= end + 2 * kv_head) {
                kv_live[i] = 1;
                free_slots.insert(free_slots.begin(), sl);
                ++kv_again;
            }
        }
    }

    // the cache slot holding expert key, touched as the most recent, or -1
    int lookup(int key) {
        if (!touched.empty()) touched[key] = epoch;
        auto it = where.find(key);
        if (it == where.end()) return -1;
        lru.erase(it->second.second);
        lru.push_front(key);
        it->second.second = lru.begin();
        return it->second.first;
    }
    // a free slot that holds key's expert (its own class's first, then the larger ones), or -1
    int free_for(int key, bool take) {
        const int kc = layer_cls[key / c.n_expert];
        int pick = -1;
        for (int i = (int) free_slots.size() - 1; i >= 0; --i) {
            const int sc = slot_cls[free_slots[i]];
            if (sc > kc) continue;
            if (pick < 0 || sc > slot_cls[free_slots[pick]]) pick = i;
            if (sc == kc) break;
        }
        if (pick < 0) return -1;
        const int sl = free_slots[pick];
        if (take) free_slots.erase(free_slots.begin() + pick);
        return sl;
    }
    // a slot for key: a free one, else the least used one's (nothing counted yet: the least recently used one's) - of key's class if it has
    // one not touched by this layer, else of a larger class
    int take_slot(int key, int force = -1) {
        int slot;
        if (!touched.empty()) touched[key] = epoch;
        const int kc = layer_cls[key / c.n_expert];
        if (force >= 0 && slot_key[force] >= 0) {   // (dev_learn's victim)
            const int old = slot_key[force];
            lru.erase(where[old].second);
            where.erase(old);
            slot = force;
        } else if ((slot = free_for(key, true)) >= 0) {
        } else if (!score.empty()) {
            int own = -1, up = -1;   // the least used of key's class, of the larger ones
            for (int sl = 0; sl < n_slots; ++sl) {
                const int k2 = slot_key[sl];
                if (k2 < 0 || touched[k2] == epoch || slot_cls[sl] > kc) continue;   // (k2 < 0: borrowed by a prompt pass)
                int& b = slot_cls[sl] == kc ? own : up;
                if (b < 0 || score[k2] < score[slot_key[b]]) b = sl;
            }
            int best = own >= 0 ? own : up;
            if (best < 0)   // (every slot that fits this layer's: the oldest of them)
                for (auto it = lru.rbegin(); it != lru.rend() && best < 0; ++it)
                    if (slot_cls[where[*it].first] <= kc) best = where[*it].first;
            if (best < 0) die("the expert cache has no slot for layer " + std::to_string(key / c.n_expert));
            const int old = slot_key[best];
            lru.erase(where[old].second);
            where.erase(old);
            slot = best;
        } else {
            auto it = lru.rbegin();
            while (it != lru.rend() && slot_cls[where[*it].first] > kc) ++it;
            if (it == lru.rend()) die("the expert cache has no slot for layer " + std::to_string(key / c.n_expert));
            const int old = *it;
            lru.erase(std::next(it).base());
            slot = where[old].first;
            where.erase(old);
        }
        lru.push_front(key);
        where[key] = {slot, lru.begin()};
        slot_key[slot] = key;
        return slot;
    }
    // dev_learn's victim for an expert of layer li: the least used slot that holds it (none: -1)
    int lfu_victim(int li) const {
        int best = -1;
        for (int sl = 0; sl < n_slots; ++sl) {
            const int k2 = slot_key[sl];
            if (k2 < 0 || touched[k2] == epoch || slot_cls[sl] > layer_cls[li]) continue;
            if (best < 0 || score[k2] < score[slot_key[best]]) best = sl;
        }
        return best;
    }
    // the compute stream goes on once the slot's admission copy (if one is on its way) has landed
    void slot_ready(int slot) {
        if (slot_pending[slot]) {
            CK(cudaStreamWaitEvent(s, slot_ev[slot], 0));
            slot_pending[slot] = 0;
        }
    }
    bool cached(int li, int e) const { return n_slots > 0 && where.count(li * c.n_expert + e); }

    // what a slot's bytes last took: an expert's sizes (gate/up, down's offset, down, its padding), all zeros, anything
    // (a KV cache's lent positions always)
    static constexpr std::array<size_t, 4> kShapeAny{~(size_t) 0, 0, 0, 0}, kShapeZeros{0, 0, 0, 0};
    std::vector<std::array<size_t, 4>> slot_shape;
    // the zeros after a slot's gate/up and down that MMQ reads (the slot may have held a bigger expert of another
    // layer: its bytes would be read as this one's)
    // Not again for a slot that held an expert of the same sizes, or nothing since it was all zeroed: a memset is the
    // compute engine's, and between two copies it made the copy stream wait for the kernels running
    void slot_pads(int slot, const Layer& l, cudaStream_t st) {
        if (!use_mmq || !mm_experts) return;
        if ((int) slot_shape.size() < n_slots) slot_shape.resize((size_t) n_slots, kShapeAny);
        const std::array<size_t, 4> shape{l.gu_bytes, l.dn_off, l.dn_bytes, mm_pad(l.dn_type)};
        const bool zeros = slot < n_main && (slot_shape[slot] == shape || slot_shape[slot] == kShapeZeros);
        slot_shape[slot] = shape;
        if (zeros) return;
        uint8_t* dst = slot_ptr(slot);
        CK(cudaMemsetAsync(dst + l.gu_bytes, 0, l.dn_off - l.gu_bytes, st));
        CK(cudaMemsetAsync(dst + l.dn_off + l.dn_bytes, 0, mm_pad(l.dn_type), st));
    }

    // the device pointer of expert e of layer li's weights, copied into the cache if it is not there
    void expert_ptrs(int li, int e, const uint8_t*& gu_p, const uint8_t*& dn_p) {
        Layer& l = L[li];
        if (n_slots == 0) {   // read in place over PCIe (mapped pinned memory: the same address on the device)
            gu_p = l.host_gu + (size_t) e * l.gu_bytes;
            dn_p = l.host_dn + (size_t) e * l.dn_bytes;
            return;
        }
        const int key = li * c.n_expert + e;
        int slot = lookup(key);
        if (slot >= 0) {
            ++hits;
            slot_ready(slot);
        } else {
            ++misses;
            slot = take_slot(key);
            slot_ready(slot);
            uint8_t* dst = slot_ptr(slot);
            // the same stream as the kernels: the slot's last reader has run before the copy lands
            CK(cudaMemcpyAsync(dst, l.host_gu + (size_t) e * l.gu_bytes, l.gu_bytes, cudaMemcpyHostToDevice, s));
            CK(cudaMemcpyAsync(dst + l.dn_off, l.host_dn + (size_t) e * l.dn_bytes, l.dn_bytes, cudaMemcpyHostToDevice, s));
            slot_pads(slot, l, s);
            copy_bytes += (double) (l.gu_bytes + l.dn_bytes);
        }
        gu_p = slot_ptr(slot);
        dn_p = gu_p + l.dn_off;
    }

    // expert e of layer li into the cache on the admission stream, after everything the compute stream has been given
    void admit(int li, int e, cudaEvent_t after, int force = -1) {
        Layer& l = L[li];
        const int slot = take_slot(li * c.n_expert + e, force);
        slot_pending[slot] = 1;
        if (slot_nth.size() < slot_pending.size()) slot_nth.resize(slot_pending.size(), 0);
        slot_nth[slot] = ++admits;
        copy_bytes += (double) (l.gu_bytes + l.dn_bytes);
        ++admitted;
        if (admit_later) admit_todo.push_back({li, e, slot});
        else admit_copy(li, e, slot, after);
    }
    // a decode pass's admissions: their slots are taken before it is launched, their copies queued right after (some five
    // calls each, 16 a pass: the GPU waited for them)
    bool admit_later = false;
    struct Admission { int li, e, slot; };
    std::vector<Admission> admit_todo;
    void admit_queue() {
        for (const Admission& a : admit_todo) admit_copy(a.li, a.e, a.slot, ev_now);
        if (!admit_todo.empty()) cudaStreamQuery(cs);   // (Windows: off to the GPU now)
        admit_todo.clear();
    }
    void admit_copy(int li, int e, int slot, cudaEvent_t after) {
        Layer& l = L[li];
        CK(cudaStreamWaitEvent(cs, after, 0));
        uint8_t* dst = slot_ptr(slot);
        CK(cudaMemcpyAsync(dst, l.host_gu + (size_t) e * l.gu_bytes, l.gu_bytes, cudaMemcpyHostToDevice, cs));
        CK(cudaMemcpyAsync(dst + l.dn_off, l.host_dn + (size_t) e * l.dn_bytes, l.dn_bytes, cudaMemcpyHostToDevice, cs));
        slot_pads(slot, l, cs);
        CK(cudaEventRecord(slot_ev[slot], cs));
    }
    std::vector<long long> slot_nth;   // the admission a slot's bytes came with: the copies land in this order
    long long admits = 0;
    // the copies queued so far off to the GPU now, with what they wait for on the compute stream (Windows' driver
    // otherwise keeps them for a later batch, and the layer that needs them finds them not even started)
    void copies_go() {
        cudaStreamQuery(s);
        cudaStreamQuery(cs);
    }

    // MANTISSA_G4_WARM=FILE (the server sets it beside the run's config): how much each expert has been used, written
    // after requests (at most every 30 s) and at the end, read at the next start - the cache then starts with the
    // experts this PC's conversations use most, in the counts' order, instead of empty, and the LFU's counts go on
    // from there.  As the Qwen4 engine's learned profile and the Inkling engine's IK2_WARM.  A file for another model
    // (its layers or experts) is left alone and written over at the next save.
    std::string warm_path;
    double warm_saved = 0;
    void warm_load() {
        if (warm_path.empty() || n_slots == 0) return;
        FILE* f = std::fopen(warm_path.c_str(), "rb");
        if (!f) return;
        char magic[4] = {};
        int32_t nl = 0, ne = 0;
        std::vector<float> v;
        bool ok = std::fread(magic, 1, 4, f) == 4 && std::memcmp(magic, "G4W1", 4) == 0 && std::fread(&nl, 4, 1, f) == 1 &&
                  std::fread(&ne, 4, 1, f) == 1 && nl == c.n_layers && ne == c.n_expert;
        if (ok) {
            v.resize((size_t) nl * ne);
            ok = std::fread(v.data(), 4, v.size(), f) == v.size();
        }
        std::fclose(f);
        if (!ok) {
            std::fprintf(stderr, "gemma4: %s is not this model's expert counts: the cache starts empty\n", warm_path.c_str());
            return;
        }
        if (score.empty()) { score.assign(v.size(), 0.0); touched.assign(v.size(), -1); }
        std::vector<int> keys;
        for (size_t k = 0; k < v.size(); ++k) {
            if (!(v[k] > 0.0f) || !std::isfinite(v[k])) continue;
            score[k] = v[k];
            keys.push_back((int) k);
        }
        std::stable_sort(keys.begin(), keys.end(), [&](int a, int b) { return v[a] > v[b]; });
        int put = 0;
        double bytes = 0;
        for (const int key : keys) {
            if (free_slots.empty()) break;
            const int sl = free_for(key, true);
            if (sl < 0) continue;
            const Layer& l = L[key / c.n_expert];
            const int e = key % c.n_expert;
            uint8_t* dst = slot_ptr(sl);
            CK(cudaMemcpyAsync(dst, l.host_gu + (size_t) e * l.gu_bytes, l.gu_bytes, cudaMemcpyHostToDevice, cs));
            CK(cudaMemcpyAsync(dst + l.dn_off, l.host_dn + (size_t) e * l.dn_bytes, l.dn_bytes, cudaMemcpyHostToDevice, cs));
            slot_pads(sl, l, cs);
            lru.push_back(key);   // (the least counted the first to go)
            where[key] = {sl, std::prev(lru.end())};
            slot_key[sl] = key;
            ++put;
            bytes += (double) (l.gu_bytes + l.dn_bytes);
        }
        CK(cudaStreamSynchronize(cs));
        std::fprintf(stderr, "gemma4: the expert cache starts with the %d experts the last runs used most (%.2f GiB, %s)\n",
                     put, bytes / (1u << 30), warm_path.c_str());
    }
    void warm_save(bool now) {
        if (warm_path.empty() || score.empty()) return;
        const double t = now_s();
        if (!now && t - warm_saved < 30.0) return;
        warm_saved = t;
        const std::string tmp = warm_path + ".tmp";
        FILE* f = std::fopen(tmp.c_str(), "wb");
        if (!f) return;
        const int32_t nl = c.n_layers, ne = c.n_expert;
        std::vector<float> v(score.size());
        for (size_t k = 0; k < v.size(); ++k) v[k] = (float) (score[k] / score_inc);
        bool ok = std::fwrite("G4W1", 1, 4, f) == 4 && std::fwrite(&nl, 4, 1, f) == 1 && std::fwrite(&ne, 4, 1, f) == 1 &&
                  std::fwrite(v.data(), 4, v.size(), f) == v.size();
        ok = std::fclose(f) == 0 && ok;
        if (!ok) { std::remove(tmp.c_str()); return; }
        std::remove(warm_path.c_str());   // (Windows' rename does not replace)
        std::rename(tmp.c_str(), warm_path.c_str());
    }

    // MANTISSA_G4_CACHE_CHECK=1 (a debugging aid): every expert the cache holds compared byte for byte with its copy
    // in host memory, and its slot's MMQ padding with zeros - after the warm start's experts are in, after each
    // answer and at the end; the count of the ones that differ on stderr
    bool cache_check_on = false;
    void cache_check(const char* when) {
        if (!cache_check_on || n_slots == 0 || cache_lent) return;
        CK(cudaStreamSynchronize(s));
        if (cs) CK(cudaStreamSynchronize(cs));
        std::vector<uint8_t> buf;
        int n = 0, bad = 0, bad_pad = 0;
        for (int sl = 0; sl < n_slots; ++sl) {
            const int key = slot_key[sl];
            if (key < 0) continue;
            const auto it = where.find(key);
            if (it == where.end() || it->second.first != sl) continue;
            const Layer& l = L[key / c.n_expert];
            const int e = key % c.n_expert;
            const bool pads = use_mmq && mm_experts;
            const size_t len = pads ? l.dn_off + l.dn_bytes + mm_pad(l.dn_type) : l.dn_off + l.dn_bytes;
            buf.resize(len);
            CK(cudaMemcpy(buf.data(), slot_ptr(sl), len, cudaMemcpyDeviceToHost));
            ++n;
            if (std::memcmp(buf.data(), l.host_gu + (size_t) e * l.gu_bytes, l.gu_bytes) != 0 ||
                std::memcmp(buf.data() + l.dn_off, l.host_dn + (size_t) e * l.dn_bytes, l.dn_bytes) != 0) {
                if (bad < 4) std::fprintf(stderr, "gemma4: cache check: slot %d, layer %d expert %d differs from host\n", sl,
                                          key / c.n_expert, e);
                ++bad;
            } else if (pads && (std::any_of(buf.begin() + l.gu_bytes, buf.begin() + l.dn_off, [](uint8_t b) { return b; }) ||
                                std::any_of(buf.begin() + l.dn_off + l.dn_bytes, buf.end(), [](uint8_t b) { return b; }))) {
                ++bad_pad;
            }
        }
        std::fprintf(stderr, "gemma4: cache check %s: %d experts, %d differ from host, %d with padding not zero\n", when, n,
                     bad, bad_pad);
    }

    // The on-demand vision encoder (--serve --vision; the server's VLEND / VRECLAIM between requests) runs on this GPU
    // in the VRAM that is free, plus - when that is short - the expert cache's, given back to the driver while the
    // picture is read and allocated again after, every expert copied back into the slot it had (the next request
    // finds the same experts in the same places).  Nothing runs on the GPU meanwhile.
    bool cache_lent = false;
    uint64_t vision_lend_bytes(uint64_t need) const {   // what the INFO line offers: need, when it can be found
        if (need == 0) return 0;
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        const uint64_t margin = (uint64_t) 128 << 20, have = free_b > margin ? free_b - margin : 0;
        const uint64_t tail = n_slots > 0 ? (uint64_t) cache_bytes : 0;
        return have + tail >= need ? need : 0;
    }
    uint64_t lend_cache(uint64_t need) {   // -> bytes given (0: the free VRAM holds the encoder)
        if (cache_lent || n_slots == 0) return 0;
        size_t free_b = 0, total_b = 0;
        CK(cudaMemGetInfo(&free_b, &total_b));
        if ((uint64_t) free_b >= need + ((uint64_t) 128 << 20)) return 0;
        CK(cudaStreamSynchronize(s));
        if (cs) CK(cudaStreamSynchronize(cs));
        CK(cudaFree(cache));
        cache = nullptr;
        cache_lent = true;
        std::fill(slot_pending.begin(), slot_pending.end(), 0);
        return (uint64_t) cache_bytes;
    }
    bool reclaim_cache(std::string& err) {
        if (!cache_lent) return true;
        cudaError_t e = cudaErrorMemoryAllocation;
        for (int tries = 0; tries < 50 && e != cudaSuccess; ++tries) {   // (the encoder's process may still be ending)
            e = cudaMalloc(&cache, cache_bytes);
            if (e != cudaSuccess) {
                cudaGetLastError();
                std::this_thread::sleep_for(std::chrono::milliseconds(200));
            }
        }
        if (e != cudaSuccess) { err = "the expert cache's memory is not back"; return false; }
        cache_lent = false;
        CK(cudaMemsetAsync(cache, 0, cache_bytes, s));   // (the slots' MMQ padding)
        slot_shape.assign((size_t) n_slots, kShapeAny);  // (the experts back below: the next in each zeroes its own)
        for (int sl = 0; sl < n_slots; ++sl) {
            const int key = slot_key[sl];
            if (key < 0 || !where.count(key) || where[key].first != sl) continue;
            const Layer& l = L[key / c.n_expert];
            const int ex = key % c.n_expert;
            uint8_t* dst = slot_ptr(sl);
            CK(cudaMemcpyAsync(dst, l.host_gu + (size_t) ex * l.gu_bytes, l.gu_bytes, cudaMemcpyHostToDevice, s));
            CK(cudaMemcpyAsync(dst + l.dn_off, l.host_dn + (size_t) ex * l.dn_bytes, l.dn_bytes, cudaMemcpyHostToDevice, s));
        }
        CK(cudaStreamSynchronize(s));
        return true;
    }

    // Experts es of layer li, off[e] .. off[e + 1] - 1 of h_rows / h_wts their tokens and weights, for the T tokens of a
    // prompt pass: their weighted outputs into moe, up to group_n of them a launch (at most T rows: what the buffers
    // hold).  The first n_here are in the cache, the others on their way in this order: the first ones, then each
    // group_n of the others, sorted by their tokens and cut into launches of experts alike (tile_groups.hpp).
    void group_experts(int li, std::vector<int> es, int n_here, const std::vector<int>& off, int T) {
#if defined(G4_MMQ)
        const Layer& l = L[li];
        const int E = c.n_embd, ffe = (int) (l.gu_bytes / strata::ggml_row_bytes(l.gu_type, E) / 2), n_es = (int) es.size();
        const auto part_end = [&](int i0) { return i0 < n_here ? n_here : std::min(n_es, i0 + group_n); };
        for (int i0 = 0; i0 < n_es; i0 = part_end(i0))
            std::stable_sort(es.begin() + i0, es.begin() + part_end(i0),
                             [&](int a2, int b2) { return off[a2 + 1] - off[a2] > off[b2 + 1] - off[b2]; });
        std::vector<int> rows;
        int np = 0;
        for (int e : es) { rows.push_back(off[e + 1] - off[e]); np += rows.back(); }
        std::vector<strata::moe::Group> groups;
        for (int i0 = 0; i0 < n_es; i0 = part_end(i0)) strata::moe::add_groups(groups, rows, i0, part_end(i0), group_n, T);
        // h_grp: np tokens in the groups' order, np rows and np weights by token, then group_tables' ints
        int *tk = h_grp, *row = h_grp + np, *ints = h_grp + 3 * (size_t) np;
        std::vector<float> w;
        w.reserve((size_t) np);
        for (int e : es)
            for (int k = off[e]; k < off[e + 1]; ++k) {
                tk[w.size()] = h_rows[k];
                w.push_back(h_wts[k]);
            }
        const int ni = strata::moe::group_tables(groups, rows, T, tk, w.data(), row, (float*) (h_grp + 2 * (size_t) np), ints);
        h2d_kernel(d_grp, h_grp_d, (3 * (size_t) np + ni) * 4);
        strata::moe::GroupLayer gl;
        gl.up_type = l.gu_type; gl.down_type = l.dn_type; gl.n_embd = E; gl.n_up = 2 * ffe; gl.n_ff = ffe;
        gl.stride = l.grp_stride; gl.down_at = l.dn_off;
        gl.x = z; gl.tok = d_grp; gl.row = d_grp + np; gl.wt = (const float*) (d_grp + 2 * (size_t) np);
        gl.ints = d_grp + 3 * (size_t) np; gl.ids = mq_ids; gl.xq = gl.hq = mq_x;
        gl.up = gu; gl.hidden = act; gl.down = eo; gl.sum = moe;
        for (const strata::moe::Group& g : groups) {
            strata::moe::GroupSlots from{};
            for (int k = 0; k < g.n; ++k) {
                const uint8_t *gp, *dp;
                expert_ptrs(li, es[g.i0 + k], gp, dp);
                from.p[k] = (const uint4*) gp;
            }
            const size_t used16 = l.slot_need / 16;
            strata::moe::k_group_weights<<<dim3((unsigned) std::min<size_t>(64, (used16 + TB - 1) / TB), g.n), TB, 0, s>>>(
                from, (uint4*) g_stage, l.grp_stride / 16, used16);
            strata::moe::run_group(*mmq_ctx, gl, g, g_stage, [&](int n) {
                k_gelu_mul_fused<<<dim3(nblk(ffe), n), TB, 0, s>>>(gu, act, ffe, c.silu ? 1 : 0);
            }, s);
            cudaStreamQuery(s);   // (Windows: off to the GPU now, not with the driver's next batch)
            grouped_experts += g.n;
        }
#else
        (void) li; (void) es; (void) off; (void) T;
#endif
    }

    // the CPU lane's part of a layer: jobs (expert, token, weight) from host memory; h_moe [T][E] gets their sum
    using CpuJob = g4cpu::ExpertLane::Job;
    std::vector<g4cpu::Q8> ln_zq, ln_aq;
    std::vector<char> ln_need;
    std::vector<float> ln_gu, ln_act, ln_y;
    std::vector<int> ln_grp_of, ln_grp_start, ln_ord;
    static constexpr int kLaneGroups = 512;   // (a layer's distinct CPU experts in one pass: at most cpu_max_t K)
    std::unique_ptr<std::atomic<int>[]> ln_left{new std::atomic<int>[kLaneGroups]};
    std::atomic<uint64_t> ln_sink{0};
    // (a trial, to come out: the lane's rows and activation as they were)
    bool old_rows = false;
    void lane_rows_of(int type, const uint8_t* W, size_t rb, int r0, int r1, const g4cpu::Q8* const* xs, int nx, float* const* os) {
        if (old_rows) strata::moe_old::cpu::rows_multi(type, W, rb, r0, r1, (const strata::moe_old::cpu::Q8* const*) xs, nx, os);
        else g4cpu::rows_multi(type, W, rb, r0, r1, xs, nx, os);
    }
    void lane_act(const float* g, const float* u, float* out, int n) {
        if (!old_rows) { g4cpu::gate_up(g, u, out, n, c.silu); return; }
        for (int i = 0; i < n; ++i) {
            const float x = g[i];
            out[i] = (c.silu ? x / (1.0f + std::exp(-x)) : 0.5f * x * (1.0f + std::tanh(0.7978845608028654f * (x + 0.044715f * x * x * x)))) * u[i];
        }
    }
    g4cpu::ExpertLane lane;
    bool lane_one = true;   // (a trial's switch: the layer in one batch of long items, or as below)
    void cpu_experts_run(int li, const std::vector<CpuJob>& jobs, int T) {
        Layer& l = L[li];
        if (lane_one && !old_rows) {
            const size_t gr = strata::ggml_row_bytes(l.gu_type, c.n_embd);
            const int F = (int) (l.gu_bytes / gr / 2);
            lane.run(*pool, {l.host_gu, l.host_dn, l.gu_bytes, l.dn_bytes, gr, strata::ggml_row_bytes(l.dn_type, F), l.gu_type, l.dn_type, c.n_embd, F, c.silu},
                     jobs, T, h_z, h_moe);
            cpu_experts += (long) jobs.size();
            return;
        }
        const int E = c.n_embd;
        const int ffe = (int) (l.gu_bytes / strata::ggml_row_bytes(l.gu_type, E) / 2);
        const size_t gu_rb = strata::ggml_row_bytes(l.gu_type, E), dn_rb = strata::ggml_row_bytes(l.dn_type, ffe);
        double tp = lane_prof ? now_s() : 0;
        auto ph = [&](int k) { if (lane_prof) { const double t = now_s(); lane_ph[k] += t - tp; tp = t; } };
        // (the buffers kept from layer to layer: a layer's allocations cost the lane as much as a small expert)
        if ((int) ln_zq.size() < T) ln_zq.resize(T);
        std::vector<g4cpu::Q8>& zq = ln_zq;
        std::vector<char>& need = ln_need;
        need.assign(T, 0);
        for (auto& j : jobs) need[j.t] = 1;
        for (int t = 0; t < T; ++t)
            if (need[t]) {
                zq[t].blocks = old_rows || g4cpu::reads_blocks(l.gu_type);
                g4cpu::quantize(h_z + (size_t) t * E, E, zq[t]);
            }
        ph(0);
        const int nj = (int) jobs.size();
        std::vector<float>&gu = ln_gu, &act = ln_act, &y = ln_y;
        gu.resize((size_t) nj * 2 * ffe);
        act.resize((size_t) nj * ffe);
        y.resize((size_t) nj * E);
        constexpr int RC = 64;   // rows a work item
        const int c1 = (2 * ffe + RC - 1) / RC, c2 = (E + RC - 1) / RC;
        // the jobs of one expert in one work item, one after another over the same rows: an expert two tokens of a
        // pass picked (a verify pass of the MTP drafter's guesses) is read from host memory once, its rows still in
        // the core's cache for the second (each job's own sums as before: the same numbers)
        std::vector<int>&grp_of = ln_grp_of, &grp_start = ln_grp_start;
        grp_start.clear();
        {
            std::vector<int>& ord = ln_ord;
            ord.resize(nj);
            for (int j = 0; j < nj; ++j) ord[j] = j;
            std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return jobs[a].e < jobs[b].e; });
            grp_of = ord;
            for (int i = 0; i < nj; ++i)
                if (i == 0 || jobs[ord[i]].e != jobs[ord[i - 1]].e) grp_start.push_back(i);
            grp_start.push_back(nj);
        }
        const int ng = (int) grp_start.size() - 1;
        if ((int) ln_aq.size() < nj) ln_aq.resize(nj);
        std::vector<g4cpu::Q8>& aq = ln_aq;
        auto down_item = [&](int it) {
            const int gi = it / c2, r0 = (it % c2) * RC, r1 = std::min(E, r0 + RC);
            const int q0 = grp_start[gi], nq = grp_start[gi + 1] - q0;
            const g4cpu::Q8* xs[16];
            float* os[16];
            for (int k0 = 0; k0 < nq; k0 += 16) {
                const int nk = std::min(16, nq - k0);
                for (int k = 0; k < nk; ++k) {
                    const int j = grp_of[q0 + k0 + k];
                    xs[k] = &aq[j];
                    os[k] = y.data() + (size_t) j * E + r0;
                }
                const uint8_t* W = l.host_dn + (size_t) jobs[grp_of[q0]].e * l.dn_bytes;
                lane_rows_of(l.dn_type, W, dn_rb, r0, r1, xs, nk, os);
            }
        };
        bool one = false;   // (the down rows in the same batch as the gate / up rows)
        if (ffe % 256 != 0 && ffe % RC == 0) {
            // one phase for gate, up, GELU and the quantizing: an item takes RC rows of the gate and the same of the
            // up, so their activations and those 32-blocks' int8 are its own (the down's input has no 256-blocks to
            // wait for: ffe is not a multiple of 256) - a wait of the pool less a layer, the same numbers
            for (int j = 0; j < nj; ++j) {
                g4cpu::Q8& q = aq[j];
                q.n = ffe;
                q.x = act.data() + (size_t) j * ffe;
                q.q.resize((size_t) ffe);
                q.d.resize(ffe / 32);
                q.sum.resize(ffe / 32);
                q.qsum.resize(ffe / 32);
            }
            const int ch = ffe / RC;
            auto gu_item = [&](int it) {
                const int gi = it / ch, r0 = (it % ch) * RC;
                const int q0 = grp_start[gi], nq = grp_start[gi + 1] - q0;
                const g4cpu::Q8* xs[16];
                float* og[16];
                float* ou[16];
                for (int k0 = 0; k0 < nq; k0 += 16) {
                    const int nk = std::min(16, nq - k0);
                    for (int k = 0; k < nk; ++k) {
                        const int j = grp_of[q0 + k0 + k];
                        xs[k] = &zq[jobs[j].t];
                        og[k] = gu.data() + (size_t) j * 2 * ffe + r0;
                        ou[k] = gu.data() + (size_t) j * 2 * ffe + ffe + r0;
                    }
                    const uint8_t* W = l.host_gu + (size_t) jobs[grp_of[q0]].e * l.gu_bytes;
                    lane_rows_of(l.gu_type, W, gu_rb, r0, r0 + RC, xs, nk, og);
                    lane_rows_of(l.gu_type, W, gu_rb, ffe + r0, ffe + r0 + RC, xs, nk, ou);
                }
                for (int k = 0; k < nq; ++k) {
                    const int j = grp_of[q0 + k];
                    const float* g = gu.data() + (size_t) j * 2 * ffe;
                    float* a = act.data() + (size_t) j * ffe;
                    lane_act(g + r0, g + ffe + r0, a + r0, RC);
                    g4cpu::quantize_blocks(a, r0 / 32, (r0 + RC) / 32, aq[j]);
                }
            };
            if (ng <= kLaneGroups) {
                // one batch for the layer (Basalt's, as the Qwen4 engine's pool): every gate / up item is taken
                // before any down item, and a down item whose expert's activations are not all in yet reads its own
                // rows into the cache while it waits - no wait for the slowest gate / up item with the bus idle, and
                // no second wake of the workers
                one = true;
                for (int gi = 0; gi < ng; ++gi) ln_left[gi].store(ch, std::memory_order_relaxed);
                const int ngu = ng * ch;
                pool->run(ngu + ng * c2, [&](int it) {
                    if (it < ngu) {
                        gu_item(it);
                        ln_left[it / ch].fetch_sub(1, std::memory_order_acq_rel);
                        return;
                    }
                    const int k = it - ngu, gi = k / c2;
                    if (ln_left[gi].load(std::memory_order_acquire) != 0) {
                        const int r0 = (k % c2) * RC, r1 = std::min(E, r0 + RC);
                        const uint8_t* W = l.host_dn + (size_t) jobs[grp_of[grp_start[gi]]].e * l.dn_bytes;
                        uint64_t acc = 0;
                        for (size_t o = (size_t) r0 * dn_rb; o < (size_t) r1 * dn_rb; o += 64) {
                            acc += *(const volatile uint64_t*) (W + o);
                            if ((o & 4095) == 4032 && ln_left[gi].load(std::memory_order_relaxed) == 0) break;
                        }
                        ln_sink.fetch_add(acc, std::memory_order_relaxed);
                        while (ln_left[gi].load(std::memory_order_acquire) != 0) G4_PAUSE();
                    }
                    down_item(k);
                });
            } else {
                pool->run(ng * ch, gu_item);
            }
            ph(1);
        } else {
            // (a group's jobs through rows_multi: the expert's rows unpacked once for all its tokens, the same sums)
            pool->run(ng * c1, [&](int it) {
                const int gi = it / c1, r0 = (it % c1) * RC, r1 = std::min(2 * ffe, r0 + RC);
                const int q0 = grp_start[gi], nq = grp_start[gi + 1] - q0;
                const g4cpu::Q8* xs[16];
                float* os[16];
                for (int k0 = 0; k0 < nq; k0 += 16) {
                    const int nk = std::min(16, nq - k0);
                    for (int k = 0; k < nk; ++k) {
                        const int j = grp_of[q0 + k0 + k];
                        xs[k] = &zq[jobs[j].t];
                        os[k] = gu.data() + (size_t) j * 2 * ffe + r0;
                    }
                    const uint8_t* W = l.host_gu + (size_t) jobs[grp_of[q0]].e * l.gu_bytes;
                    lane_rows_of(l.gu_type, W, gu_rb, r0, r1, xs, nk, os);
                }
            });
            ph(1);
            pool->run(nj, [&](int j) {   // (each job's GELU and quantizing, in parallel)
                const float* g = gu.data() + (size_t) j * 2 * ffe;
                float* a = act.data() + (size_t) j * ffe;
                lane_act(g, g + ffe, a, ffe);
                aq[j].blocks = old_rows || g4cpu::reads_blocks(l.dn_type);
                g4cpu::quantize(a, ffe, aq[j]);
            });
        }
        ph(2);
        if (!one) pool->run(ng * c2, down_item);
        ph(3);
        std::memset(h_moe, 0, (size_t) T * E * 4);
        for (int j = 0; j < nj; ++j) {
            float* m = h_moe + (size_t) jobs[j].t * E;
            g4cpu::add_scaled(m, y.data() + (size_t) j * E, jobs[j].w, E);
        }
        ph(4);
        cpu_experts += nj;
    }
    bool lane_prof = false;
    double lane_ph[5] = {};
    // MANTISSA_G4_LANE_BENCH=1: the CPU lane alone, at load - a layer's n random experts for one token, called back to
    // back and a GPU layer's ~0.5 ms apart, with the workers' spin before they sleep at 0 and its default; and host
    // memory's read speed with the lane's threads.  What a decode's CPU part costs, without the GPU.
    void lane_bench() {
        if (!pool) { std::fprintf(stderr, "lane bench: no CPU lane\n"); return; }
        std::vector<int> moe_l;
        for (int li = 0; li < c.n_layers; ++li)
            if (!L[li].dense && L[li].gu_bytes) moe_l.push_back(li);
        std::mt19937 rng(7);
        for (int i = 0; i < c.n_embd; ++i) h_z[i] = (float) ((int) (rng() % 2001) - 1000) / 1000.0f;
        // host memory's read speed: 1 GiB of experts summed in 256 KiB pieces by the pool
        {
            const Layer& l0 = L[moe_l[0]];
            const size_t span = std::min<size_t>((size_t) 1 << 30, l0.gu_bytes * c.n_expert), piece = 256 << 10;
            const int n = (int) (span / piece);
            std::vector<double> part(n);
            for (int rep = 0; rep < 2; ++rep) {
                const double t0 = now_s();
                pool->run(n, [&](int i) {
                    const uint64_t* p = (const uint64_t*) (l0.host_gu + (size_t) i * piece);
                    uint64_t a = 0, b = 0, c2 = 0, d = 0;
                    for (size_t k = 0; k < piece / 8; k += 4) {
                        a += p[k];
                        b += p[k + 1];
                        c2 += p[k + 2];
                        d += p[k + 3];
                    }
                    part[i] = (double) (a + b + c2 + d);
                });
                const double dt = now_s() - t0;
                if (rep == 1)
                    std::fprintf(stderr, "lane bench: host memory read %.1f GB/s with %d threads\n", span / dt / 1e9,
                                 pool->size());
            }
        }
        // one thread, one expert's matrices again and again (in the caches: the kernels' own speed), then each time
        // another expert's (from RAM); then a layer's 128 experts' gate/up rows over the whole pool
        {
            const Layer& l = L[moe_l[0]];
            const int E = c.n_embd, ffe = (int) (l.gu_bytes / strata::ggml_row_bytes(l.gu_type, E) / 2);
            const size_t gu_rb = strata::ggml_row_bytes(l.gu_type, E), dn_rb = strata::ggml_row_bytes(l.dn_type, ffe);
            std::vector<float> a(ffe), out(std::max(2 * ffe, E));
            for (auto& v : a) v = (float) ((int) (rng() % 2001) - 1000) / 1000.0f;
            g4cpu::Q8 zq, aq;
            g4cpu::quantize(h_z, E, zq);
            g4cpu::quantize(a.data(), ffe, aq);
            const g4cpu::Q8* xz[1] = {&zq};
            const g4cpu::Q8* xa[1] = {&aq};
            float* os[1] = {out.data()};
            const int pf_now = g4cpu::get_prefetch();
            for (int pass = 0; pass < 6; ++pass) {
                const bool hot = pass == 0;
                static const int pfs[6] = {-1, -1, 0, 1024, 2048, 4096};
                g4cpu::set_prefetch(pfs[pass] < 0 ? pf_now : pfs[pass]);
                const int reps = 40;
                double tg = 0, td = 0;
                for (int r = 0; r < reps + 2; ++r) {
                    const int e = hot ? 0 : (int) (rng() % c.n_expert);
                    const double t0 = now_s();
                    g4cpu::rows_multi(l.gu_type, l.host_gu + (size_t) e * l.gu_bytes, gu_rb, 0, 2 * ffe, xz, 1, os);
                    const double t1 = now_s();
                    g4cpu::rows_multi(l.dn_type, l.host_dn + (size_t) e * l.dn_bytes, dn_rb, 0, E, xa, 1, os);
                    const double t2 = now_s();
                    if (r >= 2) { tg += t1 - t0; td += t2 - t1; }
                }
                std::fprintf(stderr, "lane bench: 1 thread, prefetch %d, %s: gate/up (type %d) %.3f ms, %.1f GB/s; down (type %d) "
                             "%.3f ms, %.1f GB/s\n", g4cpu::get_prefetch(),
                             hot ? "the same expert (cached)" : "a random expert (RAM)", l.gu_type,
                             tg / reps * 1e3, l.gu_bytes * reps / tg / 1e9, l.dn_type, td / reps * 1e3,
                             l.dn_bytes * reps / td / 1e9);
            }
            g4cpu::set_prefetch(pf_now);
            constexpr int RC = 64;
            const int c1 = (2 * ffe + RC - 1) / RC;
            std::vector<float> big((size_t) c.n_expert * 2 * ffe);
            for (int rep = 0; rep < 3; ++rep) {
                const double t0 = now_s();
                pool->run(c.n_expert * c1, [&](int it) {
                    const int e = it / c1, r0 = (it % c1) * RC, r1 = std::min(2 * ffe, r0 + RC);
                    float* o1[1] = {big.data() + (size_t) e * 2 * ffe + r0};
                    g4cpu::rows_multi(l.gu_type, l.host_gu + (size_t) e * l.gu_bytes, gu_rb, r0, r1, xz, 1, o1);
                });
                const double dt = now_s() - t0;
                if (rep == 2)
                    std::fprintf(stderr, "lane bench: %d threads, a layer's 128 experts' gate/up: %.2f ms, %.1f GB/s\n",
                                 pool->size(), dt * 1e3, l.gu_bytes * c.n_expert / dt / 1e9);
            }
        }
        for (int spin : {0, 50, 3000})
            for (int gap_us : {0, 500})
                for (int ne : {3, 6}) {
                    pool->set_spin_us(spin);
                    std::fill(lane_ph, lane_ph + 5, 0.0);
                    lane_prof = true;
                    double tot = 0, bytes = 0;
                    const int iters = 150;
                    for (int it = 0; it < iters + 10; ++it) {
                        const int li = moe_l[rng() % moe_l.size()];
                        std::vector<CpuJob> jobs;
                        std::vector<int> es;
                        while ((int) es.size() < ne) {
                            const int e = (int) (rng() % c.n_expert);
                            if (std::find(es.begin(), es.end(), e) == es.end()) es.push_back(e);
                        }
                        for (int e : es) jobs.push_back({e, 0, 1.0f / ne});
                        if (gap_us > 0) {
                            const double t = now_s();
                            while (now_s() - t < gap_us * 1e-6) std::this_thread::yield();
                        }
                        if (it == 10) { std::fill(lane_ph, lane_ph + 5, 0.0); tot = 0; bytes = 0; }
                        const double t0 = now_s();
                        cpu_experts_run(li, jobs, 1);
                        tot += now_s() - t0;
                        bytes += (double) ne * (L[li].gu_bytes + L[li].dn_bytes);
                    }
                    lane_prof = false;
                    std::fprintf(stderr,
                                 "lane bench: spin %d us, gap %d us, %d experts: %.3f ms a call, %.3f an expert, %.1f GB/s"
                                 " (quantize %.3f, gate/up %.3f, gelu %.3f, down %.3f, sum %.3f ms)\n",
                                 spin, gap_us, ne, tot / iters * 1e3, tot / iters / ne * 1e3, bytes / tot / 1e9,
                                 lane_ph[0] / iters * 1e3, lane_ph[1] / iters * 1e3, lane_ph[2] / iters * 1e3,
                                 lane_ph[3] / iters * 1e3, lane_ph[4] / iters * 1e3);
                }
        pool->set_spin_us(kLaneSpin);
    }

    // ---- dev_pass: a decode pass's experts with no stop on the host (the kernels above k_route_dev) -----------------
    // The cache learns between passes: the choices a pass logged are counted, and up to admit_per_layer of
    // each layer's experts it computed on the CPU are copied into the cache on the copy stream; a slot whose copy has
    // not landed is left out of the next pass's table (its expert computed on the CPU once more), so no pass waits
    // for a copy.
    bool dev_ok = false;
    long dev_passes = 0;
    Bell *bell = nullptr, *bell_d = nullptr;
    uint32_t* d_seq = nullptr;
    unsigned long long *d_tab = nullptr, *h_tab = nullptr, *h_tab_d = nullptr, *d_gptr = nullptr, *d_gdptr = nullptr;
    // the layers whose experts' types the CPU lane does not compute: k_stage_experts copies the missing ones into VRAM
    // (stage, n_stage slots of slot_bytes), beside the layer's cached experts on a stream of its own.  The matmuls'
    // own reads of mapped memory ran at ~8 GB/s on the RTX 5070 Laptop, a third of a copy's.
    uint8_t* stage = nullptr;
    int n_stage = 0, stage_blocks = 0;
    int32_t* d_sid = nullptr;
    cudaStream_t ss = nullptr;
    cudaEvent_t ev_fork = nullptr, ev_join = nullptr;
    // Experts off the card copied to it while a decode pass runs (Moves, move_serve).  MANTISSA_G4_SPLIT=1: part of a
    // layer's come over PCIe while the CPU computes the others, at most MANTISSA_G4_SPLIT_MAX (Split); 2 .. 100: always
    // that % of them.
    // MANTISSA_G4_AHEAD=N: up to N of the next layer's likely ones are copied while this one runs.  Neither changes what
    // is computed, only where.
    int split_pct = 0, split_max = 0, ahead_max = 0, split_now = 0, ahead_now = 0, kern_now = 0;
    float* d_spg = nullptr;                          // [n_layers][2] (Split::gpu)
    unsigned long long* d_when = nullptr;
    int32_t* d_ssid = nullptr;
    uint8_t* mv_vram = nullptr;
    Mover mover;                                     // (slots: the picked layer's, then the next one's, two sets)
    Moves* moves = nullptr;
    unsigned long long* d_atab = nullptr;            // [2][n_expert]
    float* d_ahl = nullptr;
    int32_t* d_spl = nullptr;
    std::vector<__half*> guess_w;                    // (k_guess_weights; null: no guess after this layer)
    bool ahead_after(int li) const { return ahead_now > 0 && li < (int) guess_w.size() && guess_w[li]; }
    std::thread move_thr;
    std::atomic<bool> move_nap{false}, move_on{false};
    // us = at + per x over the last few thousand (x, us): how long the CPU, or a burst of copies, takes over x MB
    struct LineFit {
        double n = 0, x = 0, y = 0, xx = 0, xy = 0;
        void put(double a, double us, double w = 1.0) {
            constexpr double kKeep = 0.9995;
            n = n * kKeep + w; x = x * kKeep + w * a; y = y * kKeep + w * us;
            xx = xx * kKeep + w * a * a; xy = xy * kKeep + w * a * us;
        }
        void seed(double at, double per) { put(4.0, at + 4.0 * per, 50.0); put(40.0, at + 40.0 * per, 50.0); }
        void line(double& at, double& per) const {
            const double d = n * xx - x * x;
            per = d > 1e-6 * n * xx ? (n * xy - x * y) / d : 0.0;
            at = (y - per * x) / n;
            if (per <= 0.0 || at < 0.0) { at = 0.0; per = y / x; }
        }
        void take(double a, double us) {   // (a thread the system stopped for a while says nothing)
            double at, per;
            line(at, per);
            put(a, std::min(us, 3.0 * (at + per * a)));
        }
        void to(float* c) const {
            double at, per;
            line(at, per);
            std::atomic_ref<float>(c[0]).store((float) at, std::memory_order_relaxed);
            std::atomic_ref<float>(c[1]).store((float) per, std::memory_order_relaxed);
        }
    };
    LineFit cpu_fit, copy_fit;   // (the bell's thread's, the mover's)
    std::vector<uint8_t> cpu_seen;
    std::atomic<long> mv_n{0}, mv_bursts{0}, mv_us{0}, mv_call_us{0}, mv_late{0};
    // What the split takes off a layer with r experts off the card, us, as k_route_dev decides it; and whether a pass of
    // T tokens gets it: not where that is less than its own launches (a layer's 3, some 5 us each)
    std::array<float, 9> split_us;
    double split_saves(int r, const Layer& l) const {
        const float* k = moves->cost;
        const double mb = (double) (l.gu_bytes + l.dn_bytes) * 1e-6, all = r ? k[0] + r * mb * k[1] : 0.0;
        double least = all;
        for (int p = 1; p <= std::min(r, split_max); ++p)
            least = std::min(least, std::max(p < r ? k[0] + (r - p) * mb * k[1] : 0.0, k[2] + p * mb * k[3]));
        return all - least;
    }
    bool split_on(int T) const { return split_now > 1 || (split_now == 1 && T < (int) split_us.size() && split_us[T] > 15.0f * n_trunk); }
    void move_ways(int split, int ahead, int kern) {   // (for the passes from here on)
        kern_now = split > 0 ? kern : 0;
        split_now = mover.n && split_max ? split : 0;
        ahead_now = mover.n ? std::min(ahead, ahead_max) : 0;
        move_on.store((split_now > 0 && !kern_now) || ahead_now > 0);
    }
    bool move_takes(const Layer& l) const {
        return !l.dense && l.pinned && l.cpu_ok && l.gu_bytes % 16 == 0 && l.dn_bytes % 16 == 0;
    }
    void move_init() {
        if (const char* v = std::getenv("MANTISSA_G4_SPLIT")) split_pct = std::max(0, std::min(std::atoi(v), 100));
        if (const char* v = std::getenv("MANTISSA_G4_AHEAD")) ahead_max = std::max(0, std::min(std::atoi(v), kMoveMax));
        if (split_pct > 0) {
            const char* v = std::getenv("MANTISSA_G4_SPLIT_MAX");
            split_max = std::max(1, std::min(v ? std::atoi(v) : 6, kMoveMax));
        }
        const int n = split_max + 2 * ahead_max;
        if (n == 0 || slot_bytes == 0 || cpu_threads == 0) return;
        if (cudaMalloc(&mv_vram, (size_t) n * slot_bytes) != cudaSuccess) {
            cudaGetLastError();
            mv_vram = nullptr;
            return;
        }
        const int NE = c.n_expert;
        mover.base = (unsigned long long) mv_vram;
        mover.slot = slot_bytes;
        mover.n = n;
        CK(cudaMalloc(&mover.want, (size_t) n * 4));
        CK(cudaMalloc(&mover.got, (size_t) n * 4));
        CK(cudaMalloc(&mover.tag, 8));
        CK(cudaMalloc(&mover.count, kMoveCounts * 8));
        CK(cudaMemset(mover.want, 0xff, (size_t) n * 4));
        CK(cudaMemset(mover.got, 0, (size_t) n * 4));
        CK(cudaMemset(mover.tag, 0, 8));
        CK(cudaMemset(mover.count, 0, kMoveCounts * 8));
        CK(cudaHostAlloc(&moves, sizeof(Moves), cudaHostAllocMapped));
        std::memset(moves, 0, sizeof(Moves));
        split_us.fill(1e4f);         // (tried first)
        cpu_fit.seed(10.0, 20.0);    // (first guesses: 50 GB/s, 24 GB/s)
        copy_fit.seed(80.0, 41.0);
        cpu_fit.to(moves->cost);
        copy_fit.to(moves->cost + 2);
        CK(cudaHostGetDevicePointer((void**) &mover.mail, moves, 0));
        CK(cudaMalloc(&d_atab, (size_t) 2 * NE * 8));
        CK(cudaMalloc(&d_ahl, (size_t) cpu_max_t * NE * 4));
        CK(cudaMalloc(&d_spl, (size_t) 2 * kMoveMax * 4));
        guess_w.assign((size_t) c.n_layers, nullptr);
        for (int li = 0; ahead_max > 0 && li + 1 < n_trunk; ++li) {
            const Layer &l = L[li], &n = L[li + 1];
            if (l.dense || !move_takes(n) || l.router.type != 0 || n.router.type != 0) continue;
            CK(cudaMalloc(&guess_w[li], (size_t) NE * c.n_embd * 2));
            k_guess_weights<<<NE, 256, 0, s>>>((const float*) n.router.p, c.gemma ? n.router_scale : n.ffn_norm,
                                               c.gemma ? l.router_scale : l.ffn_norm, c.n_embd, NE, guess_w[li]);
        }
        CK(cudaStreamSynchronize(s));
        CK(cudaMalloc(&d_ssid, (size_t) kMoveMax * 4));
        CK(cudaMalloc(&d_when, 3 * 8));
        CK(cudaMalloc(&d_spg, (size_t) c.n_layers * 2 * 4));
        {
            std::vector<float> g((size_t) c.n_layers * 2);
            for (int i = 0; i < c.n_layers; ++i) { g[2 * i] = 300.0f; g[2 * i + 1] = 45.0f; }   // (first guesses)
            CK(cudaMemcpy(d_spg, g.data(), g.size() * 4, cudaMemcpyHostToDevice));
        }
        if (!ss) {
            int dev = 0;
            CK(cudaGetDevice(&dev));
            CK(cudaDeviceGetAttribute(&stage_blocks, cudaDevAttrMultiProcessorCount, dev));
            stage_blocks = std::max(1, stage_blocks);
            CK(cudaStreamCreateWithFlags(&ss, cudaStreamNonBlocking));
            CK(cudaEventCreateWithFlags(&ev_fork, cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&ev_join, cudaEventDisableTiming));
        }
        if (const char* v = std::getenv("MANTISSA_G4_SPLIT_KERNEL")) kern_now = std::atoi(v);
        move_ways(split_pct, ahead_max, kern_now);
        std::fprintf(stderr, "gemma4: a decode pass's missing experts copied to the card too: %d%% of a layer's (%d at most), "
                             "%d of the next one's ahead (%.0f MiB of slots)\n", split_pct, split_max, ahead_max,
                     (double) n * slot_bytes / 1048576.0);
    }
    // The mover: the experts the GPU asks for (Moves) into their slots, each followed by its tag, on a stream of their
    // own.  It spins while passes come, as the bell's thread does, then naps.
    void move_serve(int dev) {
        using clk = std::chrono::steady_clock;
        CK(cudaSetDevice(dev));
        cudaStream_t cp = nullptr;
        cudaEvent_t ev = nullptr;
        CK(cudaStreamCreateWithFlags(&cp, cudaStreamNonBlocking));
        CK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
        constexpr uint32_t kTags = 4096;   // (far more than are ever on their way)
        uint32_t *tags = nullptr, at = 0;
        CK(cudaHostAlloc(&tags, kTags * 4, 0));
        const auto word = [](uint32_t& x) { return std::atomic_ref<uint32_t>(x).load(std::memory_order_acquire); };
        uint32_t did_split = 0, did_ahead = 0, seen = bell_wakes.load();
        std::vector<uint32_t> sent((size_t) mover.n, 0);   // each slot's last
        // Guesses go two at a time, the likeliest first, and only until their layer is picked: what is on its way cannot
        // be taken back, and the experts a layer does need would wait behind it.
        constexpr int kGuesses = 2, kEvents = 64;
        struct { int layer, n, at; uint32_t tag; int32_t e[kMoveMax], to[kMoveMax]; } next{};
        std::array<cudaEvent_t, kEvents> evs{};
        for (auto& e : evs) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
        unsigned first = 0, last = 0;   // the events of the copies on their way: first .. last - 1
        double alone = 0;               // the MB on their way, when they were asked for at once
        auto busy = clk::now(), t0 = busy;
        const auto begin = [&](clk::time_point t, double mb) {
            alone = first == last ? mb : 0.0;
            if (first == last) { t0 = t; ++mv_bursts; }
        };
        const auto send = [&](const Layer& l, int e, int sl, uint32_t tag) {
            sent[sl] = tag;
            uint8_t* to = mv_vram + (size_t) sl * slot_bytes;
            CK(cudaMemcpyAsync(to, l.host_gu + (size_t) e * l.gu_bytes, l.gu_bytes, cudaMemcpyHostToDevice, cp));
            CK(cudaMemcpyAsync(to + l.dn_off, l.host_dn + (size_t) e * l.dn_bytes, l.dn_bytes, cudaMemcpyHostToDevice, cp));
            tags[at] = tag;
            CK(cudaMemcpyAsync(mover.got + sl, tags + at, 4, cudaMemcpyHostToDevice, cp));
            at = (at + 1) % kTags;
            ++mv_n;
        };
        const auto sent_off = [&](clk::time_point t) {
            CK(cudaEventRecord(evs[last++ % kEvents], cp));
            busy = clk::now();
            mv_call_us += (long) std::chrono::duration_cast<std::chrono::microseconds>(busy - t).count();
        };
        const auto good = [&](int li, int e, int sl) {
            return li >= 0 && li < c.n_layers && move_takes(L[li]) && e >= 0 && e < c.n_expert && sl >= 0 && sl < mover.n;
        };
        for (unsigned spins = 0;;) {
            if (const uint32_t x = word(moves->split_tag); x != did_split) {
                did_split = x;
                const auto t = clk::now();
                const int li = (int) moves->split_layer, n = std::min((int) moves->split_n, kMoveMax);
                int m = 0;
                for (int i = 0; i < n; ++i) m += good(li, moves->split_e[i], moves->split_at[i]) && sent[moves->split_at[i]] != moves->split_want[i];
                busy = t;
                if (!m) continue;
                begin(t, m * (double) (L[li].gu_bytes + L[li].dn_bytes) * 1e-6);
                for (int i = 0; i < n; ++i) {
                    const int e = moves->split_e[i], sl = moves->split_at[i];
                    if (good(li, e, sl) && sent[sl] != moves->split_want[i]) send(L[li], e, sl, moves->split_want[i]);
                }
                sent_off(t);
                continue;
            }
            if (const uint32_t x = word(moves->ahead_tag); x != did_ahead) {
                did_ahead = x;
                mv_late += next.n - next.at;
                next.layer = (int) moves->ahead_layer;
                next.n = std::min((int) moves->ahead_n, kMoveMax);
                next.at = 0;
                next.tag = x;
                std::copy(moves->ahead_e, moves->ahead_e + kMoveMax, next.e);
                std::copy(moves->ahead_at, moves->ahead_at + kMoveMax, next.to);
            }
            if (next.at < next.n) {
                if (word(moves->picked) >= (uint32_t) (next.layer + 1)) {
                    mv_late += next.n - next.at;
                    next.at = next.n;
                } else if (last - first < (unsigned) kGuesses) {
                    const auto t = clk::now();
                    const int i = next.at++;
                    if (good(next.layer, next.e[i], next.to[i])) {
                        const Layer& l = L[next.layer];
                        begin(t, (double) (l.gu_bytes + l.dn_bytes) * 1e-6);
                        send(l, next.e[i], next.to[i], next.tag);
                        sent_off(t);
                    }
                    continue;
                }
            }
            const bool flying = first != last;
            if (flying) {   // (asking also sends off what Windows still holds back)
                const cudaError_t q = cudaEventQuery(evs[first % kEvents]);
                if (q != cudaErrorNotReady) {
                    CK(q);
                    if (++first == last) {
                        const double us = std::chrono::duration<double, std::micro>(clk::now() - t0).count();
                        mv_us += (long) us;
                        if (alone > 0.0) {
                            copy_fit.take(alone, us + 30.0);   // (and the card's own work on them)
                            copy_fit.to(moves->cost + 2);
                        }
                    }
                    continue;
                }
            }
            if (!flying) {   // (a layer's own request ends the rest at once; a guess's, some 10 us late, is in time still)
                if (resting) g4cpu::wait_turn(&moves->split_tag, did_split);
                else for (int i = 0; i < 4; ++i) G4_PAUSE();
            }
            if (bell_stop.load(std::memory_order_relaxed)) break;
            if ((++spins & 63u) != 0) continue;
            const auto now = clk::now();
            if (const uint32_t wk = bell_wakes.load(); wk != seen) {
                seen = wk;
                if (move_on.load()) busy = now;
            }
            if (flying || now - busy < std::chrono::milliseconds(20)) continue;
            std::unique_lock<std::mutex> lk(bell_mu);
            move_nap.store(true);
            bell_cv.wait_for(lk, std::chrono::milliseconds(5), [&] {
                return bell_stop.load() || (move_on.load() && bell_wakes.load() != seen);
            });
            move_nap.store(false);
        }
        cudaStreamSynchronize(cp);
    }
    // before the cache is sized: the staging slots' VRAM, when a layer needs them
    void stage_init() {
        move_init();
        bool gpu_only = false;   // (a layer the CPU lane does not compute: all its missing experts come this way)
        for (const Layer& l : L) gpu_only |= !l.dense && l.pinned && !lane_types(l);
        const int n = gpu_only ? 2 * c.n_used : 0;
        if (n == 0 || slot_bytes == 0 || cpu_threads == 0) return;
        if (cudaMalloc(&stage, (size_t) n * slot_bytes) != cudaSuccess) {
            cudaGetLastError();
            stage = nullptr;
            return;
        }
        n_stage = n;
        CK(cudaMalloc(&d_sid, (size_t) n * 4));
        int dev = 0;
        CK(cudaGetDevice(&dev));
        CK(cudaDeviceGetAttribute(&stage_blocks, cudaDevAttrMultiProcessorCount, dev));
        stage_blocks = std::max(1, stage_blocks);
        if (!ss) {
            CK(cudaStreamCreateWithFlags(&ss, cudaStreamNonBlocking));
            CK(cudaEventCreateWithFlags(&ev_fork, cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&ev_join, cudaEventDisableTiming));
        }
        std::fprintf(stderr, "gemma4: experts off the card copied over PCIe into %d staging slots (%.0f MiB), beside the cached ones\n", n,
                     (double) n * slot_bytes / 1048576.0);
    }
    // the CPU lane computes the layer's experts' types (MXFP4 has a CPU kernel now, mantissa-nemochonk's; here its
    // experts stay on the GPU as before, until the lane is measured on a model with them)
    static bool lane_types(const Layer& l) {
        return g4cpu::supported(l.gu_type) && g4cpu::supported(l.dn_type) && l.gu_type != 39 && l.dn_type != 39;
    }
    std::vector<unsigned long long> tab_now, tab_dev;   // the table of this pass; what the device holds
    float *d_dscale = nullptr, *d_ebias = nullptr, *d_pw = nullptr, *d_eo = nullptr, *m_pw = nullptr, *m_pw_d = nullptr, *h_z_d = nullptr,
          *h_moe_d = nullptr;
    int32_t *d_pgpu = nullptr, *d_pid = nullptr, *d_toff = nullptr, *d_gst = nullptr, *d_ng = nullptr, *d_etok = nullptr, *d_edst = nullptr,
            *d_log = nullptr, *h_log = nullptr, *m_pid = nullptr, *m_pid_d = nullptr;
    void *d_xscr = nullptr, *d_zq = nullptr;
    int dev_cap = 0, log_T = 0;
    // the decode passes' CUDA graphs (forward), by tokens and logits; gmode while one is captured
    bool gmode = false;
    int *d_pos = nullptr, *h_pos = nullptr, *h_pos_d = nullptr;
    std::unordered_map<long long, cudaGraphExec_t> gexec;
    // a decode pass's attention in up to kAttnSplits blocks a (head, token)
    static constexpr int kAttnSplits = 32;
    float* attn_part = nullptr;
    size_t attn_part_cap = 0;   // floats
    double* rope_inv[2] = {nullptr, nullptr};   // the full layers' inverse frequencies and the sliding ones' (k_rope_inv)
    const double* rope_inv_of(bool sw, int n_rot, double base, const float* fac) {
        double*& p = rope_inv[sw ? 1 : 0];
        if (!p) {
            CK(cudaMalloc(&p, (size_t) (n_rot / 2) * sizeof(double)));
            k_rope_inv<<<1, 128, 0, s>>>(p, n_rot, base, fac);
        }
        return p;
    }
    double2* rope_tab = nullptr;   // [2][cpu_max_t][256]: a dev pass's rope angles, sliding then full layers
    // MANTISSA_G4_LANE_SKIP=1, for timing only: the CPU lane's experts skipped (their sum zero, the text wrong) - what
    // a token costs the GPU alone
    bool lane_skip = false;
    // A copy into the cache costs the link and host memory's bandwidth that the CPU lane reads with: one admitted at
    // the decode's every miss (2 a layer, 60 a token) churns a cache that holds a seventh of the experts.  So an
    // expert comes in only when its use (its score) is dev_gain times the one it would push out (always into
    // a free slot), and at most dev_admit_max a pass (MANTISSA_G4_ADMIT_MAX; 0: a run that repeats).
    static constexpr double dev_gain = 1.5;
    int dev_admit_max = 16;   // (8 to 16: 54 -> 57% from the cache; with MTP 32 -> 33.4 tok/s on the RTX 5070 Laptop)
    long dev_skipped = 0, dev_gpu = 0, dev_cpu = 0;   // (an expert a layer a pass: in the table, not)
    std::vector<int> learn_cand, learn_adm, learn_vict;   // dev_learn's
    std::vector<std::pair<long long, int>> learn_fly;                  // (admissions on their way: their order, their slot)
    std::vector<strata::kernels::NativeExpertLayout> nel;
    std::thread bell_thr;
    std::atomic<bool> bell_stop{false}, bell_nap{false};
    std::atomic<uint32_t> bell_wakes{0};
    std::mutex bell_mu;
    std::condition_variable bell_cv;

    static bool grouped_type(int t) {   // (native_expert_grouped's kernels)
        return (t >= 10 && t <= 14) || (t >= 16 && t <= 23) || t == 29 || t == 42 || t == 2 || t == 3 || t == 6 ||
               t == 7 || t == 8 || t == 39 || t == 30;
    }
    void dev_init() {
        if (const char* v = std::getenv("MANTISSA_G4_ADMIT_MAX")) dev_admit_max = std::max(0, std::atoi(v));
        if (!pool || n_slots == 0 || c.n_expert > kRouteMaxE || c.n_used > 32) return;
        const int E = c.n_embd;
        int ffe_max = 0;
        nel.assign(c.n_layers, {});
        for (int li = 0; li < c.n_layers; ++li) {
            const Layer& l = L[li];
            if (l.dense) continue;
            if (!grouped_type(l.gu_type) || !grouped_type(l.dn_type)) return;
            const size_t gu_rb = strata::ggml_row_bytes(l.gu_type, E);
            const int ffe = (int) (l.gu_bytes / gu_rb / 2);
            if (E % 256 || ffe % 32) return;
            strata::kernels::NativeExpertLayout& n = nel[li];
            n.gu_type = n.u_type = l.gu_type;
            n.d_type = l.dn_type;
            n.n_embd = E;
            n.n_ff = ffe;
            n.gu_row = n.u_row = gu_rb;
            n.d_row = strata::ggml_row_bytes(l.dn_type, ffe);
            n.up_off = (size_t) ffe * gu_rb;
            n.down_off = l.dn_off;
            n.bytes = l.dn_off + l.dn_bytes;
            ffe_max = std::max(ffe_max, ffe);
        }
        const int K = c.n_used, NL = c.n_layers, NE = c.n_expert;
        dev_cap = cpu_max_t * K;
        CK(cudaHostAlloc(&bell, sizeof(Bell), cudaHostAllocMapped));
        std::memset(bell, 0, sizeof(Bell));
        CK(cudaHostGetDevicePointer((void**) &bell_d, bell, 0));
        CK(cudaHostAlloc(&m_pid, (size_t) dev_cap * 4, cudaHostAllocMapped));
        CK(cudaHostGetDevicePointer((void**) &m_pid_d, m_pid, 0));
        CK(cudaHostAlloc(&m_pw, (size_t) dev_cap * 4, cudaHostAllocMapped));
        CK(cudaHostGetDevicePointer((void**) &m_pw_d, m_pw, 0));
        CK(cudaHostGetDevicePointer((void**) &h_z_d, h_z, 0));
        CK(cudaHostGetDevicePointer((void**) &h_moe_d, h_moe, 0));
        CK(cudaMalloc(&d_seq, 4));
        CK(cudaMemset(d_seq, 0, 4));
        CK(cudaMalloc(&d_tab, (size_t) NL * NE * 8));
        CK(cudaMemset(d_tab, 0, (size_t) NL * NE * 8));
        CK(cudaHostAlloc(&h_tab, (size_t) NL * NE * 8, cudaHostAllocMapped));
        CK(cudaHostGetDevicePointer((void**) &h_tab_d, h_tab, 0));
        tab_now.assign((size_t) NL * NE, 0);
        tab_dev.assign((size_t) NL * NE, 0);
        std::vector<float> ds((size_t) NL * NE, 1.0f);
        for (int li = 0; li < NL; ++li)
            if (!L[li].dense && (int) L[li].down_scale.size() == NE)
                std::copy(L[li].down_scale.begin(), L[li].down_scale.end(), ds.begin() + (size_t) li * NE);
        CK(cudaMalloc(&d_dscale, ds.size() * 4));
        CK(cudaMemcpy(d_dscale, ds.data(), ds.size() * 4, cudaMemcpyHostToDevice));
        // a sigmoid router's selection bias (exp_probs_b), every layer's (0 where a layer has none)
        if (c.sigmoid && std::any_of(L.begin(), L.end(), [](const Layer& l) { return !l.exp_bias.empty(); })) {
            std::vector<float> eb((size_t) NL * NE, 0.0f);
            for (int li = 0; li < NL; ++li)
                if ((int) L[li].exp_bias.size() == NE)
                    std::copy(L[li].exp_bias.begin(), L[li].exp_bias.end(), eb.begin() + (size_t) li * NE);
            CK(cudaMalloc(&d_ebias, eb.size() * 4));
            CK(cudaMemcpy(d_ebias, eb.data(), eb.size() * 4, cudaMemcpyHostToDevice));
        }
        CK(cudaMalloc(&d_pid, (size_t) dev_cap * 4));
        CK(cudaMalloc(&d_pw, (size_t) dev_cap * 4));
        CK(cudaMalloc(&d_toff, (size_t) cpu_max_t * 4));
        // (two lists of groups: the cached experts, and from dev_cap + 1 on the ones over PCIe)
        CK(cudaMalloc(&d_gptr, (size_t) (2 * dev_cap + 2) * 8));
        CK(cudaMalloc(&d_gdptr, (size_t) (2 * dev_cap + 2) * 8));
        CK(cudaMalloc(&d_pgpu, (size_t) dev_cap * 4));
        CK(cudaMalloc(&d_gst, (size_t) (2 * dev_cap + 2) * 4));
        CK(cudaMalloc(&d_ng, 3 * 4));
        CK(cudaMalloc(&d_etok, (size_t) dev_cap * 4));
        CK(cudaMalloc(&d_edst, (size_t) dev_cap * 4));
        CK(cudaMalloc(&d_log, (size_t) NL * dev_cap * 4));
        CK(cudaHostAlloc(&h_log, (size_t) NL * dev_cap * 4, 0));
        CK(cudaMalloc(&d_eo, (size_t) dev_cap * E * 4));
        CK(cudaMalloc(&d_xscr, strata::kernels::native_expert_scratch_bytes(dev_cap, ffe_max)));
        CK(cudaMalloc(&d_zq, k::native_q8_1_bytes(E, cpu_max_t)));
        CK(cudaMalloc(&d_pos, 4));
        CK(cudaHostAlloc(&h_pos, 4, cudaHostAllocMapped));
        CK(cudaHostGetDevicePointer((void**) &h_pos_d, h_pos, 0));
        bell_thr = std::thread([this] { bell_serve(); });
        if (mover.n) {
            int dev = 0;
            CK(cudaGetDevice(&dev));
            move_thr = std::thread([this, dev] { move_serve(dev); });
        }
        dev_ok = true;
        std::fprintf(stderr, "gemma4: a decode pass's experts picked on the GPU, the ones not cached computed by the CPU "
                             "while it runs\n");
    }
    void dev_stop() {
        if (!bell_thr.joinable()) return;
        { std::atomic_ref<uint32_t>(bell->abort).store(1, std::memory_order_release); }
        bell_stop.store(true);
        {
            std::lock_guard<std::mutex> lk(bell_mu);
            bell_cv.notify_all();
        }
        bell_thr.join();
        if (move_thr.joinable()) move_thr.join();
    }
    ~Engine() { dev_stop(); }
    // MANTISSA_G4_REST: what the CPU's threads do while they wait for the GPU or for each other.  0: spin; 1: rest (UMWAIT,
    // where the CPU has it); 2: the lane's workers at the clock that saves power too.  A laptop's CPU and GPU share their
    // power, and with less of it the GPU's memory runs slower.  Between passes only.
    int rest_mode = 0, rest_now = 0;
    std::atomic<bool> resting{false};
    void threads_set(int n) {   // (a trial's switch, between two requests: the lane of n threads)
        if (!pool || n <= 0 || n == pool->size()) return;
        pool = std::make_unique<g4cpu::Pool>(n);
        pool->set_spin_us(kLaneSpin);
        if (rest_now > 1) pool->place(g4cpu::Place::Saving);
    }
    void rest_set(int mode) {
        if (mode == rest_now || !pool) return;
        rest_now = mode;
        resting = g4cpu::rest_waits(mode > 0);
        pool->place(mode > 1 ? g4cpu::Place::Saving : g4cpu::Place::Free);
    }
    cudaEvent_t ev_done = nullptr;
    // the compute stream's end, as cudaStreamSynchronize, which keeps a core at its highest clock
    void card_done() {
        if (!resting) { CK(cudaStreamSynchronize(s)); return; }
        if (!ev_done) CK(cudaEventCreateWithFlags(&ev_done, cudaEventDisableTiming));
        CK(cudaEventRecord(ev_done, s));
        static const unsigned never = 0;
        for (;;) {
            const cudaError_t q = cudaEventQuery(ev_done);
            if (q != cudaErrorNotReady) { CK(q); return; }
            g4cpu::rest_turn(&never, 0);
        }
    }
    void bell_wake() {
        bell_wakes.fetch_add(1);
        if (bell_nap.load() || move_nap.load()) {
            std::lock_guard<std::mutex> lk(bell_mu);
            bell_cv.notify_all();
        }
    }
    // The host's side of the bell: a layer's pairs off the card on the CPU lane, their weighted sum into h_moe.  It
    // spins while passes come (20 ms after the last), then naps a millisecond at a time.
    void bell_serve() {
        using clk = std::chrono::steady_clock;
        std::atomic_ref<uint32_t> ring(bell->ring), done(bell->done);
        auto busy = clk::now();
        uint32_t seen = bell_wakes.load();
        std::vector<CpuJob> jobs;
        for (unsigned spins = 0;;) {
            if (ring.load(std::memory_order_acquire)) {
                ring.store(0, std::memory_order_relaxed);
                const int li = (int) bell->layer, T = (int) bell->T, K = c.n_used;
                const uint32_t ticket = bell->ticket;
                jobs.clear();
                for (int p = 0; p < T * K; ++p)   // (-1: the GPU's)
                    if (m_pid[p] >= 0) jobs.push_back({m_pid[p], p / K, m_pw[p]});
                const double t0 = now_s();
                if (lane_skip) std::memset(h_moe, 0, (size_t) T * c.n_embd * 4);   // (a timing test: wrong text)
                else cpu_experts_run(li, jobs, T);
                done.store(ticket, std::memory_order_release);
                const double dt = now_s() - t0;
                bell_cpu_s += dt;
                ++bell_rings;
                if (moves) {
                    cpu_seen.assign((size_t) c.n_expert, 0);
                    int n = 0;
                    for (const CpuJob& j : jobs) n += !std::exchange(cpu_seen[(size_t) j.e], (uint8_t) 1);
                    cpu_fit.take(n * (double) (L[li].gu_bytes + L[li].dn_bytes) * 1e-6, dt * 1e6);
                    cpu_fit.to(moves->cost);
                }
                busy = clk::now();
                continue;
            }
            if (bell_stop.load(std::memory_order_relaxed)) return;
            g4cpu::wait_turn(&bell->ring, 0);
            if ((++spins & 63u) != 0) continue;
            const auto now = clk::now();
            if (const uint32_t wk = bell_wakes.load(); wk != seen) { seen = wk; busy = now; }
            if (now - busy < std::chrono::milliseconds(20)) continue;
            std::unique_lock<std::mutex> lk(bell_mu);
            bell_nap.store(true);
            bell_cv.wait_for(lk, std::chrono::milliseconds(1), [&] {
                return bell_wakes.load() != seen || bell_stop.load() || ring.load(std::memory_order_acquire) != 0;
            });
            bell_nap.store(false);
        }
    }
    // Before a pass (the stream idle): the last dev pass's choices counted and its CPU experts admitted, then this
    // pass's table - the slots whose copies have landed - to the device when it changed.
    // a prompt is read: the experts it used most into the cache, in its free slots (those the pass borrowed too) and in
    // the place of ones used less.  On the copy stream: the answer's first tokens find those that have landed
    void settle() {
        if (score.empty() || n_slots == 0 || !cs) return;
        std::vector<int> keys;
        for (int li = 0; li < n_trunk; ++li)
            for (int e = 0; e < c.n_expert && !L[li].dense; ++e)
                if (const int key = li * c.n_expert + e; score[key] > 0 && !where.count(key)) keys.push_back(key);
        std::stable_sort(keys.begin(), keys.end(), [&](int a, int b) { return score[a] > score[b]; });
        ++epoch;   // (a victim may be any slot but one admitted here)
        CK(cudaEventRecord(ev_now, s));
        for (const int key : keys) {
            const int li = key / c.n_expert;
            int v = -1;
            if (free_for(key, false) < 0) {
                v = lfu_victim(li);
                if (v < 0) continue;
                if (score[key] < dev_gain * score[slot_key[v]]) {
                    if (cls_size.size() > 1) continue;
                    break;   // (the rest are used less, and any slot would do)
                }
            }
            admit(li, key % c.n_expert, ev_now, v);
            ++settled;
        }
        cudaStreamQuery(cs);   // (Windows: off to the GPU now)
    }
    long settled = 0;
    void dev_learn() {
        if (log_T > 0) {
            const int K = c.n_used, n = log_T * K;
            learn_cand.clear();
            double saved = 0;
            for (int li = 0; li < n_trunk; ++li) {   // (a dev pass runs the model's layers, never the MTP block)
                if (L[li].dense) continue;
                ++epoch;
                const int32_t* ids = h_log + (size_t) li * dev_cap;
                int uniq[kRouteMaxE];
                int nu = 0;
                for (int i = 0; i < n; ++i) {
                    bool seen = false;
                    for (int j = 0; j < nu && !seen; ++j) seen = uniq[j] == ids[i];
                    if (!seen) uniq[nu++] = ids[i];
                }
                std::sort(uniq, uniq + nu);
                for (int j = 0; j < nu; ++j) count_use(li * c.n_expert + uniq[j]);
                const long cpu0 = dev_cpu;
                for (int j = 0; j < nu; ++j) {
                    const int key = li * c.n_expert + uniq[j];
                    const bool was = tab_now[key] != 0;
                    ++(was ? dev_gpu : dev_cpu);
                    // (not lookup: the last use's order it keeps is a prompt's; here it was a tenth of a millisecond)
                    if (where.count(key) != 0) { if (was) ++hits; continue; }
                    learn_cand.push_back(key);
                }
                if (split_now == 1 && move_takes(L[li])) saved += split_saves((int) (dev_cpu - cpu0), L[li]);
            }
            if (split_now == 1 && log_T < (int) split_us.size()) split_us[log_T] += 0.1f * ((float) saved - split_us[log_T]);
            // the CPU's experts most used first over all layers: in the layers' order, dev_admit_max went to the
            // first few layers and the last ones never learned (tools/gemma4/cache_sim.py --lane: 37 -> 48% hits)
            std::stable_sort(learn_cand.begin(), learn_cand.end(), [&](int a, int b) { return score[a] > score[b]; });
            ++epoch;   // (a victim may be any slot but one admitted here)
            learn_adm.assign(c.n_layers, 0);
            // slots of one size: the victims are the same for every layer, so found at once, the least used
            // first (looking through a thousand slots for each candidate was half of the time between two passes)
            const bool one_size = cls_size.size() <= 1;
            size_t nv = 0;
            learn_vict.clear();
            if (one_size && !learn_cand.empty()) {
                for (int sl = 0; sl < n_slots; ++sl)
                    if (slot_key[sl] >= 0) learn_vict.push_back(sl);
                const size_t k2 = std::min(learn_vict.size(), (size_t) dev_admit_max);
                std::partial_sort(learn_vict.begin(), learn_vict.begin() + k2, learn_vict.end(), [&](int a, int b) {
                    const double x = score[slot_key[a]], y = score[slot_key[b]];
                    return x < y || (x == y && a < b);
                });
                learn_vict.resize(k2);
            }
            bool rec = true;
            int adm_all = 0;
            for (size_t ci = 0; ci < learn_cand.size(); ++ci) {
                const int key = learn_cand[ci], li = key / c.n_expert;
                if (adm_all >= dev_admit_max) { dev_skipped += (long) (learn_cand.size() - ci); break; }
                if (learn_adm[li] >= admit_per_layer) { ++dev_skipped; continue; }
                int v = -1;
                if (free_for(key, false) < 0) {
                    v = one_size ? (nv < learn_vict.size() ? learn_vict[nv] : -1) : lfu_victim(li);
                    if (v < 0 || score[key] < dev_gain * score[slot_key[v]]) {
                        if (one_size) { dev_skipped += (long) (learn_cand.size() - ci); break; }   // (the rest are used less)
                        ++dev_skipped;
                        continue;
                    }
                    if (one_size) ++nv;
                }
                if (rec) { CK(cudaEventRecord(ev_now, s)); rec = false; }
                admit(li, key % c.n_expert, ev_now, v);
                ++learn_adm[li];
                ++adm_all;
            }
            log_T = 0;
        }
        // the admissions that have landed: they land in their order, so a few queries tell, not one each
        learn_fly.clear();
        for (int sl = 0; sl < n_slots; ++sl)
            if (slot_pending[sl]) learn_fly.push_back({slot_nth[sl], sl});
        std::sort(learn_fly.begin(), learn_fly.end());
        size_t landed = 0;
        for (size_t end = learn_fly.size() - admit_todo.size(); landed < end;) {   // (admit_queue's come last)
            const size_t mid = (landed + end) / 2;
            const cudaError_t q = cudaEventQuery(slot_ev[learn_fly[mid].second]);
            if (q == cudaErrorNotReady) { end = mid; continue; }
            CK(q);
            landed = mid + 1;
        }
        for (size_t i = 0; i < landed; ++i) slot_pending[learn_fly[i].second] = 0;
        std::fill(tab_now.begin(), tab_now.end(), 0ull);
        for (int sl = 0; sl < n_slots; ++sl)
            if (const int key = slot_key[sl]; key >= 0 && !slot_pending[sl]) tab_now[key] = (unsigned long long) slot_ptr(sl);
        if (tab_now != tab_dev) {
            std::memcpy(h_tab, tab_now.data(), tab_now.size() * 8);
            h2d_small(d_tab, h_tab, h_tab_d, tab_now.size() * 8);
            tab_dev = tab_now;
        }
    }
    // A layer's router in a dev pass, and the next one's guess
    void dev_router(int li, int T, const float* in) {
        const Layer& l = L[li];
        if (l.router.type != 0 || T > 8) {
            mv(l.router, in, rl, T);
            return;
        }
        const __half* G = ahead_after(li) ? guess_w[li] : nullptr;
        const int E = c.n_embd, NE = c.n_expert, blocks = ((G ? 2 : 1) * NE + 7) / 8;
        const auto go = [&](auto t) {
            strata::kernels::pdl::launch(k_routers<decltype(t)::value>, dim3(blocks), dim3(256), 0, s, (const float*) l.router.p, G, in, E, NE, rl, d_ahl);
        };
        switch (T) {
        case 1: go(std::integral_constant<int, 1>{}); break;
        case 2: go(std::integral_constant<int, 2>{}); break;
        case 3: go(std::integral_constant<int, 3>{}); break;
        case 4: go(std::integral_constant<int, 4>{}); break;
        case 5: go(std::integral_constant<int, 5>{}); break;
        case 6: go(std::integral_constant<int, 6>{}); break;
        case 7: go(std::integral_constant<int, 7>{}); break;
        default: go(std::integral_constant<int, 8>{}); break;
        }
    }
    // A layer's experts in a dev pass: from moe's input z (rt the router's logits in rl), the sum into moe.
    void dev_experts(int li, int T, float* moe_out, const std::function<void()>& while_cpu) {
        const Layer& l = L[li];
        const int E = c.n_embd, K = c.n_used, NE = c.n_expert;
        const bool guessed = li > 0 && ahead_after(li - 1) && T <= 8;
        Ahead ah;
        if (ahead_after(li) && T <= 8) {
            const int n = li + 1, par = n & 1;
            ah = {ahead_now, split_max + par * ahead_max, n, d_ahl, d_ebias ? d_ebias + (size_t) n * NE : nullptr,
                  d_tab + (size_t) n * NE, d_atab + (size_t) par * NE};
        }
        const unsigned long long* tb = guessed ? d_atab + (size_t) (li & 1) * NE : d_tab + (size_t) li * NE;
        const bool pcie = l.pinned && !l.cpu_ok;
        bool staged = stage && pcie && l.gu_bytes % 16 == 0 && l.dn_bytes % 16 == 0;
        uint8_t* stage = this->stage;   // (the split's slots, when the copy's kernel fills them)
        int n_stage = this->n_stage;
        int32_t* d_sid = this->d_sid;
        Split sp;
        if (split_on(T) && move_takes(l)) {
            sp = {0, split_max, split_now > 1 ? split_now * 0.01f : 0.0f, (float) (l.gu_bytes + l.dn_bytes) * 1e-6f, d_spl,
                  d_spl + kMoveMax};
            if (kern_now) {
                sp.gpu = d_spg + 2 * li;
                sp.when = d_when;
                staged = true;
                stage = mv_vram;
                n_stage = split_max;
                d_sid = d_ssid;
            }
        }
        const int list2 = staged || sp.most ? dev_cap + 1 : 0;
        strata::kernels::pdl::launch(k_route_dev, dim3(ah.n ? 2 : 1), dim3(256), 0, s, rl, T, NE, K, c.norm_topk ? 1 : 0, c.sigmoid ? 1 : 0,
                                      d_ebias ? d_ebias + (size_t) li * NE : nullptr, c.n_group, c.n_group_used,
                                      d_dscale + (size_t) li * NE, c.w_scale, tb,
                                      l.host_gu, l.gu_bytes, l.host_dn, l.dn_bytes, l.dn_off,
                                      pcie, list2, stage, slot_bytes, n_stage, d_sid,
                                      guessed || sp.most || ah.n ? mover : Mover{}, sp, ah, guessed, z, E,
                                      li, d_pid, d_pw, d_pgpu, d_toff, d_gptr, d_gdptr, d_gst, d_ng, d_etok, d_edst,
                                      m_pid_d, m_pw_d, h_z_d, bell_d, d_seq, d_log + (size_t) li * dev_cap);
        mark(2);
        auto stage_on = [&](cudaStream_t st) {
            k_stage_experts<<<stage_blocks, 256, 0, st>>>(d_sid, d_ng, l.host_gu, l.gu_bytes, l.host_dn, l.dn_bytes,
                                                          stage, slot_bytes, l.dn_off, sp);
        };
        const bool beside = staged && ss && kern_now != 1;
        if (beside) {   // (the copy waits on the link, the kernels below on VRAM: side by side)
            CK(cudaEventRecord(ev_fork, s));
            CK(cudaStreamWaitEvent(ss, ev_fork, 0));
            stage_on(ss);
            CK(cudaEventRecord(ev_join, ss));
        }
        if (while_cpu) while_cpu();   // (the GPU's other work of the layer while the CPU computes its experts)
        k::native_quantize_q8_1(z, d_zq, E, T, s);
        auto grouped = [&](int at, const int32_t* n, int cap) {
            if (!strata::kernels::native_expert_grouped(nel[li], d_gptr + at, d_gst + at, n, d_edst, d_etok, cap, T * K,
                                                        d_zq, d_xscr, d_eo, s, std::numeric_limits<float>::infinity(),
                                                        !c.silu, d_gdptr + at))
                die("layer " + std::to_string(li) + ": no grouped kernel for its experts");
        };
        grouped(0, d_ng, T * K);
        if (staged) {
            if (beside) CK(cudaStreamWaitEvent(s, ev_join, 0));
            else stage_on(s);
            grouped(list2, d_ng + 1, std::min(kRouteMaxE, T * K));
        }
        if (sp.most && !sp.gpu) {
            k_wait_landed<<<1, 32, 0, s>>>(d_ng, d_gptr + list2, d_gdptr + list2, l.host_gu, l.gu_bytes, l.host_dn,
                                           l.dn_bytes, mover, sp);
            grouped(list2, d_ng + 1, std::min(split_max, T * K));
        }
        strata::kernels::pdl::launch(k_moe_mix, dim3(T, 4), dim3(256), 0, s, d_pgpu, d_pw, d_eo, d_toff, h_moe_d, bell_d, d_seq, moe_out, K, E, sp, d_ng);
    }

    void dump_vec(std::vector<float>& to, const float* dev, int n) {
        const size_t o = to.size();
        to.resize(o + n);
        CK(cudaMemcpyAsync(to.data() + o, dev, (size_t) n * 4, cudaMemcpyDeviceToHost, s));
        CK(cudaStreamSynchronize(s));
    }

    // T tokens (at most `chunk`) at positions pos0 .. pos0 + T - 1, layer by layer.  The logits (softcapped) of the last
    // token - of every token when all_logits (T at most logit_rows) - left in h_logits.
    void forward(const int* toks, int T, int pos0, bool want_logits, bool all_logits = false) {
        if (nx_mode == 0) next_pass(T > cpu_max_t ? T : 1);   // (an MTP guess is not a pass of the model's)
        const bool big_pass = T > chunk;
        if (T < 1 || T > (pchunk > 0 && !all_logits ? std::max(chunk, pchunk) : chunk))
            die("a pass of " + std::to_string(T) + " tokens");
        if (pos0 + T > max_ctx) die("past --max-context");
        if (all_logits && T > logit_rows) die("all logits of more than logit_rows tokens");
        kv_fit(pos0 + T);
        const bool group_pass = !big_pass && grp_borrow > 0 && T > cpu_max_t && T >= mm_min;
        if (big_pass) big_begin(T);
        if (group_pass) group_begin();
        const int E = c.n_embd;
        if (profile) {
            CK(cudaStreamSynchronize(s));
            prof_t = now_s();
        }
        {
            const size_t rb = strata::ggml_row_bytes(embd->type, embd->shape[0]);
            CK(cudaStreamSynchronize(s));   // h_embd is reused
            const float sc = c.emb_scale;
            auto rows = [&](int t0, int t1) {
                for (int t = t0; t < t1; ++t) {
                    if (toks[t] < 0 || toks[t] >= c.n_vocab) die("token " + std::to_string(toks[t]) + " out of the vocabulary");
                    float* r = h_embd + (size_t) t * E;
                    if (t < (int) row_over.size() && row_over[t]) {   // an image's row, as the projector wrote it
                        std::memcpy(r, row_over[t], (size_t) E * 4);
                        continue;
                    }
                    if (!dequant_row((int) embd->type, g->tensor_data(*embd) + (size_t) toks[t] * rb, E, r))
                        die(std::string("token_embd in ") + embd->type_name() + ": no dequantizer");
                    if (sc != 1.0f)
                        for (int i = 0; i < E; ++i) r[i] *= sc;
                }
            };
            // (a prompt's on the CPU lane's threads: 4,096 rows on one took 70 ms with the GPU waiting)
            constexpr int kRows = 32;
            if (pool && T > 2 * kRows)
                pool->run((T + kRows - 1) / kRows, [&](int i) { rows(i * kRows, std::min(T, (i + 1) * kRows)); });
            else
                rows(0, T);
        }
        // (a decode pass: its experts picked on the GPU, the ones not cached on the CPU while it runs - dev_learn)
        const bool dev_pass = dev_ok && T <= cpu_max_t && !big_pass && lane_on && !trace && nx_mode == 0;
        if (nx_mode == 1 && T != 1) die("an MTP guess of more than one token");
        double t_host = now_s();
        admit_later = dev_pass && later_on;
        if (dev_ok) dev_learn();
        admit_later = false;
        if (dev_pass) {
            dev_learn_s += now_s() - t_host;
            bell_wake();
            ++dev_passes;
            t_host = now_s();
        }
        // A decode pass runs as a CUDA graph, captured once for its number of tokens and logits: its ~1,000 launches
        // become one, and its position is read on the device (d_pos).
        // (the blocks' attention, the models other than Gemma 4, reads it there too: gqa_forward / mla_forward's d_pos)
        const bool graph = dev_pass && span_lo < 0 && row_over.empty() && !profile && dump_dir.empty() &&
                           !check_on();
        const int rows = all_logits ? T : 1;
        const bool lite_now = lite > 0 && want_logits && dump_dir.empty() && rows <= logit_rows && d_amax;
        std::vector<int32_t> pick_e;   // each token's n_used experts and their weights (the host's routing)
        std::vector<float> pick_w;
        // the layers l_from .. l_to - 1 over T rows of h at positions pos0 ..: the model's own (0 .. n_trunk - 1), or the
        // MTP block (n_trunk) - its catch-up after a pass, its guesses - which runs them with the host's routing
        // a copy that is part of a pass.  In a graph by a kernel: a copy's node holds the copy engine's queue from the graph's
        // launch until its turn comes, and the experts asked for while the graph runs (move_serve) would wait behind it
        auto pass_copy = [&](void* dst, const void* src, size_t bytes, cudaMemcpyKind kind) {
            const size_t n = bytes / 4;
            if (gmode) k_copy<<<(unsigned) std::min<size_t>((n + 255) / 256, 128), 256, 0, s>>>((uint32_t*) dst, (const uint32_t*) src, n);
            else CK(cudaMemcpyAsync(dst, src, bytes, kind, s));
        };
        auto layers = [&](int l_from, int l_to, int T, int pos0, bool dev_pass) {
        const float* x_ready = nullptr;
        for (int li = l_from; li < l_to; ++li) {
            Layer& l = L[li];
            const int D = l.D, Hq = c.n_head, Hk = l.Hk;
            if (li == 0) mark(4);
            chk_layer = li;
            // a dev pass's norms around the feed-forward in two kernels (k_g4_mid, k_g4_end)
            const bool fuse_norms = c.gemma && dev_pass && !l.dense && !l.mla && !attn_blocks;
            const bool plain = chain_on && dev_pass && !c.gemma;   // (the other models': k_plain_mid, k_plain_end)
            const float* x_in = x_ready;   // (h after this layer's norm, when the layer before left it)
            x_ready = nullptr;
            // the next layer's attention norm, for the kernel that ends this one (null: that layer runs it itself)
            const float* wn = chain_on && dev_pass && li + 1 < l_to && !attn_blocks ? L[li + 1].attn_norm : nullptr;
            chk_what = "attention";
            // attention
            if (l.mla) {
                strata::blocks::MlaCache& mc = l.mc;
                const strata::core::AttnSpec& at = spec.layers[li].attn;
                strata::blocks::MlaPass ready;
                ready.normed = x_in;
                if (chain_on && dev_pass && mla_tab && at.head_rope == mla_at->head_rope && at.rope.base == mla_at->rope.base)
                    ready.angles = mla_tab;
                if (T >= mm_min && !gmode && mla_prompt_ok(spec.layers[li].attn))
                    mla_prompt(li, T, pos0);
                else if (!strata::blocks::mla_forward(
                             spec.layers[li].attn, E, c.eps, l.mw, mc, h, o, T, pos0, blk_scratch, s, gmode ? d_pos : nullptr,
                             nullptr, [&](const float* qlat, const float* qrope, float* olat, float scale) {
                                 return mla_split(spec.layers[li].attn, mc, qlat, qrope, olat, scale, T, pos0,
                                                  gmode ? max_ctx : pos0 + T, gmode ? d_pos : nullptr);
                             }, &ready))
                    die("layer " + std::to_string(li) + ": the MLA block refused it");
                if (check_on() && !gmode && T <= cpu_max_t) {   // (mla_split against the block's attention, the products alike)
                    if (!strata::blocks::mla_forward(spec.layers[li].attn, E, c.eps, l.mw, mc, h, chk_buf, T, pos0, blk_scratch, s))
                        die("layer " + std::to_string(li) + ": the MLA block refused it");
                    check_cmp(o, chk_buf, (size_t) T * E, "MLA attention (decode)", li, T, pos0, 0);
                }
            } else if (attn_blocks && span_lo < 0) {   // (an image's pass: the engine's own kernels, which take its span)
                namespace sb = strata::blocks;
                auto lin = [](const DW& w) { return sb::Linear{w.p, w.type, w.n_in, w.n_out}; };
                sb::GqaWeights bw;
                bw.q = lin(l.q); bw.k = lin(l.k); bw.o = lin(l.o);
                if (l.has_v) bw.v = lin(l.v);
                bw.attn_norm = l.attn_norm; bw.q_norm = l.q_norm; bw.k_norm = l.k_norm; bw.sinks = l.sinks;
                bw.rope_freqs = l.swa ? nullptr : rope_freqs;
                sb::GqaCache bc{l.Kc, l.Vc, l.slots};
                if (!sb::gqa_forward(spec.layers[li].attn, E, c.eps, 0.0f, bw, bc, h, o, T, pos0, blk_scratch, s,
                                     gmode ? d_pos : nullptr))
                    die("layer " + std::to_string(li) + ": the GQA block refused it");
            } else {
                if (!x_in) rms(h, l.attn_norm, x, E, T);
                if (l.has_v) mv_same({{&l.q, q}, {&l.k, kk}, {&l.v, vv}}, x, T);
                else mv_same({{&l.q, q}, {&l.k, kk}}, x, T);
                if (!l.has_v) pass_copy(vv, kk, (size_t) T * Hk * D * 4, cudaMemcpyDeviceToDevice);
                const int n_rot = l.rot ? (l.swa ? c.rot_swa : c.rot_full) : 0;   // (0: a NoPE layer)
                const double base = l.swa ? c.base_swa : c.base_full;
                const float* fac = l.swa ? nullptr : rope_freqs;
                const int* dp = gmode ? d_pos : nullptr;   // (a graph's pass: its position on the device)
                const int p0 = gmode ? 0 : pos0;
                const int sub = l.swa && l.slots < max_ctx ? l.slots - c.window : T;
                const bool qkv_fused = rope_tab && dev_pass && T <= sub && (n_rot / 2) <= 256;
                if (qkv_fused) {   // (norms, rope and the KV cache's rows in one launch)
                    strata::kernels::pdl::launch(k_qkv_post, dim3(Hq + 2 * Hk, T), dim3(TB), 0, s, q, kk, vv, l.q_norm, l.k_norm, Hq, Hk, D, c.eps,
                                                                    rope_tab + (l.swa ? 0 : (size_t) cpu_max_t * 256),
                                                                    n_rot, l.Kc, l.Vc, p0, l.slots, dp, l.norms,
                                                                    l.neox, l.qscale);
                } else {
                    if (l.norms & 1) rms(q, l.q_norm, q, D, T * Hq);
                    if (l.norms & 2) rms(kk, l.k_norm, kk, D, T * Hk);
                    if (l.norms & 4) rms(vv, nullptr, vv, D, T * Hk);
                    if (n_rot && !gmode && T >= mm_min) {
                        k_rope_heads<<<T, 128, 0, s>>>(q, kk, Hq, Hk, D, n_rot, pos0, rope_inv_of(l.swa, n_rot, base, fac),
                                                       l.neox);
                    } else if (n_rot) {
                        k_rope<<<dim3(Hq, T), 128, 0, s>>>(q, Hq, D, n_rot, p0, base, fac, dp, l.neox);
                        k_rope<<<dim3(Hk, T), 128, 0, s>>>(kk, Hk, D, n_rot, p0, base, fac, dp, l.neox);
                    }
                    // (the attention's kernels take scale 1, Gemma 4's: another model's scale goes into q)
                    if (l.qscale != 1.0f) k_scale<<<nblk(T * Hq * D), TB, 0, s>>>(q, l.qscale, T * Hq * D);
                }
                mark(6);
                // (a sliding layer's ring holds window + chunk positions: a bigger pass stores and attends chunk
                // tokens at a time)
                for (int t0 = 0; t0 < T; t0 += sub) {
                    const int n = std::min(sub, T - t0);
                    const float* qt = q + (size_t) t0 * Hq * D;
                    float* at = att + (size_t) t0 * Hq * D;
                    if (!qkv_fused) {
                        k_store<<<dim3(nblk(Hk * D), n), TB, 0, s>>>(kk + (size_t) t0 * Hk * D, l.Kc, Hk * D, p0 + t0, l.slots, dp);
                        k_store<<<dim3(nblk(Hk * D), n), TB, 0, s>>>(vv + (size_t) t0 * Hk * D, l.Vc, Hk * D, p0 + t0, l.slots, dp);
                    }
                    const bool tc = span_lo < 0 && attn_tc(qt, l, at, n, pos0 + t0);
                    if (tc && check_on() && (size_t) n * Hq * D * 2 <= chk_cap) {
                        // the old kernel on the same FP16-rounded queries: any difference past rounding is a bug
                        float* qr = chk_buf + (size_t) n * Hq * D;
                        const size_t nq = (size_t) n * Hq * D;
                        k_round_f16<<<(unsigned) ((nq + TB - 1) / TB), TB, 0, s>>>(qt, qr, nq);
                        k_attn<<<dim3(Hq, n), TB, (size_t) (TB / 32) * D * 4, s>>>(qr, l.Kc, l.Vc, chk_buf, Hq, Hk, D,
                                                                                   Hq / Hk, pos0 + t0,
                                                                                   l.swa ? c.window : 0, l.slots,
                                                                                   0x7fffffff, -1, -1, 1, nullptr,
                                                                                   nullptr, l.sinks);
                        check_cmp(at, chk_buf, nq, "attention (queries in FP16 both)", li, n, pos0 + t0, D);
                        k_attn<<<dim3(Hq, n), TB, (size_t) (TB / 32) * D * 4, s>>>(qt, l.Kc, l.Vc, chk_buf, Hq, Hk, D,
                                                                                   Hq / Hk, pos0 + t0,
                                                                                   l.swa ? c.window : 0, l.slots,
                                                                                   0x7fffffff, -1, -1, 1, nullptr,
                                                                                   nullptr, l.sinks);
                        check_cmp(at, chk_buf, nq, "attention (old kernel's FP32 queries)", li, n, pos0 + t0, D);
                    }
                    if (!tc) {
                        // a decode pass: a (head, token)'s keys split over blocks of at least 256 keys, so a long
                        // context fills the GPU (one block a head kept 16 of its SMs busy)
                        // (a graph's pass does not know its position: as many splits as the longest it may see)
                        const int keys = gmode ? (l.swa ? c.window + n : max_ctx)
                                               : (l.swa ? std::min(c.window, pos0 + t0 + n) : pos0 + t0 + n);
                        const int ns = n <= cpu_max_t && span_lo < 0
                                           ? std::max(1, std::min(kAttnSplits, (keys + 255) / 256)) : 1;
                        float* pt = ns > 1 ? attn_part : nullptr;
                        const bool split = n <= cpu_max_t && span_lo < 0 &&
                                           attn_split_d(D, qt, l.Kc, l.Vc, at, n, Hq, Hk, p0 + t0, l.swa ? c.window : 0,
                                                        l.slots, keys, dp, 0x7fffffff, l.sinks);
                        if (split) {
                        } else if (n <= cpu_max_t && span_lo < 0 && (D == 256 || D == 512)) {
                            if (D == 256)
                                k_attn_dec<256><<<dim3(Hq, n, ns), 128, 0, s>>>(qt, l.Kc, l.Vc, at, Hq, Hk, Hq / Hk,
                                                                               p0 + t0, l.swa ? c.window : 0, l.slots,
                                                                               ns, pt, dp, l.sinks);
                            else
                                k_attn_dec<512><<<dim3(Hq, n, ns), 128, 0, s>>>(qt, l.Kc, l.Vc, at, Hq, Hk, Hq / Hk,
                                                                               p0 + t0, l.swa ? c.window : 0, l.slots,
                                                                               ns, pt, dp, l.sinks);
                        } else {
                            k_attn<<<dim3(Hq, n, ns), TB, (size_t) (TB / 32) * D * 4, s>>>(
                                qt, l.Kc, l.Vc, at, Hq, Hk, D, Hq / Hk, p0 + t0, l.swa ? c.window : 0, l.slots,
                                0x7fffffff, span_lo, span_hi, ns, pt, dp, l.sinks);
                        }
                        if (ns > 1 && !split) strata::kernels::pdl::launch(k_attn_merge, dim3(Hq, n), dim3(TB), 0, s, attn_part, at, Hq, D, ns, l.sinks);
                        if (check_on() && !gmode && (size_t) n * Hq * D <= chk_cap) {
                            // (MANTISSA_G4_CHECK: a decode pass's attention against k_attn in one block a head, the
                            // reference the prompt's kernels are checked with too)
                            k_attn<<<dim3(Hq, n), TB, (size_t) (TB / 32) * D * 4, s>>>(
                                qt, l.Kc, l.Vc, chk_buf, Hq, Hk, D, Hq / Hk, p0 + t0, l.swa ? c.window : 0, l.slots,
                                0x7fffffff, span_lo, span_hi, 1, nullptr, dp, l.sinks);
                            check_cmp(at, chk_buf, (size_t) n * Hq * D, "attention (decode kernels)", li, n, pos0 + t0, ns);
                        }
                    }
                }
                mark(7);
                mv(l.o, att, o, T);
            }
            if (c.gemma) {
                if (fuse_norms)
                    strata::kernels::pdl::launch(k_g4_mid, dim3(T), dim3(TB), 0, s, h, o, l.post_attn, a, l.ffn_norm, y, l.router_scale,
                                               1.0f / std::sqrt((float) E), rt, l.pre_ffw2, z, E, c.eps);
                else
                    strata::kernels::pdl::launch(k_add_rms, dim3(T), dim3(TB), 0, s, h, o, l.post_attn, a, E, c.eps, nullptr);
            } else if (plain) {   // (the feed-forward's normed input too: a dense layer's y, a routed one's z)
                strata::kernels::pdl::launch(k_plain_mid, dim3(T), dim3(TB), 0, s, h, o, a, l.ffn_norm, l.dense ? y : z, E, c.eps);
            } else {
                strata::kernels::pdl::launch(k_add, dim3(nblk(T * E)), dim3(TB), 0, s, h, o, a, T * E);
            }
            mark(0);
            chk_what = "dense MLP";
            auto dense_mlp = [&] {   // Gemma 4's dense MLP, beside the experts on the same input
                if (!fuse_norms) rms(a, l.ffn_norm, y, E, T);
                mv_same({{&l.gate, g1}, {&l.up, u1}}, y, T);
                strata::kernels::pdl::launch(k_gelu_mul, dim3(nblk(T * l.gate.n_out)), dim3(TB), 0, s, g1, u1, m1, T * l.gate.n_out);
                mv(l.down, m1, mlp, T);
                if (!fuse_norms) rms(mlp, l.post_ffw1, mlp, E, T);
            };
            // a dev pass rings the CPU lane first and runs the dense MLP while it works
            const bool mlp_late = c.gemma && dev_pass && !l.dense;
            if (c.gemma && !mlp_late) dense_mlp();
            mark(1);
            if (l.dense) {   // a dense SwiGLU layer: h = a + down(silu(gate y) * up y), y = rms(a) * ffn_norm
                if (!plain) rms(a, l.ffn_norm, y, E, T);
                mv_same({{&l.gate, g1}, {&l.up, u1}}, y, T);
                strata::kernels::pdl::launch(k_silu_mul, dim3(nblk(T * l.gate.n_out)), dim3(TB), 0, s, g1, u1, m1, T * l.gate.n_out);
                mv(l.down, m1, mlp, T);
                if (plain) {
                    strata::kernels::pdl::launch(k_plain_end, dim3(T), dim3(TB), 0, s, a, mlp, nullptr, h, E, c.eps, wn, x);
                    if (wn) x_ready = x;
                } else {
                    strata::kernels::pdl::launch(k_add, dim3(nblk(T * E)), dim3(TB), 0, s, a, mlp, h, T * E);
                }
                mark(3);
                if (!dump_dir.empty()) dump_vec(dump_out[li], h, T * E);
                continue;
            }
            // the router: softmax over its logits, the top n_used renormalized (norm_topk) - on the host.  Gemma 4's
            // reads rms(a) / sqrt(n_embd) * scale; a plain MoE's the FFN's normed input, which is the experts' too
            chk_what = "router";
            if (c.gemma && !fuse_norms) rms(a, l.router_scale, rt, E, T, 1.0f / std::sqrt((float) E));
            else if (!fuse_norms && !plain) rms(a, l.ffn_norm, rt, E, T);
            if (dev_pass) dev_router(li, T, plain ? z : rt);
            else mv(l.router, rt, rl, T);
            chk_what = "experts";
            if (!c.gemma && !plain) pass_copy(z, rt, (size_t) T * E * 4, cudaMemcpyDeviceToDevice);   // (the experts')
            if (c.gemma && !fuse_norms) rms(a, l.pre_ffw2, z, E, T);
            // the shared experts (a plain MoE's), on the experts' input: in a dev pass while the CPU computes its experts
            auto shared_experts = [&] {
                mv_same({{&l.shg, g1}, {&l.shu, u1}}, z, T);
                strata::kernels::pdl::launch(k_silu_mul, dim3(nblk(T * l.shg.n_out)), dim3(TB), 0, s, g1, u1, m1, T * l.shg.n_out);
                mv(l.shd, m1, mlp, T);
            };
            const bool shared_early = !c.gemma && dev_pass && l.shg.p;
            if (dev_pass) {
                dev_experts(li, T, moe, mlp_late       ? std::function<void()>(dense_mlp)
                                        : shared_early ? std::function<void()>(shared_experts)
                                                       : std::function<void()>());
            } else {
                const bool lane = pool && lane_on && n_slots > 0 && l.cpu_ok &&
                                  (T <= cpu_max_t || (lane_prompt > 0 && T <= lane_rows && !big));
                CK(cudaMemcpyAsync(h_rl, rl, (size_t) T * c.n_expert * 4, cudaMemcpyDeviceToHost, s));
                if (lane) CK(cudaMemcpyAsync(h_z, z, (size_t) T * E * 4, cudaMemcpyDeviceToHost, s));
                CK(cudaStreamSynchronize(s));
                if (trace && li == 0) trace_buf.assign((size_t) c.n_layers * T * c.n_used, 0);
                pick_e.resize((size_t) T * c.n_used);
                pick_w.resize((size_t) T * c.n_used);
                // tokens t0 .. t1 - 1's picks (each token's from its own row: any split gives the same)
                auto pick = [&](int t0, int t1) {
                std::vector<int> idx(c.n_expert);
                std::vector<double> sg, key;
                for (int t = t0; t < t1; ++t) {
                    int32_t* pe = pick_e.data() + (size_t) t * c.n_used;
                    float* pw = pick_w.data() + (size_t) t * c.n_used;
                    const float* r = h_rl + (size_t) t * c.n_expert;
                    for (int e = 0; e < c.n_expert; ++e) idx[e] = e;
                    if (c.sigmoid) {   // DeepSeek V3 / GLM: sigmoid scores, picked with the bias, weighted without it
                        sg.resize(c.n_expert);
                        key.resize(c.n_expert);
                        for (int e = 0; e < c.n_expert; ++e) {
                            sg[e] = 1.0 / (1.0 + std::exp(-(double) r[e]));
                            key[e] = sg[e] + (l.exp_bias.empty() ? 0.0 : (double) l.exp_bias[e]);
                        }
                        if (c.n_group > 1) {   // only the n_group_used groups whose two best keys sum highest
                            const int gsz = c.n_expert / c.n_group;
                            std::vector<double> gs(c.n_group);
                            std::vector<int> gi(c.n_group);
                            for (int gq = 0; gq < c.n_group; ++gq) {
                                double b0 = -INFINITY, b1 = -INFINITY;
                                for (int q = 0; q < gsz; ++q) {
                                    const double v = key[(size_t) gq * gsz + q];
                                    if (v > b0) { b1 = b0; b0 = v; } else if (v > b1) { b1 = v; }
                                }
                                gs[gq] = b0 + b1;
                                gi[gq] = gq;
                            }
                            std::partial_sort(gi.begin(), gi.begin() + c.n_group_used, gi.end(), [&](int i, int j) {
                                return gs[i] > gs[j] || (gs[i] == gs[j] && i < j);
                            });
                            std::vector<char> keep(c.n_group, 0);
                            for (int u = 0; u < c.n_group_used; ++u) keep[gi[u]] = 1;
                            for (int e = 0; e < c.n_expert; ++e)
                                if (!keep[e / gsz]) key[e] = -INFINITY;
                        }
                        // (the top n_used as a stable sort would order them: ties by index)
                        std::partial_sort(idx.begin(), idx.begin() + c.n_used, idx.end(),
                                          [&](int i, int j) { return key[i] > key[j] || (key[i] == key[j] && i < j); });
                        double sum = 0;
                        for (int j = 0; j < c.n_used; ++j) sum += sg[idx[j]];
                        sum = c.norm_topk ? std::max(sum, 6.103515625e-5) : 1.0;   // (llama.cpp's clamp)
                        for (int j = 0; j < c.n_used; ++j) {
                            pe[j] = idx[j];
                            pw[j] = (float) (sg[idx[j]] / sum * c.w_scale);
                        }
                        if (trace)
                            for (int j = 0; j < c.n_used; ++j) trace_buf[((size_t) li * T + t) * c.n_used + j] = (uint8_t) idx[j];
                        continue;
                    }
                    std::partial_sort(idx.begin(), idx.begin() + c.n_used, idx.end(),
                                      [&](int i, int j) { return r[i] > r[j] || (r[i] == r[j] && i < j); });
                    // (softmax over all, renormalized over the picks: the full softmax's denominator cancels)
                    double sum = 0, pr[64];
                    for (int j = 0; j < c.n_used; ++j) sum += (pr[j] = std::exp((double) r[idx[j]] - (double) r[idx[0]]));
                    if (!c.norm_topk) {   // (the full softmax's weights: its denominator over every expert)
                        sum = 0;
                        for (int e = 0; e < c.n_expert; ++e) sum += std::exp((double) r[e] - (double) r[idx[0]]);
                    }
                    for (int j = 0; j < c.n_used; ++j) {
                        pe[j] = idx[j];
                        pw[j] = (float) (pr[j] / sum * l.down_scale[idx[j]] * c.w_scale);
                    }
                    if (trace)
                        for (int j = 0; j < c.n_used; ++j) trace_buf[((size_t) li * T + t) * c.n_used + j] = (uint8_t) idx[j];
                }
                };
                // a prompt's on the CPU lane's threads, 32 tokens an item: on one thread 4,096 tokens x 128 experts
                // took 7.6 ms a layer with the GPU waiting
                constexpr int kPick = 32;
                if (pool && T > 2 * kPick)
                    pool->run((T + kPick - 1) / kPick, [&](int i) { pick(i * kPick, std::min(T, (i + 1) * kPick)); });
                else
                    pick(0, T);
                if (trace && li == l_to - 1) {
                    const int32_t hdr[2] = {pos0, T};
                    std::fwrite(hdr, 4, 2, trace);
                    std::fwrite(trace_buf.data(), 1, trace_buf.size(), trace);
                    std::fflush(trace);
                }
                // the experts' token lists, in expert order (ref/gemma4.py sums the experts in that order), to the device
                std::vector<int> off(c.n_expert + 1, 0);
                for (const int32_t e : pick_e) ++off[e + 1];
                for (int e = 0; e < c.n_expert; ++e) off[e + 1] += off[e];
                {
                    std::vector<int> at(off.begin(), off.end() - 1);
                    for (size_t i = 0; i < pick_e.size(); ++i) {   // (tokens in order within an expert)
                        const int n = at[pick_e[i]]++;
                        h_rows[n] = (int) (i / (size_t) c.n_used);
                        h_wts[n] = pick_w[i];
                    }
                }
                h2d_kernel(d_rows, h_rows_d, (size_t) off[c.n_expert] * 4);
                h2d_kernel(d_wts, h_wts_d, (size_t) off[c.n_expert] * 4);
                mark(2);
                k_zero<<<nblk(T * E), TB, 0, s>>>(moe, T * E);
                std::vector<CpuJob> cpu_jobs;
                std::vector<int> to_admit;
                const int ffe = (int) (l.gu_bytes / strata::ggml_row_bytes(l.gu_type, E) / 2);
                // which missing experts the lane computes: all of them in a short pass, in a prompt's the ones with
                // the fewest tokens while the lane's time stays under the copies' (the rest copied, as without it)
                std::vector<char> on_cpu(lane ? c.n_expert : 0, 0);
                if (lane) {
                    std::vector<int> ms;
                    for (int e = 0; e < c.n_expert; ++e)
                        if (off[e + 1] > off[e] && !cached(li, e)) ms.push_back(e);
                    if (T <= cpu_max_t) {
                        for (int e : ms) on_cpu[e] = 1;
                    } else {
                        std::stable_sort(ms.begin(), ms.end(), [&](int a2, int b2) {
                            return off[a2 + 1] - off[a2] < off[b2 + 1] - off[b2];
                        });
                        const double t_copy = (double) (l.gu_bytes + l.dn_bytes) / ((pcie_gbs > 0 ? pcie_gbs : 12.0) * 1e9);
                        // (before a measurement: an expert's bytes read at 10 GB/s a job, the lane's threads together)
                        const double t_job = lane_job_s > 0 ? lane_job_s : (double) (l.gu_bytes + l.dn_bytes) / 10e9;
                        double cpu_t = 0, copy_left = t_copy * (double) ms.size();
                        for (int e : ms) {
                            const int n = off[e + 1] - off[e];
                            if (n > lane_prompt || cpu_t + n * t_job > copy_left - t_copy) break;
                            cpu_t += n * t_job;
                            copy_left -= t_copy;
                            on_cpu[e] = 1;
                        }
                    }
                }
                // the order the GPU takes them in: with overlap, the cached ones first (touched now, so no copy below
                // takes their slot), and the copies of the others queued at once on the copy stream behind them
                std::vector<int> order;
                ++epoch;
                for (int e = 0; e < c.n_expert; ++e) {
                    const int n = off[e + 1] - off[e];
                    if (n == 0) continue;
                    if (T > cpu_max_t) count_prompt(li * c.n_expert + e, n, T);
                    else count_use(li * c.n_expert + e);
                }
                // a big pass uses nearly every expert of a layer: the next layer's, all of them, copied behind this
                // layer's (this layer's are touched now, so none of these copies takes their slots) and behind what the
                // compute stream had before this layer's experts (ev_next: the last readers of the slots taken)
                bool next_later = false;
                auto prefetch_next = [&] {
                    std::vector<int> next;
                    for (int e = 0; e < c.n_expert; ++e) {
                        const int key = (li + 1) * c.n_expert + e;
                        if (!where.count(key)) next.push_back(key);
                        else if (!touched.empty()) touched[key] = epoch;
                    }
                    if (grouping && !score.empty())   // (as the misses: the likely busiest first)
                        std::stable_sort(next.begin(), next.end(), [&](int a2, int b2) { return score[a2] > score[b2]; });
                    for (int key : next) {
                        admit(li + 1, key % c.n_expert, ev_next);
                        --admitted;
                    }
                    if (!next.empty()) copies_go();
                };
                if (overlap && n_slots > 0) {
                    std::vector<int> miss;
                    for (int e = 0; e < c.n_expert; ++e) {
                        if (off[e + 1] == off[e]) continue;
                        // (the lane's are never cached: sorted out below)
                        if (lookup(li * c.n_expert + e) >= 0 || (on_cpu.size() && on_cpu[e])) order.push_back(e);
                        else miss.push_back(e);
                    }
                    if (!miss.empty()) {
                        if (grouping)   // (the busiest first: groups in the copies' order are of experts alike)
                            std::stable_sort(miss.begin(), miss.end(), [&](int a2, int b2) {
                                return off[a2 + 1] - off[a2] > off[b2 + 1] - off[b2];
                            });
                        CK(cudaEventRecord(ev_now, s));
                        for (int e : miss) {
                            admit(li, e, ev_now);
                            --admitted;                   // (a miss, not the lane's admission)
                            ++misses;
                            --hits;                       // (expert_ptrs counts it as a hit below)
                        }
                        if (T > cpu_max_t) copies_go();
                    }
                    order.insert(order.end(), miss.begin(), miss.end());
                    if (big && li + 1 < l_to && !L[li + 1].dense) {
                        // (in groups, after this layer's launches: queueing 130 copies took the host 5 ms a layer, and
                        // the GPU waited for them)
                        CK(cudaEventRecord(ev_next, s));
                        next_later = grouping && l.grp_stride > 0;
                        if (!next_later) prefetch_next();
                    }
                } else {
                    for (int e = 0; e < c.n_expert; ++e) order.push_back(e);
                }
                if (grouping && l.grp_stride > 0) {
                    // the experts in the cache now, then the ones whose copy is on its way, in the copies' order
                    std::vector<int> es, rest;
                    std::vector<std::pair<long long, int>> flying;
                    for (const int e : order) {
                        if (off[e + 1] == off[e]) continue;
                        if (on_cpu.size() && on_cpu[e]) { rest.push_back(e); continue; }
                        const auto it = where.find(li * c.n_expert + e);
                        if (it == where.end()) { flying.push_back({LLONG_MAX, e}); continue; }
                        const int sl = it->second.first;
                        if (slot_pending[sl] && cudaEventQuery(slot_ev[sl]) != cudaSuccess) flying.push_back({slot_nth[sl], e});
                        else es.push_back(e);
                    }
                    const int n_here = (int) es.size();
                    std::stable_sort(flying.begin(), flying.end(), [](auto& a2, auto& b2) { return a2.first < b2.first; });
                    for (const auto& f2 : flying) es.push_back(f2.second);
                    group_experts(li, std::move(es), n_here, off, T);
                    order = std::move(rest);
                    if (next_later) prefetch_next();
                }
                for (int e : order) {
                    const int n = off[e + 1] - off[e];
                    if (n == 0) continue;
                    if (on_cpu.size() && on_cpu[e]) {   // the CPU's
                        for (int i = off[e]; i < off[e + 1]; ++i) cpu_jobs.push_back({e, h_rows[i], h_wts[i]});
                        if ((int) to_admit.size() < admit_per_layer) to_admit.push_back(e);
                        continue;
                    }
                    const uint8_t *gp, *dp;
                    expert_ptrs(li, e, gp, dp);
                    const float* zin = z;
                    if (T > 1) {
                        k_gather<<<dim3(nblk(E), n), TB, 0, s>>>(z, d_rows + off[e], zg, E);
                        zin = zg;
                    }
                    if (mm_experts) {
                        mv_raw(gp, l.gu_type, E, 2 * ffe, zin, gu, n);
                        k_gelu_mul_fused<<<dim3(nblk(ffe), n), TB, 0, s>>>(gu, act, ffe, c.silu ? 1 : 0);
                        mv_raw(dp, l.dn_type, ffe, E, act, eo, n);
                    } else {
                        mv_vec(gp, l.gu_type, E, 2 * ffe, zin, gu, n);
                        k_gelu_mul_fused<<<dim3(nblk(ffe), n), TB, 0, s>>>(gu, act, ffe, c.silu ? 1 : 0);
                        mv_vec(dp, l.dn_type, ffe, E, act, eo, n);
                    }
                    k_scatter_add<<<dim3(nblk(E), n), TB, 0, s>>>(eo, d_rows + off[e], d_wts + off[e], moe, E);
                }
                if (!cpu_jobs.empty()) {
                    // the GPU has the cached experts; the copies of a few of the others start after them
                    if (!to_admit.empty()) {
                        CK(cudaEventRecord(ev_now, s));
                        for (int e : to_admit) admit(li, e, ev_now);
                    }
                    // (h_moe is free: the router's readback above waited for everything before it, the last upload too)
                    const double t_lane = now_s();
                    cpu_experts_run(li, cpu_jobs, T);
                    if (T > cpu_max_t) {   // (a prompt's: the lane's time a job, for the next split)
                        const double per = (now_s() - t_lane) / (double) cpu_jobs.size();
                        lane_job_s = lane_job_s > 0 ? 0.8 * lane_job_s + 0.2 * per : per;
                        lane_prompt_jobs += (long) cpu_jobs.size();
                    }
                    CK(cudaMemcpyAsync(d_moe_cpu, h_moe, (size_t) T * E * 4, cudaMemcpyHostToDevice, s));
                    strata::kernels::pdl::launch(k_add, dim3(nblk(T * E)), dim3(TB), 0, s, moe, d_moe_cpu, moe, T * E);
                }
            }
            mark(3);
            if (c.gemma && fuse_norms) {
                strata::kernels::pdl::launch(k_g4_end, dim3(T), dim3(TB), 0, s, mlp, moe, a, l.post_ffw1, l.post_ffw2, l.post_ffw, f, h, E, c.eps, l.out_scale, wn, x);
                if (wn) x_ready = x;
            } else if (plain) {
                if (l.shg.p && !shared_early) shared_experts();
                strata::kernels::pdl::launch(k_plain_end, dim3(T), dim3(TB), 0, s, a, moe, l.shg.p ? mlp : nullptr, h, E, c.eps, wn, x);
                if (wn) x_ready = x;
            } else if (c.gemma) {
                rms(moe, l.post_ffw2, moe, E, T);
                strata::kernels::pdl::launch(k_add, dim3(nblk(T * E)), dim3(TB), 0, s, mlp, moe, f, T * E);
                strata::kernels::pdl::launch(k_add_rms, dim3(T), dim3(TB), 0, s, a, f, l.post_ffw, h, E, c.eps, l.out_scale);
            } else {
                if (l.shg.p) {   // the shared experts, on the experts' input
                    if (!shared_early) shared_experts();
                    strata::kernels::pdl::launch(k_add, dim3(nblk(T * E)), dim3(TB), 0, s, moe, mlp, moe, T * E);
                }
                strata::kernels::pdl::launch(k_add, dim3(nblk(T * E)), dim3(TB), 0, s, a, moe, h, T * E);
            }
            if (!dump_dir.empty()) dump_vec(dump_out[li], h, T * E);
        }
        };
        auto body = [&]() {
        if (nx_mode == 1) {   // (an MTP guess: its input from the token's embedding and bb)
            h2d_small(a, h_embd, T <= cpu_max_t ? h_embd_d : nullptr, (size_t) T * E * 4);
            nx_input(a, bb, T);
        } else {
        h2d_small(h, h_embd, T <= cpu_max_t ? h_embd_d : nullptr, (size_t) T * E * 4);
        if (gmode) h2d_small(d_pos, h_pos, h_pos_d, 4);
        }
        if (mla_tab && dev_pass && chain_on)
            strata::blocks::mla_angles(*mla_at, mla_tab, T, gmode ? 0 : pos0, gmode ? d_pos : nullptr, s);
        if (rope_tab && dev_pass) {   // (the pass's rope angles, a table for each kind of layer: k_qkv_post's)
            const int* dp = gmode ? d_pos : nullptr;
            const int p0 = gmode ? 0 : pos0;
            if (c.rot_swa > 0)
                k_rope_table<<<T, 128, 0, s>>>(rope_tab, T, c.rot_swa, p0, c.base_swa, nullptr, dp);
            if (c.rot_full > 0)
                k_rope_table<<<T, 128, 0, s>>>(rope_tab + (size_t) cpu_max_t * 256, T, c.rot_full, p0, c.base_full,
                                               rope_freqs, dp);
        }
        layers(nx_mode == 1 ? n_trunk : 0, nx_mode == 1 ? n_trunk + 1 : n_trunk, T, pos0, dev_pass);
        if (dev_pass)   // (the choices, for dev_learn before the next pass)
            pass_copy(h_log, d_log, (size_t) c.n_layers * dev_cap * 4, cudaMemcpyDeviceToHost);
        mark(4);
        chk_what = "head";
        chk_layer = -1;
        if (want_logits) {
            const float* hin = h + (size_t) (T - rows) * E;
            rms(hin, nx_mode == 1 ? nx_onorm : out_norm, x, E, rows);
            head_mv(nx_mode == 1 ? nx_head : head, x, logits, rows, !lite_now, nx_mode == 1);
            if (nx_mode == 1)   // (the next guess starts from this one's state: after the head's norm, as llama.cpp)
                CK(cudaMemcpyAsync(bb, x, (size_t) E * 4, cudaMemcpyDeviceToDevice, s));
            if (c.softcap > 0) k_softcap<<<nblk(rows * c.n_vocab), TB, 0, s>>>(logits, c.softcap, rows * c.n_vocab);
            if (lite_now && lite == 1) {   // (greedy: each row's best on the GPU, its index the only copy back)
                best_tokens(logits, rows, d_amax, nx_mode == 1 ? d_aprob : nullptr, 0.0f);
                pass_copy(h_amax, d_amax, (size_t) rows * 4, cudaMemcpyDeviceToHost);
                if (nx_mode == 1)   // (a guess: its chance too, for --mtp-min-p)
                    CK(cudaMemcpyAsync(h_aprob, d_aprob, (size_t) rows * 4, cudaMemcpyDeviceToHost, s));
            } else if (lite_now) {   // (sampled: each row's best kTopK, unordered)
                k_topk<<<rows, 1024, 0, s>>>(logits, c.n_vocab, kTopK, d_topv, d_topi);
                pass_copy(h_topv, d_topv, (size_t) rows * kTopK * 4, cudaMemcpyDeviceToHost);
                pass_copy(h_topi, d_topi, (size_t) rows * kTopK * 4, cudaMemcpyDeviceToHost);
            } else {
                pass_copy(h_logits, logits, (size_t) rows * c.n_vocab * 4, cudaMemcpyDeviceToHost);
                if (topk_check && rows <= logit_rows) {   // (MANTISSA_G4_TOPK_CHECK: k_topk beside, compared below)
                    k_topk<<<rows, 1024, 0, s>>>(logits, c.n_vocab, kTopK, d_topv, d_topi);
                    pass_copy(h_topv, d_topv, (size_t) rows * kTopK * 4, cudaMemcpyDeviceToHost);
                    pass_copy(h_topi, d_topi, (size_t) rows * kTopK * 4, cudaMemcpyDeviceToHost);
                }
            }
        }
        };
        if (graph) {
            *h_pos = pos0;
            const long long gkey = (chain_on ? 1ll << 32 : 0) + T * 16 + (lite_now ? 4 * lite : 0) + (want_logits ? 2 : 0) + (all_logits ? 1 : 0) +
                             ((split_on(T) ? split_now : 0) + 101 * ahead_now + 1717 * kern_now) * 4096 + (head.tiles ? 1 << 28 : 0) + (join_on ? 1 << 27 : 0) + (pdl_on ? 1 << 26 : 0);   // (a request may change these two)
            auto it = gexec.find(gkey);
            if (it == gexec.end()) {
                cudaGraph_t gr = nullptr;
                cudaGraphExec_t ex = nullptr;
                CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
                gmode = true;
                body();
                gmode = false;
                CK(cudaStreamEndCapture(s, &gr));
                CK(cudaGraphInstantiate(&ex, gr, 0));
                CK(cudaGraphDestroy(gr));
                it = gexec.emplace(gkey, ex).first;
            }
            CK(cudaGraphLaunch(it->second, s));
            admit_queue();
        } else {
            admit_queue();
            body();
        }
        if (dev_pass) dev_host_s += now_s() - t_host;
        // the MTP block's own KV cache follows the model's: its rows for this pass's positions, from the tokens and the
        // final hidden states (before big_end: a big pass's rows live in the experts' lent slots)
        if (nx && nx_mode == 0) nx_catch_up(T, pos0, layers);
        if (dev_pass) log_T = T;
        if (want_logits) {
            last_lite = lite_now ? lite : 0;
            card_done();
            if (topk_check && !lite_now && rows <= logit_rows)
                for (int r = 0; r < rows; ++r) {   // the GPU's 64 against the host's: the same values (ties aside)
                    const float* lr = h_logits + (size_t) r * c.n_vocab;
                    std::vector<float> hv(lr, lr + c.n_vocab);
                    std::partial_sort(hv.begin(), hv.begin() + kTopK, hv.end(), std::greater<float>());
                    std::vector<float> gv(kTopK);
                    bool ids_ok = true;
                    for (int i = 0; i < kTopK; ++i) {
                        gv[i] = h_topv[(size_t) r * kTopK + i];
                        const int id = h_topi[(size_t) r * kTopK + i];
                        ids_ok &= id >= 0 && id < c.n_vocab && lr[id] == gv[i];
                    }
                    std::sort(gv.begin(), gv.end(), std::greater<float>());
                    ++topk_n;
                    if (!ids_ok || gv != std::vector<float>(hv.begin(), hv.begin() + kTopK)) ++topk_bad;
                }
            if (!dump_dir.empty()) dump_logits.insert(dump_logits.end(), h_logits, h_logits + (size_t) rows * c.n_vocab);
            last_row = rows - 1;
        }
        mark(5);
        if (big_pass) big_end(T, want_logits);
        if (group_pass) group_end();
        if (T > cpu_max_t && want_logits && !all_logits) settle();
        CK(cudaGetLastError());
    }

    // ---- the MTP drafter (--mtp FILE: Gemma 4's "assistant", gemma4-assistant) -------------------------------------
    // Four small layers (n_embd 1024) that guess the next tokens from the last token and the target's last hidden state
    // (after its final norm): the input is [the target's embedding of the token * sqrt(n_embd), that hidden state]
    // through pre_projection; each layer's attention has queries only and reads the target's KV cache - a sliding
    // layer the target's last sliding layer's, the full one the target's last full layer's - up to the last position
    // the target has run; post_projection gives the hidden state the next guess starts from; the head is its own
    // token_embd (tied, n_embd 1024).  Greedy guesses; the target checks them all in one pass (verify below).
    struct MtpLayer {
        DW q, o, gate, up, down;
        const float *attn_norm = nullptr, *q_norm = nullptr, *post_attn = nullptr, *ffn_norm = nullptr,
                    *post_ffw = nullptr, *out_scale = nullptr;
        bool swa = false;
        int D = 0, Hk = 0, src = -1;      // src: the target layer whose KV cache it reads
    };
    std::unique_ptr<Gguf> mg;
    std::vector<MtpLayer> ML;
    DW m_pre, m_post, m_head;
    const float *m_out_norm = nullptr, *m_rope_freqs = nullptr;
    int mE = 0, m_rot_full = 0, m_rot_swa = 0, m_window = 0;
    double m_base_full = 0, m_base_swa = 0;
    float *m_in = nullptr, *m_x = nullptr, *m_y = nullptr, *m_q = nullptr, *m_att = nullptr, *m_o = nullptr,
          *m_a = nullptr, *m_g = nullptr, *m_u = nullptr, *m_m = nullptr, *m_f = nullptr, *m_logits = nullptr;
    float* bb = nullptr;                 // the hidden state (n_embd of the target) the next guess starts from
    int* d_tok = nullptr;
    int* h_tok = nullptr;
    float *d_p = nullptr, *h_p = nullptr;   // each guess's probability under the drafter
    float m_min_p = 0.0f;                   // --mtp-min-p
    bool m_log = false;                     // MANTISSA_G4_MTP_LOG: a line a round on stderr
    // whether guess i, whose chance is p, ends the round before it (the first never does: a pass verifies one token
    // anyway).  Held against the product of the round's chances instead, 812 rounds of Gemma 4 gained 1% at best
    float m_ps[16] = {};                    // (each guess's chance in the last draft)
    bool guess_ends(int i, float p) {
        if (i < 16) m_ps[i] = p;
        return i > 0 && p < m_min_p;
    }
    long m_rounds = 0, m_drafted = 0, m_accepted = 0;
    long s_rounds = 0, s_drafted = 0, s_accepted = 0;   // (the suffix drafter's: passes with guesses, guesses, kept)
    double m_time = 0;
    // MANTISSA_G4_MTP_PROF=1: a guess's GPU time, and its head's (the last norm, the head and the argmax), summed
    bool m_prof = false;
    cudaEvent_t m_pev[3 * 16] = {};
    double m_prof_all = 0, m_prof_head = 0;
    long m_prof_n = 0;

    void load_mtp(const std::string& path) {
        mg = std::make_unique<Gguf>(path);
        const strata::MetaValue* arch = mg->get("general.architecture");
        if (!arch || arch->s != "gemma4-assistant") die(path + ": not a Gemma 4 MTP assistant (gemma4-assistant)");
        const std::string A = "gemma4-assistant.";
        mE = meta_i(*mg, A + "embedding_length");
        if (meta_i(*mg, A + "embedding_length_out") != c.n_embd) die(path + ": made for a target " +
                                                                     std::to_string(meta_i(*mg, A + "embedding_length_out")) + " wide");
        const int nl = meta_i(*mg, A + "block_count");
        m_window = meta_i(*mg, A + "attention.sliding_window");
        m_rot_full = meta_i(*mg, A + "rope.dimension_count");
        m_rot_swa = meta_i(*mg, A + "rope.dimension_count_swa");
        m_base_full = meta_f(*mg, A + "rope.freq_base");
        m_base_swa = meta_f(*mg, A + "rope.freq_base_swa");
        const int hfull = meta_i(*mg, A + "attention.key_length"), hswa = meta_i(*mg, A + "attention.key_length_swa");
        std::vector<bool> pat;
        {
            strata::MetaValue v;
            if (!mg->get_full(A + "attention.sliding_window_pattern", v)) die(path + ": no sliding_window_pattern");
            for (auto& it : v.items) pat.push_back(it.num() != 0);
            if ((int) pat.size() != nl) die(path + ": sliding_window_pattern of the wrong length");
        }
        int last_swa = -1, last_full = -1;
        for (int i = 0; i < c.n_layers; ++i) (c.swa[i] ? last_swa : last_full) = i;
        std::swap(g, mg);                  // (upload_w / upload_f32 read `g`)
        const strata::TensorInfo* rf = g->find("rope_freqs.weight");
        if (rf) m_rope_freqs = upload_f32("rope_freqs.weight");
        m_pre = upload_w("nextn.pre_projection.weight");
        m_post = upload_w("nextn.post_projection.weight");
        // the drafter's head as Q4_0 (its guesses only; the answer is the same): on the RTX 5070 Laptop 0.65 ms a guess
        // instead of 1.03, the same 108 of 155 guesses kept
        m_head = upload_q4_0("token_embd.weight");
        if (const char* v = std::getenv("MANTISSA_G4_MTP_PROF")) m_prof = std::atoi(v) != 0;
        if (const char* v = std::getenv("MANTISSA_G4_MTP_LOG")) m_log = std::atoi(v) != 0;
        if (m_prof)
            for (auto& ev : m_pev) CK(cudaEventCreate(&ev));
        m_out_norm = upload_f32("output_norm.weight", mE);
        if (m_pre.n_in != 2 * c.n_embd || m_pre.n_out != mE || m_post.n_in != mE || m_post.n_out != c.n_embd ||
            m_head.n_in != mE || m_head.n_out != c.n_vocab)
            die(path + ": projections or head of the wrong shape for this target");
        ML.resize(nl);
        int ffmax = 0, qmax = 0;
        for (int i = 0; i < nl; ++i) {
            MtpLayer& l = ML[i];
            const std::string p = "blk." + std::to_string(i) + ".";
            l.swa = pat[i];
            l.D = l.swa ? hswa : hfull;
            l.src = l.swa ? last_swa : last_full;
            if (l.src < 0) die(path + ": the target has no layer of that kind");
            l.Hk = L[l.src].Hk;
            if (L[l.src].D != l.D) die(path + ": head size differs from the target layer it reads");
            l.q = upload_w(p + "attn_q.weight");
            l.o = upload_w(p + "attn_output.weight");
            l.gate = upload_w(p + "ffn_gate.weight");
            l.up = upload_w(p + "ffn_up.weight");
            l.down = upload_w(p + "ffn_down.weight");
            l.attn_norm = upload_f32(p + "attn_norm.weight", mE);
            l.q_norm = upload_f32(p + "attn_q_norm.weight", l.D);
            l.post_attn = upload_f32(p + "post_attention_norm.weight", mE);
            l.ffn_norm = upload_f32(p + "ffn_norm.weight", mE);
            l.post_ffw = upload_f32(p + "post_ffw_norm.weight", mE);
            l.out_scale = upload_f32(p + "layer_output_scale.weight", 1, false);
            if (l.q.n_out % l.D || (l.q.n_out / l.D) % l.Hk) die(p + ": query heads do not fit the target's KV heads");
            ffmax = std::max(ffmax, l.gate.n_out);
            qmax = std::max(qmax, l.q.n_out);
        }
        std::swap(g, mg);
        const std::pair<float**, int> bufs[] = {{&m_in, 2 * c.n_embd}, {&m_x, mE}, {&m_y, mE}, {&m_q, qmax},
                                                {&m_att, qmax}, {&m_o, mE}, {&m_a, mE}, {&m_g, ffmax}, {&m_u, ffmax},
                                                {&m_m, ffmax}, {&m_f, mE}, {&m_logits, c.n_vocab}, {&bb, c.n_embd}};
        for (auto& [b, w] : bufs) {
            CK(cudaMalloc(b, (size_t) w * 4));
            vram_weights += (size_t) w * 4;
        }
        CK(cudaMalloc(&d_tok, 64 * 4));
        CK(cudaHostAlloc(&h_tok, 64 * 4, 0));
        CK(cudaMalloc(&d_p, 64 * 4));
        CK(cudaHostAlloc(&h_p, 64 * 4, 0));
        std::fprintf(stderr, "gemma4: MTP drafter %s, %d layers, %d wide (reads the KV of target layers", path.c_str(),
                     nl, mE);
        for (auto& l : ML) std::fprintf(stderr, " %d", l.src);
        std::fprintf(stderr, ")\n");
    }

    // ---- the MTP drafter from the GGUF's own block (--mtp-nextn 1: DeepSeek V3's form, as llama.cpp's graph_mtp) ----
    // A guess at position p reads the token at p + 1 and the model's final hidden state at p (after its final norm):
    // [enorm(its embedding), hnorm(that state)] through eh_proj, then the block - a layer of the model's kinds, its
    // attention over its own KV cache - then shared_head_norm (else the model's output_norm) and shared_head_head (else
    // the model's head).  The next guess starts from that normed state.  Its KV cache is kept by a catch-up after every
    // pass of the model (nx_catch_up): the pass's positions, from its tokens and final states, so a guess sees the whole
    // conversation as the block was trained to.
    DW nx_eh_e, nx_eh_h, nx_head;
    const float *nx_enorm = nullptr, *nx_hnorm = nullptr, *nx_onorm = nullptr;
    int nx_mode = 0;                     // forward's: 1 = an MTP guess (one token, the block only)
    float* nx_keep = nullptr;            // the last pass's final hidden states (after the final norm), its last rows
    int nx_keep_cap = 0, nx_keep_p0 = 0, nx_keep_n = 0;
    long nx_caught = 0;                  // (rows the catch-up ran)
    bool mtp_on() const { return mg != nullptr || nx; }

    // eh_proj [2E -> E] as two halves, each E -> E in F16: the embedding's and the hidden state's
    void load_nextn() {
        const int E = c.n_embd;
        const std::string p = "blk." + std::to_string(n_trunk) + ".nextn.";
        const strata::TensorInfo* t = T(p + "eh_proj.weight");
        if (t->shape.size() != 2 || (int) t->shape[0] != 2 * E || (int) t->shape[1] != E)
            die(p + "eh_proj: not [2 * n_embd, n_embd]");
        const size_t rb = strata::ggml_row_bytes(t->type, t->shape[0]);
        std::vector<float> row(2 * E);
        std::vector<__half> he((size_t) E * E), hh((size_t) E * E);
        for (int r = 0; r < E; ++r) {
            if (!dequant_row((int) t->type, g->tensor_data(*t) + (size_t) r * rb, 2 * E, row.data()))
                die(p + "eh_proj: no dequantizer for " + t->type_name());
            for (int i = 0; i < E; ++i) {
                he[(size_t) r * E + i] = __float2half(row[i]);
                hh[(size_t) r * E + i] = __float2half(row[E + i]);
            }
        }
        for (auto [w, v] : {std::make_pair(&nx_eh_e, &he), std::make_pair(&nx_eh_h, &hh)}) {
            void* d = nullptr;
            CK(cudaMalloc(&d, v->size() * 2));
            CK(cudaMemcpy(d, v->data(), v->size() * 2, cudaMemcpyHostToDevice));
            vram_weights += v->size() * 2;
            w->p = d;
            w->type = 1;
            w->n_in = w->n_out = E;
        }
        nx_enorm = upload_f32(p + "enorm.weight", E);
        nx_hnorm = upload_f32(p + "hnorm.weight", E);
        nx_onorm = T(p + "shared_head_norm.weight", false) ? upload_f32(p + "shared_head_norm.weight", E) : out_norm;
        nx_head = T(p + "shared_head_head.weight", false) ? upload_w(p + "shared_head_head.weight") : head;
        if (nx_head.n_in != E || nx_head.n_out != c.n_vocab) die(p + "shared_head_head: not [n_embd, n_vocab]");
        nx_keep_cap = std::max(logit_rows, 1);
        CK(cudaMalloc(&nx_keep, (size_t) nx_keep_cap * E * 4));
        CK(cudaMalloc(&bb, (size_t) E * 4));
        vram_weights += (size_t) (nx_keep_cap + 1) * E * 4;
        if (nextn_file.empty()) std::fprintf(stderr, "gemma4: MTP from the GGUF's own block (layer %d)\n", n_trunk);
        else std::fprintf(stderr, "gemma4: MTP from %s (layer %d)\n", nextn_file.c_str(), n_trunk);
    }

    // the block's input for T rows: eh_proj([enorm(emb), hnorm(hrows)]) into h (x, o and emb's buffer are used)
    void nx_input(float* emb, const float* hrows, int Tn) {
        const int E = c.n_embd;
        rms(emb, nx_enorm, x, E, Tn);
        rms(hrows, nx_hnorm, o, E, Tn);
        mv(nx_eh_e, x, h, Tn);
        mv(nx_eh_h, o, emb, Tn);
        strata::kernels::pdl::launch(k_add, dim3(nblk(Tn * E)), dim3(TB), 0, s, h, emb, h, Tn * E);
    }

    // after a pass of the model over T tokens at pos0 (h its final rows, h_embd their embeddings): the block's rows at
    // positions pos0 - 1 .. pos0 + T - 2 - each the token after it and the state at it.  The state at pos0 - 1 is the
    // last pass's (nx_keep, the row of the token this pass follows: the guess the model kept); without it (the first
    // pass, a prompt that starts again elsewhere) the rows begin at pos0.
    template <class Layers>
    void nx_catch_up(int T, int pos0, Layers& layers) {
        const int E = c.n_embd;
        const size_t rb = (size_t) E * 4;
        rms(h, out_norm, x, E, T);   // (the final states, as the head reads them)
        const int r0 = pos0 - 1 - nx_keep_p0;
        const bool carry = pos0 > 0 && nx_keep_n > 0 && r0 >= 0 && r0 < nx_keep_n;
        if (carry) {
            CK(cudaMemcpyAsync(y, nx_keep + (size_t) r0 * E, rb, cudaMemcpyDeviceToDevice, s));
            if (T > 1) CK(cudaMemcpyAsync(y + E, x, (size_t) (T - 1) * rb, cudaMemcpyDeviceToDevice, s));
        } else if (T > 1) {
            CK(cudaMemcpyAsync(y, x, (size_t) (T - 1) * rb, cudaMemcpyDeviceToDevice, s));
        }
        const int kn = std::min(T, nx_keep_cap);
        CK(cudaMemcpyAsync(nx_keep, x + (size_t) (T - kn) * E, (size_t) kn * rb, cudaMemcpyDeviceToDevice, s));
        nx_keep_p0 = pos0 + T - kn;
        nx_keep_n = kn;
        const int Tc = carry ? T : T - 1, pc = carry ? pos0 - 1 : pos0;
        if (Tc <= 0) return;
        CK(cudaMemcpyAsync(a, h_embd + (carry ? 0 : E), (size_t) Tc * rb, cudaMemcpyHostToDevice, s));
        nx_input(a, y, Tc);
        layers(n_trunk, n_trunk + 1, Tc, pc, false);
        nx_caught += Tc;
    }

    // n greedy guesses after `tok`, the token at `pos`: the block at pos - 1, pos, ... from the state the last pass kept
    std::vector<int> nx_draft(int tok, int pos, int n) {
        const double t0 = now_s();
        std::vector<int> out;
        const int r = pos - 1 - nx_keep_p0;
        if (nx_keep_n <= 0 || r < 0 || r >= nx_keep_n || n < 1) return out;
        CK(cudaMemcpyAsync(bb, nx_keep + (size_t) r * c.n_embd, (size_t) c.n_embd * 4, cudaMemcpyDeviceToDevice, s));
        const int lite0 = lite;
        lite = 1;   // (greedy guesses: each one's best token found on the GPU)
        nx_mode = 1;
        for (int i = 0; i < n; ++i) {
            forward(&tok, 1, pos - 1 + i, true);
            const float p = last_lite == 1 && h_aprob ? h_aprob[last_row] : 1.0f;
            if (guess_ends(i, p)) break;
            tok = argmax();
            out.push_back(tok);
        }
        nx_mode = 0;
        lite = lite0;
        m_time += now_s() - t0;
        m_drafted += (long) out.size();
        return out;
    }

    // the target's embedding of `tok` (* sqrt(n_embd)) into m_in[0, E), on the stream
    void embed_into(int tok, float* dst) {
        const int E = c.n_embd;
        const size_t rb = strata::ggml_row_bytes(embd->type, embd->shape[0]);
        CK(cudaStreamSynchronize(s));   // (h_embd is reused)
        if (!dequant_row((int) embd->type, g->tensor_data(*embd) + (size_t) tok * rb, E, h_embd)) die("token_embd: no dequantizer");
        const float sc = std::sqrt((float) E);
        for (int i = 0; i < E; ++i) h_embd[i] *= sc;
        h2d_small(dst, h_embd, h_embd_d, (size_t) E * 4);
    }

    // n greedy guesses after `tok`, the token at position `pos` (the target's KV cache holds positions up to pos - 1,
    // bb the target's final hidden state at pos - 1).  bb is left as the last guess's next state (verify sets it again).
    // MANTISSA_G4_STATS=1: what the decode passes did since the last answer, on a line of key=value
    static constexpr int kStats = 27;
    std::array<double, kStats> stats0{};
    void stats_print(FILE* f, double ms) {
        static const char* const names[kStats] = {"passes", "gpu", "cpu", "rings", "cpu_ms", "learn_ms", "host_ms", "drafted", "kept", "copied", "landed",
                                                  "flying", "split", "gave_up", "wait_kc", "moves", "bursts", "move_us", "call_us",
                                                  "late", "mb", "cpu_at", "cpu_per", "copy_at", "copy_per", "own_us", "kern_per"};
        unsigned long long n[kMoveCounts] = {};
        if (mover.count) CK(cudaMemcpy(n, mover.count, sizeof n, cudaMemcpyDeviceToHost));
        double mb = 0;   // (an expert, on average)
        int moe = 0;
        double own = 0, per = 0;
        if (d_spg) {
            std::vector<float> g((size_t) c.n_layers * 2);
            CK(cudaMemcpy(g.data(), d_spg, g.size() * 4, cudaMemcpyDeviceToHost));
            for (int i = 0; i < c.n_layers; ++i) { own += g[2 * i] / c.n_layers; per += g[2 * i + 1] / c.n_layers; }
        }
        for (const Layer& l : L)
            if (!l.dense) { mb += (double) (l.gu_bytes + l.dn_bytes) / 1e6; ++moe; }
        const std::array<double, kStats> now = {(double) dev_passes, (double) dev_gpu, (double) dev_cpu, (double) bell_rings, bell_cpu_s * 1e3,
                                                dev_learn_s * 1e3, dev_host_s * 1e3,
                                                (double) m_drafted, (double) m_accepted, (double) n[0], (double) n[1], (double) n[2],
                                                (double) n[3], (double) n[4], (double) n[5], (double) mv_n.load(),
                                                (double) mv_bursts.load(), (double) mv_us.load(), (double) mv_call_us.load(),
                                                (double) mv_late.load(), mb / std::max(1, moe), moves ? moves->cost[0] : 0.0,
                                                moves ? moves->cost[1] : 0.0, moves ? moves->cost[2] : 0.0, moves ? moves->cost[3] : 0.0, own, per};
        std::fprintf(f, "gemma4: stats ms=%.1f", ms);
        for (int i = 0; i < kStats; ++i) std::fprintf(f, " %s=%.6g", names[i], i >= kStats - 7 ? now[i] : now[i] - stats0[i]);
        std::fprintf(f, "\n");
        stats0 = now;
    }
    void mtp_prof_print(FILE* f) const {
        if (m_prof && m_prof_n)
            std::fprintf(f, "mtp guesses on the GPU: %.3f ms a guess, its head %.3f ms (%ld guesses)\n",
                         m_prof_all / m_prof_n, m_prof_head / m_prof_n, m_prof_n);
    }
    std::vector<int> mtp_draft(int tok, int pos, int n) {
        if (nx) return nx_draft(tok, pos, n);
        const double t0 = now_s();
        std::vector<int> out;
        const int E = c.n_embd;
        // (the target's token table on the GPU in Q8_0 - its tied head: each guess's input taken from it on the
        // device, and the round's guesses read back once at its end, not one stop on the host a guess)
        const bool on_dev = head_tied && head.type == 8 && head.n_in == E && embd && (int) embd->type == 8 && n <= 16;
        int* chain = d_tok + 32;   // chain[i]: guess i's input token; chain[i + 1] its output
        if (on_dev) {
            CK(cudaStreamSynchronize(s));   // (h_embd is reused)
            std::memcpy(h_embd, &tok, 4);
            h2d_small(chain, h_embd, h_embd_d, 4);
        }
        const bool prof = m_prof && n <= 16;
        int ran = 0;
        for (int i = 0; i < n; ++i) {
            if (prof) CK(cudaEventRecord(m_pev[3 * i], s));
            if (on_dev && head.tiles)
                g4hd::k_embed<<<(E + 255) / 256, 256, 0, s>>>((const uint4*) head.p, E / 256, chain + i, E, std::sqrt((float) E), m_in);
            else if (on_dev)
                k_embed_q8_0<<<(E + 255) / 256, 256, 0, s>>>((const uint8_t*) head.p, (size_t) E / 32 * 34, chain + i, E,
                                                          std::sqrt((float) E), m_in);
            else
                embed_into(tok, m_in);
            CK(cudaMemcpyAsync(m_in + E, bb, (size_t) E * 4, cudaMemcpyDeviceToDevice, s));
            mv(m_pre, m_in, m_x);
            for (MtpLayer& l : ML) {
                const Layer& tl = L[l.src];
                const int Hq = l.q.n_out / l.D;
                rms(m_x, l.attn_norm, m_y, mE);
                mv(l.q, m_y, m_q);
                rms(m_q, l.q_norm, m_q, l.D, Hq);
                k_rope<<<dim3(Hq, 1), 128, 0, s>>>(m_q, Hq, l.D, l.swa ? m_rot_swa : m_rot_full, pos + i,
                                                   l.swa ? m_base_swa : m_base_full, l.swa ? nullptr : m_rope_freqs);
                // (the query at pos + i sees the target's positions up to pos - 1 - on a sliding layer the window
                // back from pos + i - as llama.cpp's gemma4-assistant does with the target's KV cells)
                // (the keys split over blocks of at least 256, as the target's decode: one block a head left most
                // of the GPU idle, a guess's attention growing with the context)
                const int keys = l.swa ? std::min(m_window, pos) : pos;
                if (!attn_split_d(l.D, m_q, tl.Kc, tl.Vc, m_att, 1, Hq, l.Hk, pos + i, l.swa ? m_window : 0, tl.slots, keys,
                                  nullptr, pos - 1, nullptr)) {
                    int ns = std::max(1, std::min(kAttnSplits, (keys + 255) / 256));
                    if ((size_t) Hq * ns * (l.D + 2) >
                        (size_t) cpu_max_t * c.n_head * kAttnSplits * (std::max(c.head_full, c.head_swa) + 2))
                        ns = 1;
                    k_attn<<<dim3(Hq, 1, ns), TB, (size_t) (TB / 32) * l.D * 4, s>>>(
                        m_q, tl.Kc, tl.Vc, m_att, Hq, l.Hk, l.D, Hq / l.Hk, pos + i, l.swa ? m_window : 0, tl.slots, pos - 1,
                        -1, -1, ns, ns > 1 ? attn_part : nullptr);
                    if (ns > 1) strata::kernels::pdl::launch(k_attn_merge, dim3(Hq, 1), dim3(TB), 0, s, attn_part, m_att, Hq, l.D, ns, nullptr);
                }
                mv(l.o, m_att, m_o);
                strata::kernels::pdl::launch(k_add_rms, dim3(1), dim3(TB), 0, s, m_x, m_o, l.post_attn, m_a, mE, c.eps, nullptr);
                rms(m_a, l.ffn_norm, m_y, mE);
                mv_same({{&l.gate, m_g}, {&l.up, m_u}}, m_y, 1);
                strata::kernels::pdl::launch(k_gelu_mul, dim3(nblk(l.gate.n_out)), dim3(TB), 0, s, m_g, m_u, m_m, l.gate.n_out);
                mv(l.down, m_m, m_f);
                strata::kernels::pdl::launch(k_add_rms, dim3(1), dim3(TB), 0, s, m_a, m_f, l.post_ffw, m_x, mE, c.eps, l.out_scale);
            }
            if (prof) CK(cudaEventRecord(m_pev[3 * i + 1], s));
            rms(m_x, m_out_norm, m_y, mE);
            head_mv(m_head, m_y, m_logits, 1, false, true);   // (the rough scores: for the best one's chance)
            best_tokens(m_logits, 1, on_dev ? chain + i + 1 : d_tok + i, d_p + i, c.softcap);
            if (prof) { CK(cudaEventRecord(m_pev[3 * i + 2], s)); ran = i + 1; }
            mv(m_post, m_y, bb);
            if (on_dev) continue;
            CK(cudaMemcpyAsync(h_tok + i, d_tok + i, 4, cudaMemcpyDeviceToHost, s));
            CK(cudaMemcpyAsync(h_p + i, d_p + i, 4, cudaMemcpyDeviceToHost, s));
            card_done();
            // --mtp-min-p: a guess the drafter gives less than this chance ends the round (the first is always kept:
            // a pass verifies one token anyway) - the target's pass over fewer tokens reads fewer experts
            if (guess_ends(i, h_p[i])) break;
            tok = h_tok[i];
            out.push_back(tok);
        }
        if (on_dev) {   // (every guess computed; the same ones kept as one at a time would: up to the first unlikely)
            CK(cudaMemcpyAsync(h_tok, chain + 1, (size_t) n * 4, cudaMemcpyDeviceToHost, s));
            CK(cudaMemcpyAsync(h_p, d_p, (size_t) n * 4, cudaMemcpyDeviceToHost, s));
            card_done();
            for (int i = 0; i < n; ++i) {
                if (guess_ends(i, h_p[i])) break;
                out.push_back(h_tok[i]);
            }
        }
        if (prof) {
            CK(cudaStreamSynchronize(s));
            for (int i = 0; i < ran; ++i) {   // (a round cut by --mtp-min-p ran fewer)
                float a = 0, h = 0;
                CK(cudaEventElapsedTime(&a, m_pev[3 * i], m_pev[3 * i + 2]));
                CK(cudaEventElapsedTime(&h, m_pev[3 * i + 1], m_pev[3 * i + 2]));
                m_prof_all += a;
                m_prof_head += h;
                ++m_prof_n;
            }
        }
        m_time += now_s() - t0;
        m_drafted += (long) out.size();
        return out;
    }

    // bb = the target's final hidden state (after its final norm) of a row of the last pass's logits
    void keep_hidden(int row) {
        if (nx) return;   // (the MTP block's state is the catch-up's, nx_keep)
        if (bb) CK(cudaMemcpyAsync(bb, x + (size_t) row * c.n_embd, (size_t) c.n_embd * 4, cudaMemcpyDeviceToDevice, s));
    }
    int argmax_row(int row) const {
        if (last_lite == 1) return h_amax[row];
        if (last_lite == 2) {   // (the best of the row's kTopK)
            int b = 0;
            for (int i = 1; i < kTopK; ++i) {
                const float v = h_topv[(size_t) row * kTopK + i], bv = h_topv[(size_t) row * kTopK + b];
                if (v > bv || (v == bv && h_topi[(size_t) row * kTopK + i] < h_topi[(size_t) row * kTopK + b])) b = i;
            }
            return h_topi[(size_t) row * kTopK + b];
        }
        const float* r = h_logits + (size_t) row * c.n_vocab;
        return (int) (std::max_element(r, r + c.n_vocab) - r);
    }

    int last_row = 0;
    int argmax() const { return argmax_row(last_row); }
    // lite: the next passes need only each row's best token (1: greedy) or its best kTopK (2: sampled), found on the
    // GPU, and h_logits is not filled
    static constexpr int kTopK = 64;
    bool topk_check = false;
    long topk_n = 0, topk_bad = 0;
    int lite = 0, last_lite = 0;
    float4* d_best = nullptr;           // best_tokens' parts, [logit_rows][kBestParts]
    // each row's best token into tok, its chance into prob when not null (k_best_part)
    void best_tokens(const float* lg, int rows, int* tok, float* prob, float cap) {
        strata::kernels::pdl::launch(k_best_part, dim3(kBestParts, rows), dim3(256), 0, s, lg, c.n_vocab, d_best, kBestParts, prob != nullptr, cap);
        strata::kernels::pdl::launch(k_best_join, dim3(rows), dim3(32), 0, s, d_best, kBestParts, tok, prob);
    }
    float *d_aprob = nullptr, *h_aprob = nullptr;   // the chance of a guess's best token (the model's own MTP block)
    int *d_amax = nullptr, *h_amax = nullptr, *d_topi = nullptr, *h_topi = nullptr;
    float *d_topv = nullptr, *h_topv = nullptr;
    // a row's kTopK as (logit, token), best first (ties: the lower token)
    std::vector<std::pair<float, int>> top_row(int row) const {
        std::vector<std::pair<float, int>> v(kTopK);
        for (int i = 0; i < kTopK; ++i) v[i] = {h_topv[(size_t) row * kTopK + i], h_topi[(size_t) row * kTopK + i]};
        std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
        return v;
    }

    void write_dumps(const std::vector<int>& toks) {
        if (dump_dir.empty()) return;
        auto w = [&](const std::string& name, const std::vector<float>& v) {
            std::ofstream f(dump_dir + "/" + name, std::ios::binary);
            f.write((const char*) v.data(), (std::streamsize) (v.size() * 4));
        };
        w("logits.f32", dump_logits);
        for (int li = 0; li < c.n_layers; ++li) w("blk." + std::to_string(li) + ".out.f32", dump_out[li]);
        std::ofstream t(dump_dir + "/tokens.txt");
        for (size_t i = 0; i < toks.size(); ++i) t << toks[i] << (i + 1 < toks.size() ? " " : "\n");
    }
};

// How a request's decode passes run the experts off the card, for tests that compare one way with another in one process
// (tools/gemma4/ab_requests.py): split= and ahead= in the place of MANTISSA_G4_SPLIT and _AHEAD, up to what the engine
// was started with.
struct Ways {
    int split = -1, ahead = -1, kern = 0, old = 0, rest = -1, two = -1, more = -1, lane = 1, join = 1, threads = -1, pdl = 1, chain = 1, lend = 1, later = 1, admit = 16;
    bool take(const std::string& kv) {
        const size_t eq = kv.find('=');
        const std::string k = kv.substr(0, eq);
        int* to = k == "split" ? &split : k == "ahead" ? &ahead : k == "kernel" ? &kern : k == "oldrows" ? &old : k == "rest" ? &rest : k == "head2" ? &two : k == "more" ? &more : k == "lane1" ? &lane : k == "join" ? &join : k == "threads" ? &threads : k == "pdl" ? &pdl : k == "chain" ? &chain : k == "lend" ? &lend : k == "later" ? &later : k == "admit" ? &admit : nullptr;
        if (to && eq != std::string::npos) *to = std::atoi(kv.c_str() + eq + 1);
        return to != nullptr;
    }
    void set(Engine& e) const {
        e.move_ways(split < 0 ? e.split_pct : std::min(split, 100), ahead < 0 ? e.ahead_max : ahead, kern);
        e.old_rows = old != 0;
        e.lane_one = lane != 0;
        e.threads_set(threads < 0 ? e.cpu_threads : threads);
        e.join_on = join != 0;
        e.chain_on = chain != 0;
        e.lend_use(lend != 0);
        e.later_on = later != 0;
        e.dev_admit_max = admit;
        strata::kernels::pdl::use(e.pdl_on = pdl != 0);
        k::native_mmvq_join_off(join == 0);
        e.rest_set(rest < 0 ? e.rest_mode : rest);
        if (two >= 0) e.head_way(two != 0);
        if (more >= 0) e.rest_use(more != 0);
    }
};

static std::vector<int> parse_ids(const std::string& s0) {
    std::string s = s0;
    if (!s.empty() && s[0] == '@') {
        std::ifstream f(s.substr(1));
        if (!f) die("cannot read " + s.substr(1));
        std::stringstream b;
        b << f.rdbuf();
        s = b.str();
    }
    for (char& ch : s)
        if (ch == ',' || ch == '\n' || ch == '\r' || ch == '\t') ch = ' ';
    std::vector<int> v;
    std::stringstream ss(s);
    long t;
    while (ss >> t) v.push_back((int) t);
    return v;
}

// How many of the suffix drafter's guesses are worth checking: the Qwen4 engine's policy, from how often guesses after
// a match of that length held and what a round of that many tokens takes.  On GLM-4.7-Flash (RTX 5070 Laptop) always 3
// gave 11% on a text that repeats itself (2 of 3 kept) and cost 3-5% on code and prose (1 in 3).
struct LookupGate {
    static constexpr int kRetry = 12;   // refused this many times in a row, one guess is tried: the text may have changed
    static constexpr int kProbes = 3;   // the first rounds of all the guesses, then of one: what each takes, before deciding
    strata::spec::DraftPolicy pol;
    int refused = 0;
    double plain_ms = 0;   // a round without the lookup's guesses, lately
    int seen[strata::spec::DraftPolicy::kMaxT + 1] = {};
    explicit LookupGate(int max_t) : pol(max_t) {}
    // of ks guesses after a match of `match` tokens, how many to check in place of a round of t tokens
    int pick(int ks, int match, int t) {
        if (ks <= 0) return ks;
        if (seen[std::min(ks + 1, strata::spec::DraftPolicy::kMaxT)] < kProbes) return ks;
        if (seen[2] < kProbes) return 1;
        const auto p = pol.choose(t, ks, match);
        if (p.lookup) { refused = 0; return std::min(ks, p.t - 1); }
        if (++refused < kRetry) return 0;
        refused = 0;
        return 1;
    }
    // a round of t tokens (its own guesses, or none), `kept` of its guesses held
    void add(bool lookup, int t, int kept, int match, double ms) {
        t = std::min(t, strata::spec::DraftPolicy::kMaxT);
        if (seen[t]++ == 0) ms = 0;   // (its first: the graph's capture)
        // against the plain rounds around it: an answer starts slow, its experts not cached yet, and a size measured
        // then stayed dear once the others were not
        if (ms > 0) {
            if (!lookup) plain_ms = plain_ms > 0 ? 0.8 * plain_ms + 0.2 * ms : ms;
            ms = plain_ms > 0 ? std::min(ms / plain_ms, 3.0) : 0;
        }
        pol.observe(lookup, t, kept, match, ms);
    }
};

int main(int argc, char** argv) {
    strata::platform::no_power_throttling();
    strata::kernels::pdl::wanted();
    std::string model, tokens, dump, trace;
    int gen = 0, max_ctx = 4096, chunk = 256, cpu_threads = -1, prompt_chunk = -1;
    bool overlap = true, attn_blocks = false, any_arch = false;
    double cache_gb = -1;
    std::string mtp;
    // (Gemma 4 26B-A4B on the RTX 5070 Laptop, min-p 0.6, 3 prompts x 4 answers: k 2 59 tok/s, k 3 64, k 4 68, with 82, 79
    //  and 78% of the guesses kept; k 6 54 against k 4's 67)
    int mtp_k = 4;   // (the most guesses a round)
    // --mtp-nextn: the GGUF's own MTP block as the drafter.  Off by default: GLM-4.7-Flash UD-Q4_K_XL on the RTX 5070 Laptop
    // writes 40 tok/s with it and 51 without (55% of its guesses hold, and its experts are missed as the others')
    bool mtp_nextn = false;
    std::string nextn_file;
    // the suffix drafter (src/spec/suffix_drafter.cpp, the Qwen4 engine's prompt lookup): any model's guesses, the
    // tokens that followed the longest earlier occurrence of the context's end - --suffix N: matches of N tokens or
    // more (0: off), --suffix-k K: at most K guesses a round (K + 1 tokens: a pass the CPU lane still takes).  On by
    // default without --mtp; with it, the MTP guesses.
    // --suffix: on with --serve (3) unless 0; a --tokens run drafts only when asked, so its tokens are one pass each
    int suffix_min = -1, suffix_k = 3;
    float mtp_min_p = 0.6f;
    bool serve = false, profile = false, vision = false;
    std::vector<int> eos;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) die(a + " needs a value");
            return argv[++i];
        };
        if (a == "--model" || a == "-m") model = next();
        else if (a == "--tokens") tokens = next();
        else if (a == "--gen") gen = std::atoi(next().c_str());
        else if (a == "--dump") dump = next();
        else if (a == "--trace") trace = next();
        else if (a == "--cache-gb") cache_gb = std::atof(next().c_str());
        else if (a == "--max-context") max_ctx = std::atoi(next().c_str());
        else if (a == "--serve") serve = true;
        else if (a == "--vision") vision = true;
        else if (a == "--profile") profile = true;
        else if (a == "--chunk") chunk = std::max(1, std::atoi(next().c_str()));
        else if (a == "--prompt-chunk") prompt_chunk = std::max(-1, std::atoi(next().c_str()));
        else if (a == "--cpu-threads") cpu_threads = std::atoi(next().c_str());
        else if (a == "--overlap") overlap = std::atoi(next().c_str()) != 0;
        else if (a == "--attn-blocks") attn_blocks = std::atoi(next().c_str()) != 0;
        else if (a == "--eos") eos = parse_ids(next());
        else if (a == "--mtp") mtp = next();
        else if (a == "--arch-untested") any_arch = true;
        else if (a == "--mtp-k") mtp_k = std::max(1, std::min(16, std::atoi(next().c_str())));
        else if (a == "--suffix") suffix_min = std::max(0, std::atoi(next().c_str()));
        else if (a == "--mtp-nextn") {   // 0, 1 or an MTP-only GGUF
            const std::string v = next();
            if (v == "0" || v == "1") mtp_nextn = v == "1";
            else { mtp_nextn = true; nextn_file = v; }
        }
        else if (a == "--suffix-k") suffix_k = std::max(1, std::min(8, std::atoi(next().c_str())));
        else if (a == "--mtp-min-p") mtp_min_p = (float) std::atof(next().c_str());
        else if (a == "--admit" || a == "--cpu-max-tokens" || a == "--lfu-decay" || a == "--policy" || a == "--prefetch" ||
                 a == "--mtp-h" || a == "--mtp-next") {   // options that are gone: a config that still gives one starts
            next();
            std::fprintf(stderr, "mantissa-gemma4: %s no longer exists, ignored\n", a.c_str());
        }
        else if (a == "--help" || a == "-h") {
            std::puts("mantissa-gemma4 --model M.gguf (--tokens IDS|@FILE [--gen N] [--dump DIR] | --serve)\n"
                      "                [--cache-gb G] [--max-context N] [--chunk 256] [--eos a,b] [--profile]\n"
                      "                [--prompt-chunk N (a prompt's passes without pictures; -1 the largest that fits, 0 chunk's)]\n"
                      "                [--cpu-threads N (0: no CPU lane)]\n"
                      "                [--arch-untested (INFO arch_checked=0: --serve's PPL SKIP IDS lets the server check it)]\n"
                      "                [--mtp ASSISTANT.gguf [--mtp-k 4] [--mtp-min-p 0.6]] [--suffix 3 (0: off)] [--suffix-k 3]\n"
                      "                [--mtp-nextn 0|1|MTP.gguf (the GGUF's own MTP block as the drafter, or an MTP-only GGUF's; off by default)]\n"
                      "                [--attn-blocks 1 (the attention through the shared GQA block, src/blocks)]\n"
                      "                [--vision (--serve takes pictures: GENI requests, embeddings from mantissa-vision)]");
            return 0;
        } else die("unknown option " + a);
    }
    if (model.empty()) die("--model is required");
    Engine e;
    e.max_ctx = max_ctx;
    e.profile = profile;
    e.chunk = chunk;
    e.pchunk = prompt_chunk;
    e.cpu_threads = cpu_threads;
    // (a verify pass of the drafter's k guesses: k + 1 tokens, on the CPU lane as a token's pass is)
    if (suffix_min < 0) suffix_min = serve ? 3 : 0;
    if (!mtp.empty()) suffix_min = 0;
    if (suffix_min == 0) suffix_k = 0;
    e.cpu_max_t = std::max(e.cpu_max_t, (mtp.empty() ? 0 : mtp_k) + 1);
    e.cpu_max_t = std::max(e.cpu_max_t, suffix_k + 1);
    e.nextn_want = mtp_nextn && mtp.empty() && dump.empty();
    if (e.nextn_want) e.cpu_max_t = std::max(e.cpu_max_t, mtp_k + 1);
    e.nextn_file = nextn_file;
    e.overlap = overlap;
    e.attn_blocks = attn_blocks;
    e.logit_rows = dump.empty() ? (mtp.empty() ? std::max(suffix_k, e.nextn_want ? mtp_k : 0) + 1 : mtp_k + 1) : chunk;
    e.m_min_p = mtp_min_p;
    LookupGate look(std::max(suffix_k, e.nextn_want ? mtp_k : 0) + 1);
    e.any_arch = any_arch;
    e.load(model, cache_gb);
    if (!mtp.empty()) e.load_mtp(mtp);
    if (const char* v = std::getenv("MANTISSA_G4_JOIN"); v && std::atoi(v) == 2) e.join_check(), e.chain_check();
    e.head_start();
    e.cache_rest();
    if (eos.empty()) {
        const strata::MetaValue* v = e.g->get("tokenizer.ggml.eos_token_id");
        if (v && v->is_num()) eos.push_back((int) v->num());
        // the end of a turn, by name (Gemma 3's <end_of_turn>, Gemma 4's <turn|>); <|tool_response>: a tool call ends there (llama.cpp stops on it too)
        strata::MetaValue toks;
        if (e.g->get_full("tokenizer.ggml.tokens", toks))
            for (size_t i = 0; i < toks.items.size(); ++i) {
                const std::string& t = toks.items[i].s;
                if (t == "<end_of_turn>" || t == "<turn|>" || t == "<|turn_end|>" || t == "<eos>" || t == "<|tool_response>" ||
                    t == "<|im_end|>" || t == "<|endoftext|>")
                    eos.push_back((int) i);
            }
    }
    std::fprintf(stderr, "gemma4: stop tokens");
    for (int t : eos) std::fprintf(stderr, " %d", t);
    std::fprintf(stderr, "\n");
    auto is_eos = [&](int t) { return std::find(eos.begin(), eos.end(), t) != eos.end(); };

    if (!trace.empty() && !(e.trace = std::fopen(trace.c_str(), "wb"))) die("cannot write " + trace);
    if (!serve) {
        if (tokens.empty()) die("--tokens or --serve");
        std::vector<int> toks = parse_ids(tokens);
        // MANTISSA_G4_GIVEN=N: --tokens' last N are an answer already written, taken token by token in place of the
        // model's choices, so that two runs guess at the same text and the guesses they keep compare
        std::vector<int> given;
        if (const char* v = std::getenv("MANTISSA_G4_GIVEN"))
            if (const int n = std::atoi(v); n > 0 && n < (int) toks.size()) {
                given.assign(toks.end() - n, toks.end());
                toks.resize(toks.size() - n);
                gen = n;
            }
        if (toks.empty()) die("no tokens");
        if (!dump.empty()) {
            e.dump_dir = dump;
            e.dump_out.assign(e.c.n_layers, {});
        }
        const double t0 = now_s();
        const bool all_logits = !dump.empty();
        e.lite = dump.empty() ? 1 : 0;   // (greedy: only each row's best comes back)
        if (const char* v = std::getenv("MANTISSA_G4_LITE_MODE")) e.lite = std::atoi(v);   // (2: the 64 best, a test)
        if (e.topk_check) e.lite = 0;
        const size_t pass = (size_t) e.pass_tokens(all_logits);
        for (size_t p0 = 0; p0 < toks.size(); p0 += pass) {
            const int n = (int) std::min(toks.size() - p0, pass);
            e.forward(toks.data() + p0, n, (int) p0, all_logits || p0 + n == toks.size(), all_logits);
        }
        const double t1 = now_s();
        std::vector<int> out;
        if (e.mtp_on() && gen > 0) {
            // with the drafter: the last token and k guesses in one pass, greedy; the guesses kept up to the first
            // one the target would not have picked, and the target's own token after them
            e.keep_hidden(e.last_row);
            auto pick = [&](int model) { return out.size() < given.size() ? given[out.size()] : model; };
            int t = pick(e.argmax()), pos = (int) toks.size();
            out.push_back(t);
            while ((int) out.size() < gen && !is_eos(t)) {
                const int k = std::min({mtp_k, gen - (int) out.size(), max_ctx - pos - 1});
                if (k < 1) break;
                std::vector<int> v = e.mtp_draft(t, pos, k);
                const int kk = (int) v.size();   // (--mtp-min-p: maybe fewer)
                v.insert(v.begin(), t);
                e.forward(v.data(), kk + 1, pos, true, true);
                ++e.m_rounds;
                int j = 0;
                for (;; ++j) {
                    const int s2 = pick(e.argmax_row(j));
                    out.push_back(s2);
                    t = s2;
                    if (is_eos(s2) || (int) out.size() >= gen || j == kk || s2 != v[j + 1]) break;
                    ++e.m_accepted;
                }
                e.keep_hidden(j);
                pos += j + 1;
            }
            e.mtp_prof_print(stdout);
        } else if (suffix_k > 0 && !all_logits && gen > 0) {
            // the suffix drafter's guesses, greedy: checked as the MTP's are, in one pass with the token before them
            strata::spec::SuffixDrafter sfx(suffix_min, 64, (size_t) max_ctx + 4096);
            sfx.append(toks.data(), toks.size());
            int t = e.argmax(), pos = (int) toks.size();
            out.push_back(t);
            std::vector<int32_t> g((size_t) suffix_k);
            while ((int) out.size() < gen && !is_eos(t)) {
                const double r0 = now_s();
                sfx.append(t);
                const int kmax = std::min({suffix_k, gen - (int) out.size(), max_ctx - pos - 1});
                const int kk = kmax >= 1 ? look.pick(sfx.propose(kmax, g.data()), sfx.last_match(), 1) : 0;
                if (kk == 0) {
                    if (max_ctx - pos - 1 < 0) break;
                    e.forward(&t, 1, pos, true);
                    t = e.argmax();
                    out.push_back(t);
                    pos += 1;
                    look.add(false, 1, 0, 0, (now_s() - r0) * 1e3);
                    continue;
                }
                const int match = sfx.last_match();
                std::vector<int> v(g.begin(), g.begin() + kk);
                v.insert(v.begin(), t);
                e.forward(v.data(), kk + 1, pos, true, true);
                ++e.s_rounds;
                e.s_drafted += kk;
                int j = 0;
                for (;; ++j) {
                    const int s2 = e.argmax_row(j);
                    out.push_back(s2);
                    if (j < kk && s2 == v[j + 1]) ++e.s_accepted;
                    if (is_eos(s2) || (int) out.size() >= gen || j == kk || s2 != v[j + 1]) break;
                    sfx.append(s2);
                }
                t = out.back();
                pos += j + 1;
                look.add(true, kk + 1, j, match, (now_s() - r0) * 1e3);
            }
        } else {
            for (int n = 0; n < gen; ++n) {
                const int t = e.argmax();
                out.push_back(t);
                if (is_eos(t)) break;
                e.forward(&t, 1, (int) (toks.size() + out.size() - 1), true, all_logits);
            }
        }
        const double t2 = now_s();
        std::vector<int> all = toks;
        all.insert(all.end(), out.begin(), out.end());
        e.write_dumps(all);
        std::printf("generated:");
        for (int t : out) std::printf(" %d", t);
        std::printf("\n");
        std::printf("prompt %zu tokens in %.2f s (%.1f tok/s); %zu generated in %.2f s (%.2f tok/s); expert cache %ld hits "
                    "%ld misses (%.1f%%), %.2f GiB copied; CPU lane %ld experts, %ld admitted to the cache\n",
                    toks.size(), t1 - t0, toks.size() / (t1 - t0), out.size(), t2 - t1,
                    out.empty() ? 0.0 : out.size() / (t2 - t1), e.hits, e.misses,
                    100.0 * e.hits / std::max(1L, e.hits + e.misses), e.copy_bytes / 1073741824.0, e.cpu_experts, e.admitted);
        if (e.grouped_experts + e.settled > 0)
            std::printf("prompt: %ld experts run in groups, %ld of the most used copied to the cache once it was read\n",
                        e.grouped_experts, e.settled);
        if (e.topk_n > 0) std::printf("topk check: %ld rows, %ld differ\n", e.topk_n, e.topk_bad);
        if (e.lane_prompt_jobs > 0)
            std::printf("prompt passes: %ld expert-token jobs on the CPU lane, %.1f us a job\n", e.lane_prompt_jobs,
                        e.lane_job_s * 1e6);
        if (e.dev_gpu + e.dev_cpu > 0)
            std::printf("decode passes' experts: %ld from the cache, %ld on the CPU (%.1f%% from the cache)\n", e.dev_gpu,
                        e.dev_cpu, 100.0 * e.dev_gpu / (e.dev_gpu + e.dev_cpu));
        if (!e.kv_ptr.empty())
            std::printf("KV cache's lent slots: %d, %ld given back, %ld lent again\n", (int) e.kv_ptr.size(), e.kv_back,
                        e.kv_again);
        if (e.s_rounds)
            std::printf("suffix: %ld passes with guesses, %ld guesses, %ld kept (%.1f%%)\n", e.s_rounds, e.s_drafted,
                        e.s_accepted, 100.0 * e.s_accepted / std::max(1L, e.s_drafted));
        if (e.mtp_on())
            std::printf("mtp: %ld passes, %ld guesses, %ld kept (%.1f%%), %.2f tokens a pass; drafting %.2f s\n",
                        e.m_rounds, e.m_drafted, e.m_accepted, 100.0 * e.m_accepted / std::max(1L, e.m_drafted),
                        (double) (out.size() - 1) / std::max(1L, e.m_rounds), e.m_time);
        if (e.chk == 1) std::printf("check: %ld compared, %ld differ\n", e.chk_n, e.chk_bad);
        if (e.chk == 1 && e.chk_mla[0].n > 0)
            std::printf("check: MLA, largest difference over largest value, mean and worst: the attention from the same "
                        "products %.3f%% %.3f%%; the whole layer %.3f%% %.3f%%; the reference with its input moved by a "
                        "millionth %.3f%% %.3f%%\n",
                        100.0 * e.chk_mla[0].sum / e.chk_mla[0].n, 100.0 * e.chk_mla[0].worst,
                        100.0 * e.chk_mla[1].sum / std::max(1L, e.chk_mla[1].n), 100.0 * e.chk_mla[1].worst,
                        100.0 * e.chk_mla[2].sum / std::max(1L, e.chk_mla[2].n), 100.0 * e.chk_mla[2].worst);
        if (profile) {
            const double n = (double) (toks.size() + out.size());
            std::printf("profile, ms a token (synchronized):");
            const char* names[] = {"attention out", "dense MLP", "router", "experts", "rest", "head", "attention qkv",
                                   "attention kernel"};
            for (int i = 0; i < 8; ++i) std::printf(" %s %.2f", names[i], e.prof[i] * 1e3 / n);
            std::printf("; CPU lane %.2f\n", e.bell_cpu_s * 1e3 / n);
        }
        e.cache_check("at the end");
        e.warm_save(true);
        return 0;
    }

    // --serve: Mantissa's engine protocol (serve/server.py's StrataEngine), one request at a time.  The context is kept
    // between requests: a prompt that starts as the last one's tokens (the conversation so far) goes on from there.
    // STOP during a request ends it (between passes and tokens).  Sampling: temperature, top_k, top_p, min_p, seed and
    // the repetition / frequency / presence penalties (penalty_last_n, default 64); temperature 0 or none is greedy.
    // --vision: pictures come as GENI <max_new> [keys] <embeddings file> <ids>, the file one or more mantissa-vision
    // records (int32 'SVE1', n, nx, ny, n_embd, then n x n_embd floats) in prompt order, each image's rows going to
    // its run of <|image|> tokens (the server writes <|image> <|image|> x n <image|>, as Gemma 4's processor does).
    // The encoder runs on this GPU when the free VRAM, plus the expert cache's lent (VLEND / VRECLAIM), holds what the
    // server measured it needs (MANTISSA_VISION_LEND_MB): INFO's vision_lend, 0 when it cannot (the CPU encodes then).
    int img_pad = -1;
    uint64_t vis_need = 0;
    if (vision) {
        strata::MetaValue toks;
        if (e.g->get_full("tokenizer.ggml.tokens", toks))
            for (size_t i = 0; i < toks.items.size(); ++i)
                if (toks.items[i].s == "<|image|>") img_pad = (int) i;
        if (img_pad < 0) die("--vision: the vocabulary has no <|image|> token");
        if (const char* mb = std::getenv("MANTISSA_VISION_LEND_MB")) vis_need = (uint64_t) std::atoll(mb) << 20;
    }
    if (vision && !e.c.gemma) die("--vision: this engine reads pictures for Gemma 4 only");
    std::string mname = e.c.gemma ? "Gemma-4" : e.spec.name.empty() ? e.spec.arch : e.spec.name;
    for (char& ch : mname) if (ch == ' ') ch = '-';
    std::printf("INFO engine=gemma4 engine_kind=gemma4 model=%s ctx=%d experts_cached=%d cpu_lane=%d mtp=%d "
                "mtp_min_p=%.2f lookup=%d tune=cpu_lane,mtp_min_p arch=%s arch_checked=%d",
                mname.c_str(), max_ctx, e.n_slots, e.pool ? e.pool->size() : 0, e.mtp_on() ? 1 : 0, e.m_min_p,
                suffix_k > 0 ? suffix_min : 0, e.arch_name.c_str(), e.arch_checked ? 1 : 0);
    if (vision) std::printf(" vision=on vision_lend=%llu", (unsigned long long) e.vision_lend_bytes(vis_need));
    std::printf("\n");
    const char* const stats_env = std::getenv("MANTISSA_G4_STATS");
    const bool stats_on = stats_env && std::atoi(stats_env) != 0;
    std::printf("READY %d stop\n", max_ctx);
    std::fflush(stdout);
    strata::spec::SuffixDrafter sfx(std::max(1, suffix_min), 64, (size_t) max_ctx + 4096);
    std::vector<int32_t> sfx_buf((size_t) std::max(1, suffix_k));
    std::mutex qm;
    std::condition_variable qcv;
    std::deque<std::string> lines;
    bool eof = false;
    std::atomic<bool> stop_flag{false};
    std::thread reader([&] {
        std::string l;
        while (std::getline(std::cin, l)) {
            if (!l.empty() && l.back() == '\r') l.pop_back();
            if (l == "STOP" || l.rfind("STOP ", 0) == 0) { stop_flag = true; continue; }
            std::lock_guard<std::mutex> g(qm);
            lines.push_back(l);
            qcv.notify_one();
        }
        std::lock_guard<std::mutex> g(qm);
        eof = true;
        qcv.notify_one();
    });
    reader.detach();
    std::vector<int> ctx_ids;   // what the KV cache holds, position by position
    std::vector<uint64_t> ctx_img;   // and each position's image tag (0: text; past its end: text)
    std::mt19937_64 rng(12345);
    for (;;) {
        std::string line;
        {
            std::unique_lock<std::mutex> g(qm);
            qcv.wait(g, [&] { return eof || !lines.empty(); });
            if (lines.empty()) break;
            line = lines.front();
            lines.pop_front();
        }
        std::stringstream ss(line);
        std::string cmd;
        ss >> cmd;
        if (cmd == "QUIT") break;
        if (cmd == "VLEND") {
            std::printf("VLENT %llu\n", (unsigned long long) e.lend_cache(vis_need));
            std::fflush(stdout);
            continue;
        }
        if (cmd == "VRECLAIM") {
            std::string err;
            if (e.reclaim_cache(err)) std::printf("VRECLAIMED\n");
            else std::printf("ERR %s\n", err.c_str());
            std::fflush(stdout);
            continue;
        }
        // PPL SKIP IDS: how well the model predicts a text, for the server's check of an architecture not checked here
        // (INFO arch_checked=0) at its first load - each token after the first SKIP scored against the logits of the
        // tokens before it: PPL <mean negative log-likelihood> <best-guess hits> <tokens scored>.  The KV cache is
        // written over, so the next GEN reads its prompt from the start.
        if (cmd == "PPL") {
            long skip = 0;
            std::string ids_s;
            ss >> skip;
            Ways ways;
            while (ss >> ids_s && ids_s.find('=') != std::string::npos) ways.take(ids_s);
            const std::vector<int> ids = parse_ids(ids_s);
            if (ids.size() < 2 || (int) ids.size() > max_ctx || skip < 0 || skip >= (long) ids.size() - 1) {
                std::printf("ERR PPL needs SKIP and at least SKIP + 2 ids, the engine holding %d\n", max_ctx);
                std::fflush(stdout);
                continue;
            }
            std::string err;
            if (!e.reclaim_cache(err)) { std::printf("ERR %s\n", err.c_str()); std::fflush(stdout); continue; }
            ctx_ids.clear();
            ctx_img.clear();
            e.lane_on = true;
            ways.set(e);
            e.lite = 0;   // (every row's logits back to the host)
            const size_t N = ids.size(), pass = (size_t) e.pass_tokens(false), R = (size_t) std::max(1, e.logit_rows);
            size_t p = 0;
            for (size_t n = 0; p < (size_t) skip; p += n) {
                n = std::min((size_t) skip - p, pass);
                e.forward(ids.data() + p, (int) n, (int) p, false);
            }
            double nll = 0, secs = 0;
            long hits = 0, scored = 0;
            for (size_t n = 0; p + 1 < N; p += n) {
                n = std::min(N - 1 - p, R);
                const double t0 = now_s();
                e.forward(ids.data() + p, (int) n, (int) p, true, true);
                secs += now_s() - t0;
                for (size_t r = 0; r < n; ++r) {
                    const float* lr = e.h_logits + r * (size_t) e.c.n_vocab;
                    const int want = ids[p + r + 1];
                    const float mx = *std::max_element(lr, lr + e.c.n_vocab);
                    double z = 0;
                    for (int v = 0; v < e.c.n_vocab; ++v) z += std::exp((double) lr[v] - mx);
                    nll += std::log(z) - ((double) lr[want] - mx);
                    hits += (int) (std::max_element(lr, lr + e.c.n_vocab) - lr) == want;
                    ++scored;
                }
            }
            if (stats_on) e.stats_print(stderr, secs * 1e3);
            std::printf("PPL %.6f %ld %ld\n", nll / (double) std::max(1L, scored), hits, scored);
            std::fflush(stdout);
            continue;
        }
        const bool geni = cmd == "GENI" && vision;
        if (cmd != "GEN" && !geni) {
            if (!cmd.empty()) { std::printf("ERR unknown command %s\n", cmd.c_str()); std::fflush(stdout); }
            continue;
        }
        stop_flag = false;
        int max_new = 0;
        ss >> max_new;
        std::vector<std::string> rest;
        for (std::string tok; ss >> tok;) rest.push_back(tok);
        if (rest.empty()) { std::printf("ERR no ids\n"); std::fflush(stdout); continue; }
        float temp = 0.0f, top_p = 1.0f, min_p = 0.0f, pen_rep = 1.0f, pen_freq = 0.0f, pen_pres = 0.0f;
        int top_k = 0, pen_n = 64;
        // the thinking budget, as the server sends it (src/program/generate.cpp's): think_budget=N think_end=ID - after
        // N tokens of thinking the next one is ID (Gemma 4's <channel|>), whatever the model would have written
        long think_budget = 0, think_end = -1;
        int req_lane = -1;
        Ways ways;
        float req_min_p = -1.0f;
        int req_suffix = -1;   // suffix=0: no suffix drafter's guesses for this request
        int req_mtp = -1;      // mtp=0 (or spec=1): no guesses of the GGUF's MTP block for it
        for (size_t i = 0; i + 1 < rest.size(); ++i) {
            const size_t eq = rest[i].find('=');
            if (eq == std::string::npos) continue;
            const std::string k = rest[i].substr(0, eq), v = rest[i].substr(eq + 1);
            if (ways.take(rest[i])) continue;
            if (k == "temperature") temp = std::strtof(v.c_str(), nullptr);
            else if (k == "top_p") top_p = std::strtof(v.c_str(), nullptr);
            else if (k == "top_k") top_k = std::atoi(v.c_str());
            else if (k == "min_p") min_p = std::strtof(v.c_str(), nullptr);
            else if (k == "seed") rng.seed((uint64_t) std::strtoull(v.c_str(), nullptr, 10));
            else if (k == "penalty_repeat") pen_rep = std::strtof(v.c_str(), nullptr);
            else if (k == "penalty_freq") pen_freq = std::strtof(v.c_str(), nullptr);
            else if (k == "penalty_present") pen_pres = std::strtof(v.c_str(), nullptr);
            else if (k == "penalty_last_n") pen_n = std::atoi(v.c_str());
            else if (k == "think_budget") think_budget = std::max(0L, std::atol(v.c_str()));
            else if (k == "think_end") think_end = std::atol(v.c_str());
            // tools/calibrate.py's per-request settings (the server's strata_tune): this request only
            else if (k == "cpu_lane") req_lane = std::atoi(v.c_str());
            else if (k == "mtp_min_p") req_min_p = std::strtof(v.c_str(), nullptr);
            else if (k == "suffix") req_suffix = std::atoi(v.c_str());
            else if (k == "mtp") req_mtp = std::atoi(v.c_str());
            else if (k == "spec" && std::atoi(v.c_str()) <= 1) req_suffix = req_mtp = 0;   // (the Qwen4 engine's "no drafting")
        }
        e.lane_on = req_lane != 0;
        ways.set(e);
        // (greedy with no penalties: only each row's best token comes back from the GPU)
        // (no penalties: greedy needs only each row's best token from the GPU, sampling its best 64)
        e.lite = pen_n != 0 && (pen_rep != 1.0f || pen_freq != 0.0f || pen_pres != 0.0f) ? 0 : temp <= 0.0f ? 1 : 2;
        e.m_min_p = req_min_p >= 0.0f && req_min_p <= 1.0f ? req_min_p : mtp_min_p;
        long think_left = think_budget > 0 && think_end >= 0 ? think_budget : 0;
        bool force_end = false;
        std::vector<int> ids = parse_ids(rest.back());
        if (ids.empty() || (int) ids.size() + max_new > max_ctx) {
            std::printf("ERR context: %zu + %d tokens, the engine holds %d\n", ids.size(), max_new, max_ctx);
            std::fflush(stdout);
            continue;
        }
        {   // (a request after VLEND without VRECLAIM: the cache comes back first)
            std::string err;
            if (!e.reclaim_cache(err)) { std::printf("ERR %s\n", err.c_str()); std::fflush(stdout); continue; }
        }
        // the pictures: each record's rows to its run of <|image|> tokens; a position's image tag (a hash of its
        // picture and its index in it, 0 for text) tells the context's pictures apart from another request's
        std::vector<float> img_rows;
        std::vector<const float*> tok_row(ids.size(), nullptr);
        std::vector<uint64_t> tok_img(ids.size(), 0);
        std::vector<std::pair<size_t, size_t>> runs;   // [first, last] positions of each image
        if (geni) {
            std::string err;
            if (rest.size() < 2) err = "GENI without an embeddings file";
            std::vector<std::pair<size_t, int>> recs;   // (offset in img_rows, rows)
            if (err.empty()) {
                std::ifstream f(rest[rest.size() - 2], std::ios::binary);
                if (!f) err = "cannot read " + rest[rest.size() - 2];
                int32_t hdr[5];
                while (err.empty() && f.read((char*) hdr, sizeof hdr)) {
                    if (hdr[0] != 0x31455653 || hdr[1] <= 0 || hdr[4] != e.c.n_embd) {
                        err = "not a picture's embeddings for this model (width " + std::to_string(hdr[4]) + ")";
                        break;
                    }
                    const size_t off = img_rows.size();
                    img_rows.resize(off + (size_t) hdr[1] * e.c.n_embd);
                    if (!f.read((char*) (img_rows.data() + off), (std::streamsize) ((size_t) hdr[1] * e.c.n_embd * 4)))
                        err = "a short embeddings file";
                    recs.push_back({off, hdr[1]});
                }
            }
            for (size_t i = 0; err.empty() && i < ids.size(); ++i) {
                if (ids[i] != img_pad || (i > 0 && ids[i - 1] == img_pad)) continue;
                size_t j = i;
                while (j + 1 < ids.size() && ids[j + 1] == img_pad) ++j;
                const size_t k = runs.size();
                if (k >= recs.size()) { err = "more pictures in the prompt than in the embeddings file"; break; }
                if ((int) (j - i + 1) != recs[k].second) {
                    err = "picture " + std::to_string(k + 1) + ": " + std::to_string(j - i + 1) + " <|image|> tokens for " +
                          std::to_string(recs[k].second) + " rows";
                    break;
                }
                if ((int) (j - i + 1) > e.chunk) {
                    err = "picture " + std::to_string(k + 1) + " has " + std::to_string(j - i + 1) +
                          " tokens, more than a pass (--chunk " + std::to_string(e.chunk) + ")";
                    break;
                }
                uint64_t hsh = 1469598103934665603ull;   // FNV-1a over the picture's rows
                const uint8_t* b = (const uint8_t*) (img_rows.data() + recs[k].first);
                for (size_t x = 0; x < (size_t) recs[k].second * e.c.n_embd * 4; ++x) hsh = (hsh ^ b[x]) * 1099511628211ull;
                for (size_t x = i; x <= j; ++x) {
                    tok_row[x] = img_rows.data() + recs[k].first + (x - i) * e.c.n_embd;
                    tok_img[x] = (hsh ^ (x - i + 1) * 0x9e3779b97f4a7c15ull) | 1;
                }
                runs.push_back({i, j});
            }
            if (err.empty() && runs.size() != recs.size()) err = "fewer pictures in the prompt than in the embeddings file";
            if (!err.empty()) { std::printf("ERR %s\n", err.c_str()); std::fflush(stdout); continue; }
        }
        // the prompt's start the KV cache already has (the last token always run again: its logits are needed).  A
        // sliding layer's ring keeps the last window + chunk positions: going back further than a pass recomputes
        // the window before the common start.
        size_t common = 0;
        auto img_at = [&](size_t p) -> uint64_t { return p < ctx_img.size() ? ctx_img[p] : 0; };
        while (common < ctx_ids.size() && common < ids.size() && ctx_ids[common] == ids[common] &&
               img_at(common) == tok_img[common])
            ++common;
        if (common == ids.size()) --common;
        size_t from = common;
        if (ctx_ids.size() > common + (size_t) e.chunk) from = common > (size_t) e.c.window ? common - e.c.window : 0;
        for (const auto& [a, b] : runs)   // (a pass never starts inside a picture: its tokens see each other)
            if (from > a && from <= b) from = a;
        ctx_ids.resize(from);
        ctx_img.resize(std::min(ctx_img.size(), from));
        const double t0 = now_s();
        bool cancelled = false;
        for (size_t p0 = from, n = 0; p0 < ids.size(); p0 += n) {
            if (stop_flag) { cancelled = true; break; }
            // (a prompt with pictures in passes of chunk: a picture's tokens all in one pass, as the server counts on)
            n = std::min(ids.size() - p0, (size_t) (runs.empty() ? e.pass_tokens(false) : chunk));
            // a picture is a pass's last tokens, all of them in it (the text before it may share the pass)
            e.span_lo = e.span_hi = -1;
            for (const auto& [a, b] : runs) {
                if (b < p0 || a >= p0 + n) continue;
                if (a > p0 && b >= p0 + n) { n = a - p0; break; }   // (cut: this pass ends before the picture)
                n = b - p0 + 1;
                e.span_lo = (int) a;
                e.span_hi = (int) b;
                break;
            }
            e.row_over.assign(tok_row.begin() + p0, tok_row.begin() + p0 + n);
            e.forward(ids.data() + p0, (int) n, (int) p0, p0 + n == ids.size());
            e.row_over.clear();
            e.span_lo = e.span_hi = -1;
            ctx_ids.insert(ctx_ids.end(), ids.begin() + p0, ids.begin() + p0 + n);
            ctx_img.resize(p0);
            ctx_img.insert(ctx_img.end(), tok_img.begin() + p0, tok_img.begin() + p0 + n);
            const double ms = (now_s() - t0) * 1e3;
            std::printf("PP %zu %zu %.0f %.1f %zu\n", p0 + n, ids.size(), ms, (p0 + n - from) / (ms / 1e3), from);
            std::fflush(stdout);
        }
        const double t1 = now_s();
        if (cancelled) {
            ctx_ids.clear();   // (a pass may have been cut: start over next time)
            ctx_img.clear();
            std::printf("DONE 0 %zu %.1f 0 cancel 0 0 0\n", ids.size(), (t1 - t0) * 1e3);
            std::fflush(stdout);
            continue;
        }
        int n_out = 0;
        const char* reason = "length";
        // the suffix drafter's history: the context (the prompt here), then each token the context takes
        const bool sfx_on = suffix_k > 0 && req_suffix != 0;
        if (sfx_on) {
            sfx.reset();
            sfx.append(ctx_ids.data(), ctx_ids.size());
        }
        bool sfx_round = false;   // (the drafts the last pass checked are the suffix drafter's)
        int sfx_match = 0;        // (the match they followed)
        const long sacc0 = e.s_accepted, sdr0 = e.s_drafted;
        std::vector<int> recent(ids.end() - std::min<size_t>(ids.size(), (size_t) std::max(pen_n, 0)), ids.end());
        std::vector<float> lg(e.c.n_vocab);
        // with the drafter: the last pass checked `drafts` after the token before them; row is the logits' row the
        // next token is picked from, j how many of the drafts the picks have kept so far
        std::vector<int> drafts;
        int row = e.last_row, j = 0;
        const long acc0 = e.m_accepted, dr0 = e.m_drafted;
        // a round runs from one pass decision to the next: its time and the tokens it committed go to the policy
        int pk = -1, pn0 = 0;
        double pr0 = 0;
        for (; n_out < max_new; ++n_out) {
            if (stop_flag) { reason = "cancel"; break; }
            const float* raw = e.h_logits + (size_t) row * e.c.n_vocab;
            int t;
            const bool pens = pen_n != 0 && (pen_rep != 1.0f || pen_freq != 0.0f || pen_pres != 0.0f);
            if (temp <= 0.0f && !pens) {
                t = e.argmax_row(row);   // (with the drafter the pass has a row per guess: the one this pick reads)
            } else {
                if (e.last_lite != 2) std::copy(raw, raw + e.c.n_vocab, lg.begin());
                if (pens) {
                    std::unordered_map<int, int> cnt;
                    for (int r : recent) ++cnt[r];
                    for (auto& [id, n] : cnt) {
                        float& v = lg[id];
                        v = v > 0 ? v / pen_rep : v * pen_rep;
                        v -= pen_freq * n + pen_pres;
                    }
                }
                if (temp <= 0.0f) {
                    t = (int) (std::max_element(lg.begin(), lg.end()) - lg.begin());
                } else {
                    // the 64 best, then top_k, min_p and top_p over them, softmax at the temperature
                    const int K = 64;   // (= Engine::kTopK, what the GPU sends back when the pass was lite)
                    std::vector<int> cand(K);
                    std::vector<float> cv(K);
                    if (e.last_lite == 2) {
                        const auto top = e.top_row(row);
                        for (int i = 0; i < K; ++i) { cv[i] = top[i].first; cand[i] = top[i].second; }
                    } else {
                        std::vector<int> all(e.c.n_vocab);
                        for (int i = 0; i < e.c.n_vocab; ++i) all[i] = i;
                        std::partial_sort(all.begin(), all.begin() + K, all.end(), [&](int a, int b) { return lg[a] > lg[b]; });
                        for (int i = 0; i < K; ++i) { cand[i] = all[i]; cv[i] = lg[all[i]]; }
                    }
                    int k = (top_k > 0 && top_k < K) ? top_k : K;
                    std::vector<double> pr(k);
                    double z = 0;
                    for (int i = 0; i < k; ++i) z += (pr[i] = std::exp(((double) cv[i] - cv[0]) / temp));
                    int keep = k;
                    if (min_p > 0) {
                        for (int i = 0; i < k; ++i)
                            if (pr[i] < min_p * pr[0]) { keep = std::max(1, i); break; }
                    }
                    if (top_p < 1.0f) {
                        double c = 0;
                        for (int i = 0; i < keep; ++i) {
                            c += pr[i] / z;
                            if (c >= top_p) { keep = i + 1; break; }
                        }
                    }
                    double zk = 0;
                    for (int i = 0; i < keep; ++i) zk += pr[i];
                    double r = std::uniform_real_distribution<double>(0.0, zk)(rng);
                    t = cand[keep - 1];
                    for (int i = 0; i < keep; ++i) {
                        if ((r -= pr[i]) <= 0) { t = cand[i]; break; }
                    }
                }
            }
            if (force_end) {                     // (the budget ran out at the last token: the answer starts here)
                t = (int) think_end;
                force_end = false;
            } else if (think_left > 0) {
                if (t == (int) think_end) think_left = 0;
                else if (--think_left == 0) force_end = true;
            }
            std::printf("T %d\n", t);
            std::fflush(stdout);
            if (pen_n != 0) {
                recent.push_back(t);
                if (pen_n > 0 && (int) recent.size() > pen_n) recent.erase(recent.begin());
            }
            if (is_eos(t)) { reason = "stop"; ++n_out; break; }
            if (n_out + 1 < max_new) {
                if ((int) ctx_ids.size() >= max_ctx) { reason = "length"; ++n_out; break; }
                if (j < (int) drafts.size() && t == drafts[j]) {   // (the guess the last pass ran: its KV is there)
                    ctx_ids.push_back(t);
                    row = ++j;
                    ++(sfx_round ? e.s_accepted : e.m_accepted);
                    continue;
                }
                const double rn = now_s();
                // (a round of the block's own guesses counts as one of all it may make)
                if (sfx_on && pr0 > 0 && (sfx_round || pk >= 0))
                    look.add(sfx_round, 1 + (sfx_round ? (int) drafts.size() : pk), j, sfx_match, (rn - pr0) * 1e3);
                if (e.m_log && pk > 0 && !sfx_round) {
                    std::fprintf(stderr, "gemma4: mtp round: %zu guesses, %.2f ms, %d tokens; chances", drafts.size(),
                                 (rn - pr0) * 1e3, n_out - pn0);
                    for (size_t i = 0; i < drafts.size() && i < 16; ++i) std::fprintf(stderr, " %.3f", e.m_ps[i]);
                    std::fputc('\n', stderr);
                }
                const bool mtp_now = e.mg || (e.nx && req_mtp != 0);
                const int kp = mtp_now ? mtp_k : 0;
                const int k = mtp_now ? std::min({kp, max_new - n_out - 2, max_ctx - (int) ctx_ids.size() - 1}) : 0;
                pk = k == kp ? kp : -1;   // (a round cut short by the budget is not measured)
                pr0 = rn;
                pn0 = n_out;
                // the suffix drafter (no MTP): the context's tokens it has not seen, then t, and its guesses after t
                int ks = 0;
                if (sfx_on) {
                    for (size_t q = sfx.size(); q < ctx_ids.size(); ++q) sfx.append((int32_t) ctx_ids[q]);
                    sfx.append((int32_t) t);   // (t joins ctx_ids below: the two stay one apart until then)
                    const int kmax = std::min({suffix_k, max_new - n_out - 2, max_ctx - (int) ctx_ids.size() - 1});
                    if (kmax >= 1) ks = look.pick(sfx.propose(kmax, sfx_buf.data()), sfx.last_match(), k + 1);
                    sfx_match = sfx.last_match();
                }
                sfx_round = ks > 0;
                if (ks > 0) {
                    drafts.assign(sfx_buf.begin(), sfx_buf.begin() + ks);
                    std::vector<int> v = drafts;
                    v.insert(v.begin(), t);
                    e.forward(v.data(), (int) v.size(), (int) ctx_ids.size(), true, true);
                    ++e.s_rounds;
                    e.s_drafted += ks;
                    row = j = 0;
                } else if (k >= 1) {
                    e.keep_hidden(row);
                    drafts = e.mtp_draft(t, (int) ctx_ids.size(), k);
                    std::vector<int> v = drafts;
                    v.insert(v.begin(), t);
                    e.forward(v.data(), (int) v.size(), (int) ctx_ids.size(), true, true);
                    ++e.m_rounds;
                    row = j = 0;
                } else {
                    drafts.clear();
                    e.forward(&t, 1, (int) ctx_ids.size(), true);
                    row = e.last_row;
                }
                ctx_ids.push_back(t);
            }
        }
        const double t2 = now_s();
        if (sfx_on && e.s_drafted > sdr0)
            std::fprintf(stderr, "gemma4: suffix %ld of %ld guesses kept\n", e.s_accepted - sacc0, e.s_drafted - sdr0);
        if (e.mtp_on()) {
            std::fprintf(stderr, "gemma4: mtp %ld of %ld guesses kept\n", e.m_accepted - acc0, e.m_drafted - dr0);
            e.mtp_prof_print(stderr);
        }
        if (stats_on) e.stats_print(stderr, (t2 - t1) * 1e3);
        std::printf("DONE %d %zu %.1f %.1f %s 0 0 0\n", n_out, ids.size(), (t1 - t0) * 1e3, (t2 - t1) * 1e3, reason);
        std::fflush(stdout);
        e.cache_check("after the answer");
        e.warm_save(false);
    }
    std::fflush(stdout);
    e.warm_save(true);
    std::_Exit(0);   // (the reader thread may still be blocked on stdin)
}
