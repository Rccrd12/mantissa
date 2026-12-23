// src/nemochonk/nemochonk_main.cu - mantissa-nemochonk: Mistral 5 Nano (mistralai/NemoChonk-Nano-95B-A7B-Preview) on one
// GPU, from a `nemochonk` GGUF (AtomicChat/NemoChonk-Nano-95B-A7B-Preview-GGUF's MXFP4_MOE).  The first engine for it:
// correctness before speed.  ref/nemochonk.py is the specification, op for op (held to llama.cpp PR 35028 by
// tests/nemochonk_ref_test.py); tests/nemochonk_ref_check.py holds this engine's logits (--dump) to the reference's.
//
//   * Every weight but the routed experts and the embedding on the GPU as the GGUF stores it (Q8_0, the router in F32),
//     multiplied by native_mmvq; the embedding's rows read on the host.
//   * The routed experts (MXFP4, 3.3 MB each, 14,336 of them) where the file maps them, and a cache of them in VRAM
//     (--cache-gb, the least recently used out): an expert not in it is copied in when a token picks it.  The OS keeps
//     what it can of the file in RAM; the rest comes from the SSD.
//   * A token at a time, the prompt included.  The router's top 10 picked on the host.  The attention layers' K / V in
//     F16, --max-context positions; past indexer.top_k positions each query reads only the 2048 keys the lightning
//     indexer scores highest (its keys kept beside, F16).  The DeltaProduct layers keep a 24 x 128 x 64 state and the
//     convolution's last 3 inputs.
//
//   mantissa-nemochonk --model M-00001-of-0000N.gguf --tokens 1,2,3|@FILE [--gen N] [--dump DIR] [--cache-gb G]
//   mantissa-nemochonk --model M.gguf --serve [--max-context N] [--cache-gb G] [--eos ID,..]
// --dump DIR: DIR/logits.f32 ([T][n_vocab], every position, prompt and generated) and DIR/tokens.txt.
// --serve: Mantissa's engine protocol (serve/server.py's StrataEngine): INFO / READY, then
// "GEN <max_new> [key=value ...] <ids>" in, "PP ...", "T <id>" and "DONE ..." out; PPL SKIP IDS for the first-load check.
#include "strata/artifact/dequant.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/artifact/hadamard.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "gemma4_cpu.hpp"
#include "file_read.hpp"
#include "read_ahead.hpp"
#include "strata/prefill/tile_groups.hpp"
#if defined(NEMO_MMQ)
#include "strata/prefill/moe_mmq.hpp"
#endif

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>
#if defined(__linux__)
#include <sys/sysinfo.h>
#endif
#endif
#include "strata/platform/power.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>

// NEMO_RAM_FREE: the mapped file's pages the GPU already holds leave the RAM first.  Windows gives each page the memory
// priority of the thread that brings it in, and hands the lowest ones to others first; a page taken out of the working
// set (VirtualUnlock on a page that isn't locked) goes to the standby list, still cached but the next to go.  So the
// dense weights are read at load, and an expert copied into the GPU's cache, at very low priority and dropped after:
// the RAM they held keeps the experts the CPU lane reads.  (SetProcessInformation / SetThreadInformation looked up at
// run time: information class 0 is the memory priority for both, 1 very low, 5 normal)
namespace ramfree {
#if defined(_WIN32)
using SetInfo = BOOL(WINAPI*)(HANDLE, int, LPVOID, DWORD);
inline SetInfo fn(const char* name) {
    return (SetInfo) (void*) GetProcAddress(GetModuleHandleA("kernel32.dll"), name);
}
#endif
inline void process_priority(bool low) {
#if defined(_WIN32)
    static const SetInfo f = fn("SetProcessInformation");
    ULONG mp = low ? 1 : 5;
    if (f) f(GetCurrentProcess(), 0, &mp, sizeof mp);
#else
    (void) low;
#endif
}
inline void thread_priority(bool low) {
#if defined(_WIN32)
    static const SetInfo f = fn("SetThreadInformation");
    ULONG mp = low ? 1 : 5;
    if (f) f(GetCurrentThread(), 0, &mp, sizeof mp);
#else
    (void) low;
#endif
}
inline void drop(const void* p, size_t n) {
    if (p == nullptr || n == 0) return;
#if defined(_WIN32)
    const uintptr_t a = (uintptr_t) p & ~(uintptr_t) 4095, b = ((uintptr_t) p + n + 4095) & ~(uintptr_t) 4095;
    VirtualUnlock((void*) a, b - a);   // (fails with ERROR_NOT_LOCKED, having taken the pages out all the same)
#else
    (void) p;
#endif
}
}  // namespace ramfree

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <functional>
#include <iostream>
#include <list>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <regex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "prompt_kernels.cuh"

namespace k = strata::kernels;

#define CK(x)                                                                                                \
    do {                                                                                                     \
        cudaError_t e_ = (x);                                                                                \
        if (e_ != cudaSuccess) {                                                                             \
            std::fprintf(stderr, "nemochonk: CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
            std::fflush(nullptr);                                                                            \
            std::_Exit(2);                                                                                   \
        }                                                                                                    \
    } while (0)

[[noreturn]] static void die(const std::string& m) {
    std::fprintf(stderr, "nemochonk: %s\n", m.c_str());
    std::printf("ERR %s\n", m.c_str());
    std::fflush(nullptr);
    std::_Exit(1);
}

static double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static constexpr int TB = 256;
static unsigned nblk(long n) { return (unsigned) ((n + TB - 1) / TB); }

// ---- kernels --------------------------------------------------------------------------------------------------------

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
// a block's sum (blockDim.x a multiple of 32, at most 1024); every thread gets it
__device__ float block_sum(float v) {
    __shared__ float red[32];
    __shared__ float total;
    v = warp_sum(v);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    __syncthreads();
    if (lane == 0) red[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float s = lane < nw ? red[lane] : 0.0f;
        s = warp_sum(s);
        if (lane == 0) total = s;
    }
    __syncthreads();
    return total;
}
__device__ float block_max(float v) {
    __shared__ float red[32];
    __shared__ float total;
    v = warp_max(v);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    __syncthreads();
    if (lane == 0) red[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float s = lane < nw ? red[lane] : -INFINITY;
        s = warp_max(s);
        if (lane == 0) total = s;
    }
    __syncthreads();
    return total;
}

__device__ __forceinline__ float relu2(float x) {   // relu(16 tanh(x / 16))^2: llama.cpp's build_relu_clamp, squared
    const float c = fmaxf(16.0f * tanhf(x * (1.0f / 16.0f)), 0.0f);
    return c * c;
}
__device__ __forceinline__ float silu(float x) { return x / (1.0f + expf(-x)); }

// the wide residual's read: y = rms(sum_s w_s streams_s) * norm  (one block)
// (blockIdx.y a token: its streams sst floats, its y yst floats after the one before)
__global__ void k_hc_read(const float* __restrict__ streams, int S, int n, const float* __restrict__ w,
                          const float* __restrict__ norm, float* __restrict__ y, float eps, size_t sst, size_t yst) {
    streams += blockIdx.y * sst;
    y += blockIdx.y * yst;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float v = 0.0f;
        for (int s = 0; s < S; ++s) v += w[s] * streams[(size_t) s * n + i];
        y[i] = v;
        ss += v * v;
    }
    const float r = rsqrtf(block_sum(ss) / n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) y[i] = y[i] * r * norm[i];
}

// the wide residual's write: streams_s = sum_k mix_sk streams_k + w_s u   (mix row-major [S][S])
__global__ void k_hc_write(float* __restrict__ streams, int S, int n, const float* __restrict__ mix,
                           const float* __restrict__ w, const float* __restrict__ u, size_t sst, size_t ust) {
    streams += blockIdx.y * sst;
    u += blockIdx.y * ust;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float old[4];
    for (int s = 0; s < S; ++s) old[s] = streams[(size_t) s * n + i];
    for (int s = 0; s < S; ++s) {
        float v = w[s] * u[i];
        for (int q = 0; q < S; ++q) v += mix[s * S + q] * old[q];
        streams[(size_t) s * n + i] = v;
    }
}

// RMS norm of each of `rows` rows of n (one block a row), times w when given
__global__ void k_rms_rows(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y, int n,
                           float eps, size_t ys = 0) {
    const float* xr = x + (size_t) blockIdx.x * n;
    float* yr = y + (size_t) blockIdx.x * (ys ? ys : (size_t) n);   // (ys: the output's row stride, n when 0)
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += xr[i] * xr[i];
    const float r = rsqrtf(block_sum(ss) / n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) yr[i] = xr[i] * r * (w ? w[i] : 1.0f);
}

// layer norm with weight and bias (one block)
__global__ void k_layernorm(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b,
                            float* __restrict__ y, int n, float eps, size_t xst = 0, size_t yst = 0) {
    x += blockIdx.y * xst;
    y += blockIdx.y * yst;
    float s = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += x[i];
    const float mu = block_sum(s) / n;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += (x[i] - mu) * (x[i] - mu);
    const float r = rsqrtf(block_sum(ss) / n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) y[i] = (x[i] - mu) * r * w[i] + b[i];
}

__global__ void k_relu2(float* x, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = relu2(x[i]);
}
// a generated token's router logits and latent into the host's mapped buffers (one launch where two copies took
// ~87 us of the host each under WDDM)
__global__ void k_to_host2(const float* __restrict__ a, float* __restrict__ ha, int na, const float* __restrict__ b,
                           float* __restrict__ hb, int nb) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < na) ha[i] = a[i];
    else if (i < na + nb) hb[i - na] = b[i - na];
}
__global__ void k_add(float* y, const float* x, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += x[i];
}
__global__ void k_axpy(float* y, const float* x, float a, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += a * x[i];
}
// a batch's columns tok[0..n) of q8_1 blocks (colb bytes each, a multiple of 4) gathered into dst
__global__ void k_gather_cols(const uint32_t* __restrict__ src, uint32_t* __restrict__ dst, const int* __restrict__ tok,
                              int n, int colw) {
    const long i = (long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long) n * colw) return;
    const int c = (int) (i / colw), j = (int) (i % colw);
    dst[i] = src[(long) tok[c] * colw + j];
}
// acc's rows tok[c] += w[c] * y's row c (each token once in tok: no two threads write one value)
__global__ void k_scatter_axpy(float* __restrict__ acc, const float* __restrict__ y, const int* __restrict__ tok,
                               const float* __restrict__ w, int n, int m) {
    const long i = (long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long) n * m) return;
    const int c = (int) (i / m), j = (int) (i % m);
    acc[(long) tok[c] * m + j] += w[c] * y[i];
}
// a group of experts' rows y into their tokens' sums: block b is token tok[b], its rows row[first[b]] .. in the experts'
// order, each added as k_scatter_axpy adds it (the same bits as an expert a launch, in that order)
__global__ void k_group_axpy(float* __restrict__ acc, const float* __restrict__ y, const int* __restrict__ tok,
                             const int* __restrict__ first, const int* __restrict__ row, const float* __restrict__ w, int m) {
    const int b = blockIdx.x, r0 = first[b], r1 = first[b + 1];
    float* a = acc + (long) tok[b] * m;
    for (int j = threadIdx.x; j < m; j += blockDim.x) {
        float v = a[j];
        for (int r = r0; r < r1; ++r) v += w[r] * y[(long) row[r] * m + j];
        a[j] = v;
    }
}
// cached experts side by side: slot sl[i] (-1: none) to place i of dst, 16 bytes a thread
struct Sl { int sl[32]; };
__global__ void k_gather_slots(const uint4* __restrict__ slots, uint4* __restrict__ dst, Sl from, size_t slot16,
                               size_t dst16, size_t used16) {
    const int sl = from.sl[blockIdx.y];
    if (sl < 0) return;
    const uint4* a = slots + (size_t) sl * slot16;
    uint4* d = dst + (size_t) blockIdx.y * dst16;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < used16; i += (size_t) gridDim.x * blockDim.x) d[i] = a[i];
}
// a token's GPU experts summed: y = w0 x0 + w1 x1 + ..., in that order, each product added as k_axpy adds it
// (one launch where k_axpy took k, and no memset: the same bits)
struct Wk { float w[16]; };
__global__ void k_combine(float* __restrict__ y, const float* __restrict__ x, Wk w, int k, int m) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= m) return;
    float a = 0.0f;
    for (int i = 0; i < k; ++i) a = fmaf(w.w[i], x[(long) i * m + j], a);
    y[j] = a;
}
__global__ void k_mul_silu(float* o, const float* g, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) o[i] *= silu(g[i]);
}
__global__ void k_mul(float* o, const float* w, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) o[i] *= w[i];
}
// o[i] *= w[i % m]: k_mul on each of n / m rows
__global__ void k_mul_rows(float* o, const float* w, int n, int m) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) o[i] *= w[i % m];
}

// y[r] = sum_i W[r][i] x[i], W f32 row-major [n_out][n_in]: a warp a row (the router, ffn_gate_inp, F32 in the GGUF)
// (blockIdx.y a token: its x n_in floats, its y n_out floats after the one before)
__global__ void k_mv_f32(const float* __restrict__ W, const float* __restrict__ x, float* __restrict__ y, int n_in,
                         int n_out) {
    x += (size_t) blockIdx.y * n_in;
    y += (size_t) blockIdx.y * n_out;
    const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= n_out) return;
    const float* w = W + (size_t) row * n_in;
    float s = 0.0f;
    for (int i = lane; i < n_in; i += 32) s += w[i] * x[i];
    s = warp_sum(s);
    if (lane == 0) y[row] = s;
}

// the DeltaProduct's short convolution, a token: out_c = silu(sum_j w_cj in_c(t - 3 + j)), the state the last 3 inputs
// (state [3][C], oldest first; w [C][4] as the GGUF's {4, C})
__global__ void k_conv_silu(const float* __restrict__ x, float* __restrict__ state, const float* __restrict__ w,
                            float* __restrict__ out, int C) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const float s0 = state[c], s1 = state[C + c], s2 = state[2 * C + c], xi = x[c];
    const float* wc = w + (size_t) c * 4;
    const float v = wc[0] * s0 + wc[1] * s1 + wc[2] * s2 + wc[3] * xi;
    state[c] = s1;
    state[C + c] = s2;
    state[2 * C + c] = xi;
    out[c] = silu(v);
}

// k_conv_silu for T tokens in order, a thread a channel: token t's input is q, k, v's rows t (nq | nk | nv wide), its
// output row t of out (C wide).  The same operations as T launches of k_conv_silu
__global__ void k_conv_silu_seq(const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
                                int nq, int nk, float* __restrict__ state, const float* __restrict__ w,
                                float* __restrict__ out, int C, int T) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int nv = C - nq - nk;
    float s0 = state[c], s1 = state[C + c], s2 = state[2 * C + c];
    const float* wc = w + (size_t) c * 4;
    for (int t = 0; t < T; ++t) {
        const float xi = c < nq ? q[(size_t) t * nq + c] : c < nq + nk ? k[(size_t) t * nk + c - nq]
                                                                       : v[(size_t) t * nv + c - nq - nk];
        const float val = wc[0] * s0 + wc[1] * s1 + wc[2] * s2 + wc[3] * xi;
        s0 = s1;
        s1 = s2;
        s2 = xi;
        out[(size_t) t * C + c] = silu(val);
    }
    state[c] = s0;
    state[C + c] = s1;
    state[2 * C + c] = s2;
}

// The gated DeltaProduct's recurrence, a token, one block a head (H blocks, DK = 128 key dims, DV = 64 value dims,
// R = 3 updates): the state S [DK][DV] decays by exp(g) once, then per update i: S += k_i (beta_i (v_i - S^T k_i))^T;
// the output S^T q / sqrt(DK).  q and the k_i L2-normed here.  mixed: the convolution's output, [q: H DK | k: R H DK |
// v: R H DV]; alpha [H], beta_lin [R][H] (before their activations).
template <int DK, int DV, int R>
__global__ void __launch_bounds__(256) k_gdp(const float* __restrict__ mixed, const float* __restrict__ alpha,
                                              const float* __restrict__ beta_lin, const float* __restrict__ dt_b,
                                              const float* __restrict__ a, float decay_min, float* __restrict__ state,
                                              float* __restrict__ out, int H, int T = 1, size_t mst = 0, size_t ast = 0,
                                              size_t bst = 0, size_t ost = 0) {
    // (T tokens in order, the state kept in shared memory between them: the same operations as T launches)
    const int h = blockIdx.x, tid = threadIdx.x;
    __shared__ float S[DK * DV];
    __shared__ float q[DK], kk[R][DK], vv[R][DV], delta[DV];
    __shared__ float scal[R + 1];
    float* Sg = state + (size_t) h * DK * DV;
    for (int i = tid; i < DK * DV; i += blockDim.x) S[i] = Sg[i];
    for (int t = 0; t < T; ++t, mixed += mst, alpha += ast, beta_lin += bst, out += ost) {
    __syncthreads();
    // q and k, L2-normed per head (llama.cpp's build_gdn_l2_norm: x / sqrt(sum x^2 + 1e-6))
    const float* qsrc = mixed + (size_t) h * DK;
    float ss = 0.0f;
    for (int i = tid; i < DK; i += blockDim.x) { q[i] = qsrc[i]; ss += q[i] * q[i]; }
    float qn = rsqrtf(block_sum(ss) + 1e-6f);
    for (int i = tid; i < DK; i += blockDim.x) q[i] *= qn;
    for (int r = 0; r < R; ++r) {
        const float* ksrc = mixed + (size_t) H * DK + (size_t) r * H * DK + (size_t) h * DK;
        float s2 = 0.0f;
        for (int i = tid; i < DK; i += blockDim.x) { kk[r][i] = ksrc[i]; s2 += kk[r][i] * kk[r][i]; }
        const float kn = rsqrtf(block_sum(s2) + 1e-6f);
        for (int i = tid; i < DK; i += blockDim.x) kk[r][i] *= kn;
        const float* vsrc = mixed + (size_t) H * DK * (1 + R) + (size_t) r * H * DV + (size_t) h * DV;
        for (int i = tid; i < DV; i += blockDim.x) vv[r][i] = vsrc[i];
    }
    if (tid == 0) {
        const float x = alpha[h] + dt_b[h];
        const float sp = x > 20.0f ? x : log1pf(expf(x));
        float g = sp * a[h];
        if (decay_min < 0.0f) g = fminf(fmaxf(g, decay_min), 0.0f);
        scal[R] = expf(g);
        for (int r = 0; r < R; ++r) scal[r] = 1.0f / (1.0f + expf(-beta_lin[r * H + h]));
    }
    __syncthreads();
    const float decay = scal[R];
    for (int i = tid; i < DK * DV; i += blockDim.x) S[i] *= decay;
    __syncthreads();
    // column j of S (DK values, stride DV) by a group of threads: 256 threads = 64 columns x 4 lanes
    const int j = tid >> 2, part = tid & 3;
    for (int r = 0; r < R; ++r) {
        float d = 0.0f;
        for (int i = part; i < DK; i += 4) d += S[i * DV + j] * kk[r][i];
        d += __shfl_xor_sync(0xffffffffu, d, 1);
        d += __shfl_xor_sync(0xffffffffu, d, 2);
        if (part == 0) delta[j] = (vv[r][j] - d) * scal[r];
        __syncthreads();
        for (int i = tid; i < DK * DV; i += blockDim.x) S[i] += kk[r][i / DV] * delta[i % DV];
        __syncthreads();
    }
    float o = 0.0f;
    for (int i = part; i < DK; i += 4) o += S[i * DV + j] * q[i];
    o += __shfl_xor_sync(0xffffffffu, o, 1);
    o += __shfl_xor_sync(0xffffffffu, o, 2);
    if (part == 0) out[(size_t) h * DV + j] = o * rsqrtf((float) DK);
    }
    __syncthreads();
    for (int i = tid; i < DK * DV; i += blockDim.x) Sg[i] = S[i];
}

__global__ void k_to_f16(const float* __restrict__ x, __half* __restrict__ y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2half(x[i]);
}

// attention scores, MQA (one K head): sc[h][p] = q_h . K_p * scale, -inf where keep (when given) is 0
// (blockIdx.y a token at n_pos + y: its q qst floats, keep kst bytes and sc sst floats after the one before; keep read
// only past keep_from positions)
__global__ void k_attn_scores(const float* __restrict__ q, const __half* __restrict__ K, const uint8_t* __restrict__ keep,
                              float* __restrict__ sc, int H, int D, int n_pos, float scale, size_t qst = 0, size_t kst = 0,
                              size_t sst = 0, int keep_from = 0) {
    n_pos += blockIdx.y;
    q += blockIdx.y * qst;
    sc += blockIdx.y * sst;
    keep = keep && n_pos > keep_from ? keep + blockIdx.y * kst : nullptr;
    const int p = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (p >= n_pos) return;
    const __half* kp = K + (size_t) p * D;
    if (keep && !keep[p]) {
        if (lane < H) sc[(size_t) lane * n_pos + p] = -INFINITY;
        return;
    }
    for (int h = 0; h < H; ++h) {
        const float* qh = q + (size_t) h * D;
        float s = 0.0f;
        for (int d = lane; d < D; d += 32) s += qh[d] * __half2float(kp[d]);
        s = warp_sum(s);
        if (lane == 0) sc[(size_t) h * n_pos + p] = s * scale;
    }
}
// softmax over a head's scores and the weighted sum of V: one block a head, a thread a value dim (D <= blockDim.x)
__global__ void k_attn_out(float* __restrict__ sc, const __half* __restrict__ V, float* __restrict__ out, int D, int n_pos,
                           size_t sst = 0, size_t ost = 0) {
    n_pos += blockIdx.y;
    out += blockIdx.y * ost;
    float* s = sc + blockIdx.y * sst + (size_t) blockIdx.x * n_pos;
    float m = -INFINITY;
    for (int p = threadIdx.x; p < n_pos; p += blockDim.x) m = fmaxf(m, s[p]);
    m = block_max(m);
    float z = 0.0f;
    for (int p = threadIdx.x; p < n_pos; p += blockDim.x) {
        const float e = s[p] == -INFINITY ? 0.0f : expf(s[p] - m);
        s[p] = e;
        z += e;
    }
    z = block_sum(z);
    __syncthreads();
    const int d = threadIdx.x;
    if (d < D) {
        float acc = 0.0f;
        for (int p = 0; p < n_pos; ++p) {
            const float e = s[p];
            if (e != 0.0f) acc += e * __half2float(V[(size_t) p * D + d]);
        }
        out[(size_t) blockIdx.x * D + d] = acc / z;
    }
}

// the positions a query reads, in order: past k positions the ones keep marks (k of them), else all of them.
// (blockIdx.x a token at n_pos + x: its keep kst bytes and idx ist ints after the one before)
__global__ void k_keep_idx(const uint8_t* __restrict__ keep, int n_pos, int k, int* __restrict__ idx, size_t kst = 0,
                           size_t ist = 0) {
    n_pos += blockIdx.x;
    idx += blockIdx.x * ist;
    if (n_pos <= k || keep == nullptr) {
        for (int i = threadIdx.x; i < n_pos && i < k; i += blockDim.x) idx[i] = i;
        return;
    }
    keep += blockIdx.x * kst;
    __shared__ uint32_t wsum[32];
    __shared__ int base;
    if (threadIdx.x == 0) base = 0;
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = (int) (blockDim.x >> 5);
    for (int c = 0; c < n_pos; c += blockDim.x) {
        const int i = c + threadIdx.x;
        const bool on = i < n_pos && keep[i];
        const unsigned bal = __ballot_sync(0xffffffffu, on);
        if (lane == 0) wsum[warp] = __popc(bal);
        __syncthreads();
        int before = base;
        for (int w = 0; w < warp; ++w) before += (int) wsum[w];
        before += __popc(bal & ((1u << lane) - 1u));
        if (on && before < k) idx[before] = i;
        __syncthreads();
        if (threadIdx.x == 0)
            for (int w = 0; w < nw; ++w) base += (int) wsum[w];
        __syncthreads();
    }
}
// k_attn_scores over the positions idx names (min(n_pos, k) of them): sc[h][j] = q_h . K_idx[j] * scale, a row of k
// a head
__global__ void k_attn_scores_idx(const float* __restrict__ q, const __half* __restrict__ K, const int* __restrict__ idx,
                                  float* __restrict__ sc, int H, int D, int n_pos, int k, float scale, size_t qst = 0,
                                  size_t ist = 0, size_t sst = 0) {
    n_pos += blockIdx.y;
    q += blockIdx.y * qst;
    idx += blockIdx.y * ist;
    sc += blockIdx.y * sst;
    const int cnt = min(n_pos, k);
    const int j = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (j >= cnt) return;
    const __half* kp = K + (size_t) idx[j] * D;
    for (int h = 0; h < H; ++h) {
        const float* qh = q + (size_t) h * D;
        float s = 0.0f;
        for (int d = lane; d < D; d += 32) s += qh[d] * __half2float(kp[d]);
        s = warp_sum(s);
        if (lane == 0) sc[(size_t) h * k + j] = s * scale;
    }
}
// k_attn_out over the positions idx names: the softmax of a head's row and the weighted sum of their V, in position
// order as k_attn_out sums them (only the softmax's denominator is added up in another grouping)
__global__ void k_attn_out_idx(float* __restrict__ sc, const __half* __restrict__ V, const int* __restrict__ idx,
                               float* __restrict__ out, int D, int n_pos, int k, size_t sst = 0, size_t ist = 0,
                               size_t ost = 0) {
    n_pos += blockIdx.y;
    out += blockIdx.y * ost;
    idx += blockIdx.y * ist;
    const int cnt = min(n_pos, k);
    float* s = sc + blockIdx.y * sst + (size_t) blockIdx.x * k;
    float m = -INFINITY;
    for (int j = threadIdx.x; j < cnt; j += blockDim.x) m = fmaxf(m, s[j]);
    m = block_max(m);
    float z = 0.0f;
    for (int j = threadIdx.x; j < cnt; j += blockDim.x) {
        const float e = s[j] == -INFINITY ? 0.0f : expf(s[j] - m);
        s[j] = e;
        z += e;
    }
    z = block_sum(z);
    __syncthreads();
    const int d = threadIdx.x;
    if (d < D) {
        float acc = 0.0f;
        for (int j = 0; j < cnt; ++j) {
            const float e = s[j];
            if (e != 0.0f) acc += e * __half2float(V[(size_t) idx[j] * D + d]);
        }
        out[(size_t) blockIdx.x * D + d] = acc / z;
    }
}
// A generated token's k_attn_out_idx in three steps, for the many SMs one block a head left idle (one KV head: every
// head reads the same V rows). k_softmax_rows: each head's row of scores turned into exp(s - max) in place, its sum in
// z[h]; k_pv_split: block (c, y) takes positions c * PV_CHUNK .. + PV_CHUNK and heads y * 8 .. + 8, each thread a
// column of V read once for those 8 heads, the chunk's sums in part[c][h][d]; k_pv_reduce adds the chunks in order.
// 281-375 us a call after a 4K prompt with one block a head.
constexpr int PV_CHUNK = 64;
__global__ void k_softmax_rows(float* __restrict__ sc, float* __restrict__ z, int k, int cnt) {
    float* s = sc + (size_t) blockIdx.x * k;
    float m = -INFINITY;
    for (int j = threadIdx.x; j < cnt; j += blockDim.x) m = fmaxf(m, s[j]);
    m = block_max(m);
    float t = 0.0f;
    for (int j = threadIdx.x; j < cnt; j += blockDim.x) {
        const float e = s[j] == -INFINITY ? 0.0f : expf(s[j] - m);
        s[j] = e;
        t += e;
    }
    t = block_sum(t);
    if (threadIdx.x == 0) z[blockIdx.x] = t;
}
__global__ void k_pv_split(const float* __restrict__ sc, const __half* __restrict__ V, const int* __restrict__ idx,
                           float* __restrict__ part, int D, int k, int cnt, int H) {
    __shared__ float sh[8][PV_CHUNK];
    __shared__ int si[PV_CHUNK];
    const int c = blockIdx.x, j0 = c * PV_CHUNK, n = min(PV_CHUNK, cnt - j0), hb = blockIdx.y * 8;
    for (int i = threadIdx.x; i < 8 * PV_CHUNK; i += blockDim.x) {
        const int hh = i / PV_CHUNK, j = i - hh * PV_CHUNK;
        sh[hh][j] = (j < n && hb + hh < H) ? sc[(size_t) (hb + hh) * k + j0 + j] : 0.0f;
    }
    for (int j = threadIdx.x; j < PV_CHUNK; j += blockDim.x) si[j] = j < n ? idx[j0 + j] : 0;
    __syncthreads();
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int j = 0; j < n; ++j) {
            const float v = __half2float(V[(size_t) si[j] * D + d]);
#pragma unroll
            for (int hh = 0; hh < 8; ++hh) acc[hh] += sh[hh][j] * v;
        }
#pragma unroll
        for (int hh = 0; hh < 8; ++hh)
            if (hb + hh < H) part[((size_t) c * H + hb + hh) * D + d] = acc[hh];
    }
}
__global__ void k_pv_reduce(const float* __restrict__ part, const float* __restrict__ z, float* __restrict__ out,
                            int nchunk, int H, int D) {
    const int h = blockIdx.x;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float acc = 0.0f;
        for (int c = 0; c < nchunk; ++c) acc += part[((size_t) c * H + h) * D + d];
        out[(size_t) h * D + d] = acc / z[h];
    }
}

// the lightning indexer's score of every key: sum_h relu(q_h . k_p) w_h (w prescaled)
__global__ void k_idx_scores(const float* __restrict__ q, const __half* __restrict__ K, const float* __restrict__ w,
                             float* __restrict__ sc, int H, int D, int n_pos, size_t qst = 0, size_t wst = 0,
                             size_t sst = 0) {
    n_pos += blockIdx.y;
    q += blockIdx.y * qst;
    w += blockIdx.y * wst;
    sc += blockIdx.y * sst;
    const int p = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (p >= n_pos) return;
    const __half* kp = K + (size_t) p * D;
    float tot = 0.0f;
    for (int h = 0; h < H; ++h) {
        float s = 0.0f;
        for (int d = lane; d < D; d += 32) s += q[(size_t) h * D + d] * __half2float(kp[d]);
        s = warp_sum(s);
        tot += fmaxf(s, 0.0f) * w[h];
    }
    if (lane == 0) sc[p] = tot;
}

// the indexer's top k on the GPU, as the host's nth_element did it: keep[p] = 1 for the k highest scores, ties by the
// lower position.  One block: a radix select over the scores' bits (8 bits a pass) finds the k-th score, then the
// scores equal to it are kept in position order until k.  No copy to the host and no wait.
__device__ __forceinline__ uint32_t f_key(float f) {
    if (f == 0.0f) f = 0.0f;   // (-0 and +0 compare equal)
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
// (blockIdx.x a token at n + x: its scores sst floats and keep kst bytes after the one before; nothing at k or fewer)
__global__ void k_topk_keep(const float* __restrict__ sc, int n, int k, uint8_t* __restrict__ keep, size_t sst = 0,
                            size_t kst = 0) {
    n += blockIdx.x;
    sc += blockIdx.x * sst;
    keep += blockIdx.x * kst;
    if (n <= k) return;
    __shared__ uint32_t hist[256];
    __shared__ uint32_t s_prefix, s_mask, s_need, s_base;
    if (threadIdx.x == 0) { s_prefix = 0; s_mask = 0; s_need = (uint32_t) k; }
    __syncthreads();
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = threadIdx.x; i < 256; i += blockDim.x) hist[i] = 0;
        __syncthreads();
        const uint32_t prefix = s_prefix, mask = s_mask;
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            const uint32_t key = f_key(sc[i]);
            if ((key & mask) == prefix) atomicAdd(&hist[(key >> shift) & 255u], 1u);
        }
        __syncthreads();
        if (threadIdx.x == 0) {   // the digit holding the need-th highest, from the top
            uint32_t need = s_need, d = 255;
            for (;; --d) {
                if (hist[d] >= need || d == 0) break;
                need -= hist[d];
            }
            s_need = need;
            s_prefix = prefix | (d << shift);
            s_mask = mask | (255u << shift);
        }
        __syncthreads();
    }
    const uint32_t thr = s_prefix, eq_keep = s_need;   // (keys above thr all kept; eq_keep of those equal to it)
    if (threadIdx.x == 0) s_base = 0;
    __syncthreads();
    for (int c = 0; c < n; c += blockDim.x) {
        const int i = c + threadIdx.x;
        const uint32_t key = i < n ? f_key(sc[i]) : 0u;
        const bool eq = i < n && key == thr;
        // this thread's rank among the equal ones of the chunk: warp ballots, then the warps before it
        const unsigned bal = __ballot_sync(0xffffffffu, eq);
        const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
        __shared__ uint32_t wsum[32];
        if (lane == 0) wsum[warp] = __popc(bal);
        __syncthreads();
        uint32_t before = s_base;
        for (int w = 0; w < warp; ++w) before += wsum[w];
        before += __popc(bal & ((1u << lane) - 1u));
        if (i < n) keep[i] = (uint8_t) (key > thr || (eq && before < eq_keep));
        __syncthreads();
        if (threadIdx.x == 0) {
            uint32_t tot = 0;
            for (int w = 0; w < (int) (blockDim.x >> 5); ++w) tot += wsum[w];
            s_base += tot;
        }
        __syncthreads();
    }
}

// ---- the model file ---------------------------------------------------------------------------------------------------

// A model in one GGUF file or split in several ("-00001-of-00002.gguf"): the metadata of the first, every part's
// tensors by name, each tensor's bytes in its own part's mapping.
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
                die(path + ": the first part of " + std::to_string(count) + " (a name ending -00001-of-" +
                    std::to_string(count) + ".gguf) opens the model");
            for (int i = 2; i <= count; ++i) {
                char num[16];
                std::snprintf(num, sizeof num, "%05d", i);
                parts_.push_back(std::make_unique<strata::GgufFile>(m[1].str() + num + m[3].str() + m[4].str() + m[5].str()));
            }
        }
        for (size_t i = 0; i < parts_.size(); ++i)
            for (const auto& t : parts_[i]->tensors()) {
                // some GGUFs write every shape with four dims, padded with trailing 1s: keep the real ones
                infos_.push_back(t);
                strata::TensorInfo& c = infos_.back();
                while (c.shape.size() > 1 && c.shape.back() == 1) c.shape.pop_back();
                if (!by_name_.emplace(c.name, &c).second) die(path + ": tensor " + c.name + " in two parts");
                part_of_[&c] = (int) i;
            }
    }
    const strata::TensorInfo* find(const std::string& name) const {
        auto it = by_name_.find(name);
        return it == by_name_.end() ? nullptr : it->second;
    }
    const uint8_t* tensor_data(const strata::TensorInfo& t) const { return parts_[part_of_.at(&t)]->tensor_data(t); }
    // where a tensor's bytes start in its part's file, and that file
    uint64_t file_pos(const strata::TensorInfo& t, std::string& path) const {
        const strata::GgufFile& f = *parts_[part_of_.at(&t)];
        path = f.path();
        return f.data_start() + t.offset;
    }
    const strata::MetaValue* get(const std::string& key) const { return parts_[0]->get(key); }
    bool get_full(const std::string& key, strata::MetaValue& v) const { return parts_[0]->get_full(key, v); }

private:
    std::vector<std::unique_ptr<strata::GgufFile>> parts_;
    std::deque<strata::TensorInfo> infos_;   // stable addresses
    std::unordered_map<std::string, const strata::TensorInfo*> by_name_;
    std::unordered_map<const strata::TensorInfo*, int> part_of_;
};

// a weight on the GPU, as the GGUF stores it
struct DW {
    const void* p = nullptr;
    int type = -1, n_in = 0, n_out = 0;
};

enum class Mixer { Gdp, Mqa };
enum class Ffn { None, Dense, Moe };

struct Layer {
    Mixer mixer = Mixer::Gdp;
    Ffn ffn = Ffn::None;
    const float *attn_norm = nullptr, *ffn_norm = nullptr, *pre_exp_norm = nullptr;
    const float *hc_attn_read = nullptr, *hc_attn_write = nullptr, *hc_attn_mix = nullptr;
    const float *hc_ffn_read = nullptr, *hc_ffn_write = nullptr, *hc_ffn_mix = nullptr, *hc_moe_read = nullptr;
    // GDP
    DW q, k, v, gate, o, alpha, beta;
    const float *conv_w = nullptr, *dt_b = nullptr, *ssm_a = nullptr, *ssm_norm = nullptr;
    float* conv_state = nullptr;   // [3][C]
    float* state = nullptr;        // [H][DK][DV]
    // MQA and its indexer
    DW iq_b, ik, iproj;
    const float *iq_norm = nullptr, *iq_norm_b = nullptr, *ik_norm = nullptr, *ik_norm_b = nullptr;
    __half *Kc = nullptr, *Vc = nullptr, *IKc = nullptr;
    // feed-forward
    DW up, down;                    // dense
    const float* router = nullptr;  // [n_expert][n_embd], F32
    std::vector<float> bias;        // exp_probs_b, on the host (the picks are made there)
    DW lat_down, lat_up, sh_up, sh_down;
    const float* routed_norm = nullptr;
    const uint8_t *host_up = nullptr, *host_dn = nullptr;   // the experts where the file maps them
    int up_type = -1, dn_type = -1, n_ff_exp = 0;
    size_t grp_bytes = 0;   // from an expert to the next in the ring, whole blocks of both types; 0: none is found
    // Gyro's files store the experts' rows rotated: the signs of the input each product then wants rotated (nullptr:
    // plain weights), on the GPU, and the down's on the host for the CPU lane
    const float *up_signs = nullptr, *dn_signs = nullptr, *dn_signs_h = nullptr;
    size_t up_bytes = 0, dn_bytes = 0;
    bool no_cache = false;
    bool pinned = false;   // (host_up and host_dn page-locked where they are: the GPU copies from them, see NEMO_PIN_GB)
    int tier_file = -1;                    // the RAM tier: the experts' file (-1: not in the tier) and where they start in it
    uint64_t up_foff = 0, dn_foff = 0;
    float *snap_state[3] = {}, *snap_conv[3] = {};   // (MTP: the recurrence after each of a check's first tokens)   // (the MTP head's experts: always the CPU lane, their slots would be another size)
    // the MTP head (nextn): its two inputs' norms, their projection, its output norm
    DW eh_proj;
    const float *enorm = nullptr, *hnorm = nullptr, *head_norm = nullptr;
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

// ---- the RAM tier ----------------------------------------------------------------------------------------------------
// The experts the CPU lane reads, kept in the process's own memory and read into it straight from the SSD, as the Qwen4
// engine's RAM tier does (src/core/expert_source.cpp).  Read through the mapped file, a missing expert came in 4 KB
// page faults one after another (~300 MB/s on the laptop) and Windows' file cache, not the engine, chose what stayed;
// here a miss is two large unbuffered reads (FILE_FLAG_NO_BUFFERING / O_DIRECT, no second copy in the file cache), many
// at once on their own threads, and the slots follow the routing (CLOCK: the least recently routed expert goes first).
// A slot holds an expert's up and down matrices, each read rounded out to 4 KB in place, the data at its offset in it.
class ExpertTier {
public:
    struct LayerInfo { int file = -1; uint64_t up_off = 0, dn_off = 0; size_t up_bytes = 0, dn_bytes = 0; const uint8_t *map_up = nullptr, *map_dn = nullptr; };
    enum Prio { Now = 0, Soon = 1, Later = 2 };   // the lane waits for it / a guess at the next layer / warming

    ~ExpertTier() {
        {
            std::lock_guard<std::mutex> lk(m_);
            stop_ = true;
        }
        cv_.notify_all();
        for (auto& t : io_) t.join();
    }
    // budget in bytes; files the experts' files; one entry a layer; reads of chunk bytes at most (an expert's matrix
    // in up to 16 pieces, so one expert's reads go to several readers at once)
    bool init(size_t budget, const std::vector<std::string>& files, std::vector<LayerInfo> layers, int n_expert, int n_io,
              size_t chunk) {
        files_ = files;
        ly_ = std::move(layers);
        n_expert_ = n_expert;
        size_t mu = 0, md = 0, total = 0;
        for (const auto& l : ly_)
            if (l.file >= 0) {
                mu = std::max(mu, l.up_bytes);
                md = std::max(md, l.dn_bytes);
                total += (size_t) n_expert * (l.up_bytes + l.dn_bytes);
            }
        if (mu == 0) return false;
        up_span_ = round4k(mu) + 4096;
        slot_sz_ = up_span_ + round4k(md) + 4096;
        chunk_ = std::max(round4k(std::max(chunk, std::max(up_span_, slot_sz_ - up_span_) / 16)), (size_t) 4096);
        n_slots_ = (int) std::min(budget / slot_sz_, total / std::max<size_t>(1, mu + md) + 1);
        if (n_slots_ < 64) return false;
        const size_t bytes = (size_t) n_slots_ * slot_sz_;
#if defined(_WIN32)
        base_ = (uint8_t*) VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
#else
        void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        base_ = p == MAP_FAILED ? nullptr : (uint8_t*) p;
#endif
        if (base_ == nullptr) return false;
        slot_of_.assign(ly_.size() * (size_t) n_expert, -1);
        key_of_.assign(n_slots_, -1);
        word_.reset(new std::atomic<uint64_t>[n_slots_]);
        st_.reset(new std::atomic<uint32_t>[n_slots_]);
        pin_.reset(new std::atomic<int>[n_slots_]);
        for (int i = 0; i < n_slots_; ++i) { word_[i].store(0); st_[i].store(0); pin_[i].store(0); }
        ref_.assign(n_slots_, 0);
        busy_.assign(n_slots_, 0);
        for (int i = 0; i < n_io; ++i) io_.emplace_back([this] { io_loop(); });
        on_ = true;
        return true;
    }
    bool on() const { return on_; }
    bool has(int li) const { return on_ && li >= 0 && li < (int) ly_.size() && ly_[li].file >= 0; }
    int slots() const { return n_slots_; }
    size_t bytes() const { return (size_t) n_slots_ * slot_sz_; }
    size_t chunk() const { return chunk_; }
    const char* how() const { return direct_ ? "unbuffered" : "buffered"; }

    // a new round of wants: the slots wanted in it are not given to another expert until the next
    void begin() { ++epoch_; }
    // expert e of layer li wanted at priority p (Later: only into a free slot): its slot, the reads it lacks queued
    // in ups / dns (submit() sends them), -1 when no slot can take it (the mapped file then)
    int want(int li, int e, Prio p, std::vector<int>& ups, std::vector<int>& dns) {
        const size_t key = (size_t) li * n_expert_ + e;
        int s = slot_of_[key];
        if (s >= 0) {
            ref_[s] = 1;
            busy_[s] = epoch_;
            const uint32_t full = full_mask(li);
            if (p < Later && st_[s].load(std::memory_order_acquire) != full) {
                // (reads asked at a lower priority and not taken yet: asked again in front)
                const uint32_t w = (uint32_t) word_[s].load(std::memory_order_acquire);
                if ((w & 0xFFFFu) != (full & 0xFFFFu)) ups.push_back(s);
                if ((w & 0xFFFF0000u) != (full & 0xFFFF0000u)) dns.push_back(s);
            }
            if (p == Now) ++hits_;
            return s;
        }
        if (p == Later && used_ >= n_slots_) return -1;
        s = victim();
        if (s < 0) return -1;
        if (key_of_[s] >= 0) slot_of_[key_of_[s]] = -1;
        const uint64_t gen = (word_[s].load() >> 32) + 1;
        st_[s].store(0, std::memory_order_relaxed);
        key_of_[s] = (int) key;
        word_[s].store(gen << 32, std::memory_order_release);
        slot_of_[key] = s;
        ref_[s] = 1;
        busy_[s] = epoch_;
        ups.push_back(s);
        dns.push_back(s);
        if (p == Now) ++misses_;
        else if (p == Soon) ++guessed_;
        return s;
    }
    void submit(const std::vector<int>& ups, const std::vector<int>& dns, Prio p) {
        if (ups.empty() && dns.empty()) return;
        {
            std::lock_guard<std::mutex> lk(m_);
            auto& q = q_[p];
            for (int part = 0; part < 2; ++part)
                for (int s : part == 0 ? ups : dns) {
                    const uint64_t gen = word_[s].load(std::memory_order_acquire) >> 32;
                    const int n = n_chunks(key_of_[s] / n_expert_, part);
                    for (int c = 0; c < n; ++c) q.push_back({s, part * 16 + c, gen});
                }
        }
        cv_.notify_all();
    }
    // a slot's matrices, waited for until read
    const uint8_t* up(int s) {
        const int key = key_of_[s];
        const LayerInfo& l = ly_[key / n_expert_];
        wait(s, full_mask(key / n_expert_) & 0xFFFFu);
        return base_ + (size_t) s * slot_sz_ + (l.up_off + (uint64_t) (key % n_expert_) * l.up_bytes) % 4096;
    }
    const uint8_t* dn(int s) {
        const int key = key_of_[s];
        const LayerInfo& l = ly_[key / n_expert_];
        wait(s, full_mask(key / n_expert_) & 0xFFFF0000u);
        return base_ + (size_t) s * slot_sz_ + up_span_ + (l.dn_off + (uint64_t) (key % n_expert_) * l.dn_bytes) % 4096;
    }
    // a whole read slot, for a copy elsewhere (an admission to the GPU): -1 if it isn't read yet; pinned until unpin
    int ready_slot(int li, int e) {
        const int s = slot_of_[(size_t) li * n_expert_ + e];
        if (s < 0 || st_[s].load(std::memory_order_acquire) != full_mask(li)) return -1;
        pin_[s].fetch_add(1);
        return s;
    }
    void unpin(int s) { pin_[s].fetch_sub(1); }
    // the counters: lookups found, read, guessed ahead, bytes read, time the readers and the lane spent
    long hits_ = 0, misses_ = 0, guessed_ = 0;
    std::atomic<long long> rd_bytes{0}, wait_ns{0}, rd_ns{0};
    std::atomic<long> rd_fail{0};

private:
    struct Job { int s, piece; uint64_t gen; };   // piece: part * 16 + chunk
    static size_t round4k(size_t n) { return (n + 4095) / 4096 * 4096; }
    // a matrix's read: from a0 (4 KB below its start), need bytes, in n_chunks pieces of chunk_
    void span(int li, int part, int e, uint64_t& off, uint64_t& a0, size_t& need) const {
        const LayerInfo& l = ly_[li];
        const size_t len = part == 0 ? l.up_bytes : l.dn_bytes;
        off = (part == 0 ? l.up_off : l.dn_off) + (uint64_t) e * len;
        a0 = off / 4096 * 4096;
        need = (size_t) (off + len - a0);
    }
    int n_chunks(int li, int part) const {
        const LayerInfo& l = ly_[li];
        const size_t len = part == 0 ? l.up_bytes : l.dn_bytes;
        return (int) std::min<size_t>(16, (round4k(len) + 4096 + chunk_ - 1) / chunk_);
    }
    uint32_t full_mask(int li) const {
        const int nu = n_chunks(li, 0), nd = n_chunks(li, 1);
        return (uint32_t) ((1u << nu) - 1) | (uint32_t) (((1u << nd) - 1) << 16);
    }
    int victim() {
        if (used_ < n_slots_) return used_++;
        for (int k = 0; k < 3 * n_slots_; ++k) {
            const int s = hand_;
            hand_ = (hand_ + 1) % n_slots_;
            if (busy_[s] == epoch_ || pin_[s].load() > 0) continue;
            if (st_[s].load(std::memory_order_acquire) != full_mask(key_of_[s] / n_expert_)) continue;
            if (ref_[s]) { ref_[s] = 0; continue; }
            return s;
        }
        return -1;
    }
    void wait(int s, uint32_t mask) {
        if ((st_[s].load(std::memory_order_acquire) & mask) == mask) return;
        const auto t0 = std::chrono::steady_clock::now();
        while ((st_[s].load(std::memory_order_acquire) & mask) != mask) std::this_thread::yield();
        wait_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
    }
    void io_loop() {
        // (a handle a thread: reads on one synchronous handle wait for each other)
        std::vector<intptr_t> h(files_.size(), -1);
        std::vector<uint8_t> opened(files_.size(), 0);
        for (;;) {
            Job j;
            {
                std::unique_lock<std::mutex> lk(m_);
                cv_.wait(lk, [&] { return stop_ || !q_[0].empty() || !q_[1].empty() || !q_[2].empty(); });
                if (stop_) break;
                auto& q = !q_[0].empty() ? q_[0] : !q_[1].empty() ? q_[1] : q_[2];
                j = q.front();
                q.pop_front();
            }
            const uint64_t bit = 1ull << j.piece;
            uint64_t w = word_[j.s].load(std::memory_order_acquire);
            bool mine = false;
            while ((w >> 32) == j.gen && !(w & bit))
                if (word_[j.s].compare_exchange_weak(w, w | bit, std::memory_order_acq_rel)) { mine = true; break; }
            if (!mine) continue;
            const int key = key_of_[j.s];   // (fixed while the slot is being read: a slot is given away only once read)
            const int li = key / n_expert_, e = key % n_expert_, part = j.piece / 16, c = j.piece % 16;
            const LayerInfo& l = ly_[li];
            uint64_t off, a0;
            size_t need;
            span(li, part, e, off, a0, need);
            const size_t c0 = (size_t) c * chunk_;
            if (c0 < need) {
                const size_t cn = std::min(need - c0, chunk_), n = round4k(cn);
                uint8_t* dst = base_ + (size_t) j.s * slot_sz_ + (part == 0 ? 0 : up_span_) + c0;
                if (!opened[l.file]) { opened[l.file] = 1; h[l.file] = open_file(files_[l.file]); }
                const auto t0 = std::chrono::steady_clock::now();
                if (h[l.file] == -1 || !read_at(h[l.file], dst, n, a0 + c0, cn)) {
                    rd_fail.fetch_add(1);
                    // (the same bytes from the mapping: the piece's part of the matrix, and of the 4 KB around it)
                    const size_t len = part == 0 ? l.up_bytes : l.dn_bytes;
                    const uint8_t* src = (part == 0 ? l.map_up : l.map_dn) + (size_t) e * len;
                    const size_t lo = std::max(c0, (size_t) (off - a0)), hi = std::min(c0 + cn, (size_t) (off - a0) + len);
                    if (hi > lo) std::memcpy(base_ + (size_t) j.s * slot_sz_ + (part == 0 ? 0 : up_span_) + lo, src + (lo - (off - a0)), hi - lo);
                }
                rd_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
                rd_bytes += (long long) n;
            }
            st_[j.s].fetch_or((uint32_t) bit, std::memory_order_release);
        }
        for (size_t i = 0; i < h.size(); ++i)
            if (h[i] != -1) {
#if defined(_WIN32)
                CloseHandle((HANDLE) h[i]);
#else
                ::close((int) h[i]);
#endif
            }
    }
    intptr_t open_file(const std::string& path) {
#if defined(_WIN32)
        HANDLE f = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING, nullptr);
        if (f == INVALID_HANDLE_VALUE) {
            direct_ = false;
            f = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr);
        }
        return f == INVALID_HANDLE_VALUE ? -1 : (intptr_t) f;
#else
        int fd = -1;
#if defined(O_DIRECT)
        fd = ::open(path.c_str(), O_RDONLY | O_DIRECT);
#endif
        if (fd < 0) { direct_ = false; fd = ::open(path.c_str(), O_RDONLY); }
        return fd;
#endif
    }
    // n bytes (a multiple of 4 KB) at offset a0 into dst; at least need of them (the file may end before n)
    static bool read_at(intptr_t h, uint8_t* dst, size_t n, uint64_t a0, size_t need) {
        size_t got = 0;
        while (got < need) {
#if defined(_WIN32)
            OVERLAPPED ov{};
            const uint64_t o = a0 + got;
            ov.Offset = (DWORD) o;
            ov.OffsetHigh = (DWORD) (o >> 32);
            DWORD r = 0;
            if (!ReadFile((HANDLE) h, dst + got, (DWORD) (n - got), &r, &ov) || r == 0) return false;
#else
            const ssize_t r = ::pread((int) h, dst + got, n - got, (off_t) (a0 + got));
            if (r <= 0) return false;
#endif
            got += (size_t) r;
        }
        return true;
    }

    bool on_ = false, direct_ = true, stop_ = false;
    std::vector<std::string> files_;
    std::vector<LayerInfo> ly_;
    int n_expert_ = 0, n_slots_ = 0, used_ = 0, hand_ = 0;
    size_t slot_sz_ = 0, up_span_ = 0, chunk_ = 0;
    uint8_t* base_ = nullptr;
    std::vector<int> slot_of_, key_of_;
    std::unique_ptr<std::atomic<uint64_t>[]> word_;   // the slot's generation << 32 | the pieces a reader took (up 0-15, down 16-31)
    std::unique_ptr<std::atomic<uint32_t>[]> st_;     // the pieces read
    std::unique_ptr<std::atomic<int>[]> pin_;
    std::vector<uint8_t> ref_;
    std::vector<uint32_t> busy_;
    uint32_t epoch_ = 0;
    std::vector<std::thread> io_;
    std::mutex m_;
    std::condition_variable cv_;
    std::deque<Job> q_[3];
};

// The buffers whose size follows the tokens at hand (Engine::carve lays them out).  Two sets: one of SMALL_T rows for a
// generated token, its own memory, and a prompt pass's, in the expert cache's last slots while the prompt lasts
// (Engine::lend_for) - half a gigabyte that the answer's experts have back
struct RowBufs {
    int TMAX = 16, RMAX = 16;   // the rows of a dense product, of an expert's
    float *streams_b = nullptr, *sc_b = nullptr, *y_b = nullptr, *f_b = nullptr, *lat_b = nullptr, *acc_b = nullptr,
          *dcpu_b = nullptr;
    float *x_b = nullptr, *mix_b = nullptr, *bq = nullptr, *bk = nullptr, *bv = nullptr, *ba = nullptr, *bb = nullptr,
          *bg = nullptr, *bo = nullptr, *bup = nullptr;   // (the batched projections' inputs and outputs)
    float *hid_b = nullptr, *m_e = nullptr, *m_cat = nullptr, *m_h0 = nullptr, *m_h1 = nullptr, *m_out = nullptr;   // (MTP)
    // a prompt's mixers: the convolution's output for conv_tok tokens; the attention's scratch
    float* t_conv = nullptr;
    int conv_tok = 0;
    void* p_attn = nullptr;
    size_t p_attn_bytes = 0;
    // a prompt's experts (moe_grouped): n_ring of them on the GPU at a time, copied in or waiting to run
    int n_ring = 0;
    uint8_t *ring = nullptr, *g_qall = nullptr, *g_qg = nullptr, *g_q3 = nullptr;
    float *g_t3 = nullptr, *g_t4 = nullptr, *g_w = nullptr;
    int *g_tok = nullptr, *g_grp = nullptr;   // (g_grp: each group's bounds, tokens, first rows and rows)
    uint8_t *mq_x = nullptr, *mq_h = nullptr;   // an expert's tokens, then its hidden rows, as MMQ's q8_1 blocks
    uint8_t* tq_q8 = nullptr;                   // (Gyro's: a matrix written out as Q8_0 for them)
};

struct Engine : RowBufs {
    std::unique_ptr<Gguf> g;
    cudaStream_t s = nullptr;
    // the model's sizes
    int E = 0, n_layer = 0, n_head = 0, head = 0, n_vocab = 0, n_stream = 3;
    int H = 0, DK = 0, DV = 0, R = 3, C = 0;          // DeltaProduct: heads, key / value dims, updates, conv channels
    int n_expert = 0, n_used = 0, latent = 0;
    int idx_heads = 0, idx_dim = 0, idx_top_k = 0;
    bool host_topk = env_on("NEMO_HOST_TOPK", false);   // (=1: the indexer's top k on the host, as before - an A/B arm)
    float eps = 1e-5f, ln_eps = 1e-6f, decay_min = 0.0f, w_scale = 1.0f;
    bool w_norm = true, bias_on_logits = false;
    std::vector<Layer> L;
    DW head_w;
    const float *out_norm = nullptr, *hc_head_read = nullptr;
    const strata::TensorInfo* embd = nullptr;
    int max_ctx = 8192;
    size_t vram_weights = 0;
    // activations
    float *streams = nullptr, *x = nullptr, *y = nullptr, *sc_in = nullptr, *mix = nullptr, *f = nullptr;
    float *t1 = nullptr, *t2 = nullptr, *t3 = nullptr, *t4 = nullptr, *t5 = nullptr, *lat = nullptr, *acc = nullptr;
    float *logits = nullptr, *scores = nullptr, *iscores = nullptr;
    uint8_t* keep = nullptr;
    // NEMO_ATTN_IDX (default on): attention over the indexer's top k positions only, listed in order (a_idx), instead
    // of over every position with the others masked - the same sums but the softmax's denominator
    bool attn_idx = true;
    int* a_idx = nullptr;
    float *pv_z = nullptr, *pv_part = nullptr;   // (a generated token's indexed attention: k_pv_split)
    void* q8 = nullptr;
    std::vector<float> h_logits, h_iscores, h_router;
    std::vector<uint8_t> h_keep;
    int pos = 0;   // the positions the caches hold
    // the expert cache: slots of up + down, the least recently used out
    uint8_t* slots = nullptr;
    size_t slot_bytes = 0;
    int n_slots = 0, n_moe = 0;   // (n_moe: the layers with experts)
    std::vector<int> slot_key;                       // (layer << 16 | expert) a slot holds, -1 none
    std::vector<uint64_t> slot_used;
    std::unordered_map<int, int> slot_of;
    uint64_t tick = 0;
    long hits = 0, misses = 0, cpu_experts = 0, staged_experts = 0;
    ExpertTier tier;                       // the experts the lane reads, in our own RAM (NEMO_TIER=0: the mapped file)
    std::vector<std::string> tier_files;
    // the CPU lane: an expert the cache doesn't hold is computed by the CPU from the mapped file (RAM, or the SSD
    // through the page cache) while the GPU runs the cached ones; the cache takes in at most admit_max of them a token,
    // the ones picked more often than the slot they replace (freq: picks per layer and expert)
    std::unique_ptr<g4cpu::Pool> pool;
    bool lane = false, cpu_lane = true;
    int admit_max = 16, admit_left = 0;   // (NEMO_ADMIT: 16 against 8 +1-2% after a 4K prompt, 32 no more)
    std::vector<uint32_t> freq;
    // a batch's tokens (step_batch): their streams and the MoE's inputs and outputs, on the GPU and (pinned) the host.
    // A prompt goes in passes of up to PMAX tokens (NEMO_BATCH): each layer's experts once for all of them, so an expert
    // is copied once a pass; the rest of the layer TMAX tokens at a time (rows_cfg, NEMO_ROWS), whose buffers take 3 times
    // the VRAM a token, and an expert's products on up to RMAX rows (group_rows_cfg, NEMO_GROUP_ROWS)
    int PMAX = 16, rows_cfg = 16, group_rows_cfg = 16;
    float *h_router_b = nullptr, *h_lat_b = nullptr, *h_acc_b = nullptr;
    bool mapped = false;
    float *m_router_b = nullptr, *m_lat_b = nullptr, *m_acc_b = nullptr;   // (their device addresses, when mapped)
    std::vector<int> pick_rank;   // [t][expert]: where the token's picks put it
    // a batch's experts that several of its tokens picked and the cache doesn't hold: copied once into a staging
    // slot and run on the GPU for all those tokens (a copy costs about what the CPU lane takes for one token)
    uint8_t* stage = nullptr;
    int n_stage = 0, stage_min = 3;
    // the same split for the layers page-locked where the file maps them (NEMO_PIN_GB), a pass of up to GRAPH_T tokens:
    // the GPU copies far_pct percent of the lane's experts (at most n_far) straight from there on s_in, no thread and no
    // second copy in RAM, and runs them after the cached ones; the copies then feed the cache too.
    // NEMO_PIN_SPLIT, NEMO_PIN_SPLIT_MAX; 0: off
    int far_pct = 0, n_far = 0;
    uint8_t* far_d = nullptr;
    float* far_acc = nullptr;
    cudaEvent_t ev_far = nullptr;
    long far_experts = 0;
    bool lane_early = true;   // the lane's workers start before the host launches the cached experts (NEMO_LANE_EARLY)
    // a generated token's split (T = 1): while the CPU lane computes its experts, split_pct percent of them (at most
    // n_split) go to the GPU instead, which waits on the lane otherwise: a thread of their own copies each from the
    // mapped file into a pinned buffer, then over PCIe, and runs it on stream s2.  NEMO_SPLIT=0: off
    int split_pct = 0, n_split = 0;
    // a generated token's cached experts (T = 1): their up products in one MMQ launch over the slots, their down
    // products in another, where native_mmvq took a launch for each (NEMO_GEN_MMQ=1; off by default: the launch over
    // every slot took ~177 us against ~4.5 us a native_mmvq launch, a tie in tok/s)
    bool gen_mmq = false;
    bool multi_mv = true;   // NEMO_MULTI_MV=0: a native_mmvq launch an expert (else one for all of a token's)
    int32_t *g1_bnd = nullptr, *h1_bnd = nullptr, *g1_zero = nullptr;
    long gen_mmq_layers = 0;
    cudaStream_t s2 = nullptr;
    cudaEvent_t ev_split = nullptr;
    uint8_t *split_d = nullptr, *split_h = nullptr, *split_q = nullptr, *split_q3 = nullptr;
    float *split_t3 = nullptr, *split_t4 = nullptr, *split_acc = nullptr;
    long split_experts = 0;
    double t_split_join = 0;
    // a long batch (more than GROUP_FROM tokens: a prompt): each expert run once on the GPU for all its tokens, the
    // ones the cache doesn't hold copied through a ring of slots; those only a token or two picked go to the CPU lane
    static constexpr int GROUP_FROM = 16;
    float* h_gw = nullptr;
    int* h_gtok = nullptr;
    // a long batch's experts group_n at a time: side by side in the ring, their up products in one MMQ launch, their
    // down products in another, their tokens' sums in one more.  An expert has ~40 of a 2,048-token batch's tokens: its
    // own launches left most of the GPU idle, ~8 of them an expert, 57,000 experts in an 8K prompt.  NEMO_GROUP; 1: an
    // expert at a time, as before
    int group_n = 8;
    bool tile_plan = env_int("NEMO_TILE_PLAN", 1, 0, 1) != 0;   // the experts of a launch alike in tokens (tile_groups.hpp)
    bool tile_sort = env_int("NEMO_TILE_SORT", 1, 0, 1) != 0;   // ... the copied ones too, out of the file's order
    int* h_grp = nullptr;
    size_t ring_slot = 0;                     // (a place of the ring: the widest layer's grp_bytes)
    // The ring's places. A long pass runs a layer's mixer for ~0.1 s while the host reads that layer's experts: with 32
    // places it filled them and waited, then the GPU waited for the other 400. Where the cache lends the room, a pass of
    // RING_FROM tokens or more has one for every expert of a layer (ring_most: what fits), a shorter one RING_FEW.
    // NEMO_RING: the places, whatever the pass
    static constexpr int RING_FROM = 1024, RING_FEW = 32;
    int ring_cfg = 0, ring_most = RING_FEW, ring_min = 3;
    int ring_for(int T) const { return ring_cfg > 0 ? ring_cfg : T >= RING_FROM ? ring_most : RING_FEW; }
    // (Windows sends the GPU its commands in batches, when they are many or something waits for one: a group's copies and
    // products, asked for by a query, leave as soon as they are queued.  NEMO_FLUSH=0: when the driver decides)
    bool flush = true;
    void send(cudaStream_t st) {
        if (flush && st) cudaStreamQuery(st);
    }
    // (the ring's copies go through pinned bounce buffers, filled from the mapped file by n_fill threads (4: 72 tok/s against 66 with 2 on a 663-token prompt) ahead of
    // the GPU: a copy straight from the map was synchronous, about 5 GB/s)
    uint8_t* bounce = nullptr;
    int n_bounce = 0, n_fill = 8;   // (8: 4K prompt 255-301 tok/s against 205-208 with 4, batch 2048)
    // (read from the file rather than copied from its map, a page fault every 4 KB: file_read.hpp.  NEMO_FILL_READ=0: copied)
    nemo::FileReads fill_rd;
    // expert e of layer l into h, its up matrix and then its down one, by thread t of them
    void fill_expert(int t, const Layer& l, int e, uint8_t* h) {
        if (l.tier_file >= 0 && fill_rd.read(t, l.tier_file, l.up_foff + (uint64_t) e * l.up_bytes, h, l.up_bytes) &&
            fill_rd.read(t, l.tier_file, l.dn_foff + (uint64_t) e * l.dn_bytes, h + l.up_bytes, l.dn_bytes))
            return;
        std::memcpy(h, l.host_up + (size_t) e * l.up_bytes, l.up_bytes);
        std::memcpy(h + l.up_bytes, l.host_dn + (size_t) e * l.dn_bytes, l.dn_bytes);
    }
    int pch = 256;   // the tokens a prompt's mixers take at a time (gdp_batch, mqa_batch)
    bool prompt_chunked = false;
    // prompt_kernels.cuh's in place of a generated token's: 1 all of them, 2 those with the same bits (all but the
    // attention's and the indexer's), 0 none.  NEMO_PROMPT_KERNELS
    int prompt_kernels = 1;
    // a prompt's batch: the next pf_ahead MoE layers' experts read ahead from the file into RAM by a thread of their
    // own (PrefetchVirtualMemory, madvise), while the GPU works on this one: a long prompt reads every expert, more
    // than the RAM holds, and a copy that faults them in one page at a time read the SSD at ~0.5 GB/s.  Those the GPU's
    // cache holds are left out, and a batch that picked fewer than pf_min percent of this layer's experts (a chat
    // message) asks only for its own picks (read_ahead.hpp).  NEMO_PREFETCH: the layers ahead, 0 none; NEMO_PREFETCH_MIN:
    // the percentage, 0 every layer whole at any batch, those in VRAM too, as before
    // NEMO_PREFETCH_THREADS: the threads that ask, 8 experts at a time in the order the prompt takes them (1: one, every
    // up matrix of a layer and then every down one, as before)
    int pf_ahead = 2, pf_min = 75, pf_threads = 4;
    bool more_batches = false;
    nemo::LayerReads pf_q;
    std::vector<char> pf_whole;   // the layers the batch at hand has asked for whole
    bool pf_thread = false;
    void prefetch_range(const void* p, size_t n) {
        if (!p || !n) return;
#if defined(_WIN32)
        struct Range { void* p; size_t n; };   // (WIN32_MEMORY_RANGE_ENTRY's layout)
        using Fn = BOOL(WINAPI*)(HANDLE, ULONG_PTR, Range*, ULONG);
        static const Fn fn = (Fn) (void*) GetProcAddress(GetModuleHandleA("kernel32.dll"), "PrefetchVirtualMemory");
        if (fn) {
            Range r{(void*) p, n};
            fn(GetCurrentProcess(), 1, &r, 0);
            return;
        }
        volatile uint8_t sink = 0;
        for (size_t o = 0; o < n; o += 4096) sink ^= ((const volatile uint8_t*) p)[o];
#else
        const uintptr_t a = (uintptr_t) p & ~(uintptr_t) 4095;
        madvise((void*) a, n + ((uintptr_t) p - a), MADV_WILLNEED);
#endif
    }
    // a generated token's lane experts asked of the file as soon as the picks are known, by gpf_n threads of their own,
    // one expert's range at a time: the lane's page faults then wait on reads already under way instead of each
    // starting a small one. One thread asking for every range read ~0.6 GB/s through the map, twelve ~5 GB/s (table
    // 8 of docs/MISTRAL5-NANO.md). The layer's own picks go to the front of the queue, the guess at the next layer to
    // the back (UD-IQ2_XXS on the laptop, code: 22.3 tok/s with 4 threads against 20.1 with the single call, 19.9
    // with 8, 20.5 with 12).  NEMO_GEN_PREFETCH=0: off; NEMO_PF_THREADS: the threads, 4 by default
    bool gen_pf = true;
    int gpf_n = 4, gpf_started = 0;
    std::mutex gpf_m;
    std::condition_variable gpf_cv;
    std::deque<std::pair<const void*, size_t>> gpf_q;
    void gen_prefetch(std::vector<std::pair<const void*, size_t>>&& r, bool now = true) {
        while (gpf_started < gpf_n) {
            ++gpf_started;
            std::thread([this] {
                for (;;) {
                    std::pair<const void*, size_t> x;
                    {
                        std::unique_lock<std::mutex> lk(gpf_m);
                        gpf_cv.wait(lk, [&] { return !gpf_q.empty(); });
                        x = gpf_q.front();
                        gpf_q.pop_front();
                    }
                    prefetch_range(x.first, x.second);
                }
            }).detach();
        }
        {
            std::lock_guard<std::mutex> lk(gpf_m);
            if (now)
                for (auto it = r.rbegin(); it != r.rend(); ++it) gpf_q.push_front(*it);
            else
                for (auto& x : r) gpf_q.push_back(x);
            while (gpf_q.size() > 1024) gpf_q.pop_back();   // (guesses no thread got to in time: the oldest picks)
        }
        gpf_cv.notify_all();
    }
    // (picked: how many of layer li's experts this batch picked)
    void prefetch_ahead(int li, int picked) {
        if (pf_ahead <= 0 || !nemo::read_layers_whole(picked, n_expert, pf_min)) return;
        if (!pf_thread) {
            pf_thread = true;
            pf_q.init((int) L.size());
            pf_whole.assign(L.size(), 0);
            for (int t = 0; t < pf_threads; ++t)
                std::thread([this] {
                    for (;;) {
                        const nemo::LayerReads::Job j = pf_q.pop(pf_threads > 1 ? 1 : 0);
                        for (const nemo::ByteRange& r : j.ranges) {
                            if (!pf_q.wanted(j)) break;
                            prefetch_range(r.first, r.second);
                        }
                    }
                }).detach();
        }
        const int nl = (int) L.size() - (mtp_li >= 0 ? 1 : 0);
        std::vector<int> next;
        for (int j = li + 1, k = 0; k < 2 * nl && (int) next.size() < pf_ahead; ++j, ++k) {
            if (j >= nl) {
                if (!more_batches) break;
                j = -1;
                continue;
            }
            if (L[j].ffn == Ffn::Moe && L[j].host_up && !L[j].no_cache && !L[j].pinned) next.push_back(j);
        }
        for (int j : next) {
            if (pf_whole[j]) continue;
            const Layer& m = L[j];
            std::vector<char> want(n_expert, 1);
            if (pf_min > 0)
                for (int e = 0; e < n_expert; ++e) want[e] = slot_of.find(j << 16 | e) == slot_of.end();
            std::vector<nemo::ByteRange> r;
            nemo::layer_ranges(m.host_up, m.up_bytes, m.host_dn, m.dn_bytes, want, pf_threads > 1 ? 8 : 0, r);
            pf_whole[j] = 1;
            pf_q.push(j, std::move(r));
        }
    }
    // a batch's experts of its own layer, asked of the file by the generated token's threads (gen_prefetch) now that
    // the picks are known: where the layer was not read ahead whole
    void prefetch_picks(const Layer& l, int li, const std::vector<char>& want) {
        if (pf_ahead <= 0 || pf_min <= 0 || !gen_pf || l.pinned || (!pf_whole.empty() && pf_whole[li])) return;
        std::vector<nemo::ByteRange> r;
        nemo::expert_ranges(l.host_up, l.up_bytes, want, r);
        nemo::expert_ranges(l.host_dn, l.dn_bytes, want, r);
        if (!r.empty()) gen_prefetch(std::move(r));
    }
    // layer li is done with: what is still queued or being read for it is dropped
    void prefetch_passed(int li) {
        if (!pf_q.ready()) return;
        pf_whole[li] = 0;
        if (pf_min > 0) pf_q.passed(li);
    }
    bool mq_dense = true;   // NEMO_MMQ_DENSE=0: a prompt's dense products on native_mmvq
    int mq_cols = 0;
    // an expert that mmq_min or more of a long batch's tokens picked: its two products on llama.cpp's MMQ kernels
    // (int8 tensor cores, the expert read once for all its tokens) rather than native_mmvq 8 tokens at a time.
    // NEMO_MMQ_MIN sets the threshold, 0 turns it off
    int mmq_min = 0;
#if defined(NEMO_MMQ)
    std::unique_ptr<strata::prefill::mmq::Context> mmq_ctx;
    int32_t *mq_ids = nullptr, *mq_bnd = nullptr;   // the identity row map (+ IDS_PAD); pairs {0, r} at 2r
#endif
    std::vector<cudaEvent_t> bounce_ev;
    // the ring's copies on a stream of their own, so an expert crosses PCIe while the GPU runs the ones before it: in one
    // stream with the products they took 15% of an 8K prompt with nothing else running (Nsight, the laptop, 23 December).
    // ring_ev[r]: the products that read ring slot r are done.  NEMO_COPY_STREAM=0: one stream for both
    cudaStream_t s_in = nullptr;
    std::vector<cudaEvent_t> ring_ev, in_ev;   // (in_ev[r]: a pinned expert's copy into slot r is done)
    // a token's GPU experts (moe_batch): their hidden rows, codes and outputs side by side
    float *e_t3 = nullptr, *e_t4 = nullptr;
    uint8_t* e_q3 = nullptr;
    std::vector<g4cpu::Q8> q_lat_b;
    std::vector<g4cpu::Q8> q_hid;
    std::vector<std::vector<float>> hid, dout;
    // where a token's time goes (NEMO_PROFILE=1): waits for the GPU, the CPU lane, copies into the cache
    bool prof = false;
    double t_wait = 0, t_lane = 0, t_copy = 0, t_route = 0;
    long prof_tokens = 0;
    long mmq_experts = 0;
    // (a prompt's long batches: the fill threads' copies out of the map and their waits for the GPU, summed over the
    // threads; the ring loop's waits for a fill; the GPU's time on the grouped experts, from events)
    std::atomic<long long> fill_ns{0}, fillwait_ns{0};
    double t_ready = 0, t_gpu_moe = 0, t_moe_wall = 0, t_step = 0, t_head = 0;
    long long g_bytes = 0;
    cudaEvent_t pe0 = nullptr, pe1 = nullptr;

    const strata::TensorInfo* T(const std::string& name, bool required = true) {
        const strata::TensorInfo* t = g->find(name);
        if (!t && required) die("missing tensor " + name);
        return t;
    }
    int meta_i(const std::string& key, long dflt = -1) {
        const strata::MetaValue* v = g->get("nemochonk." + key);
        if (!v || !v->is_num()) {
            if (dflt < 0) die("missing metadata nemochonk." + key);
            return (int) dflt;
        }
        return (int) v->num();
    }
    double meta_f(const std::string& key, double dflt) {
        const strata::MetaValue* v = g->get("nemochonk." + key);
        return v && v->is_num() ? v->num() : dflt;
    }
    std::vector<int> meta_arr(const std::string& key, int n) {
        strata::MetaValue v;
        std::vector<int> out;
        if (!g->get_full("nemochonk." + key, v)) die("missing metadata nemochonk." + key);
        if (v.type == strata::MetaType::ARRAY) {
            for (const auto& it : v.items) out.push_back((int) it.num());
        } else {
            out.assign((size_t) n, (int) v.num());
        }
        if ((int) out.size() < n) die("nemochonk." + key + ": " + std::to_string(out.size()) + " values for " +
                                      std::to_string(n) + " layers");
        return out;
    }
    // the rotation the file declares, and its signs by width on the GPU
    strata::Hadamard had;
    std::map<int, const float*> had_signs;
    const float* rotation_of(const std::string& name, int width) {
        if (!had.rotated(name)) return nullptr;
        const float*& d = had_signs[width];
        if (d == nullptr) {
            const std::vector<float>& h = had.signs_for(width);
            float* p = dalloc(h.size());
            CK(cudaMemcpy(p, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
            d = p;
        }
        return d;
    }
    // squared ReLU of an up product's rows, and the rotation where the down's weights want it
    void squash(const Layer& l, float* h, int rows, cudaStream_t st) {
        const int n = rows * l.n_ff_exp;
        k_relu2<<<nblk(n), TB, 0, st>>>(h, n);
        if (l.dn_signs) k::rotate128(h, l.dn_signs, l.n_ff_exp, rows, st);
    }
    float* dalloc(size_t n) {
        float* p = nullptr;
        CK(cudaMalloc(&p, n * 4));
        CK(cudaMemset(p, 0, n * 4));
        return p;
    }
    // a 1-D or small tensor as F32 on the GPU (F32 or F16 in the file)
    const float* upload_f32(const std::string& name, long n_expect = -1) {
        const strata::TensorInfo* t = T(name);
        const size_t n = t->elements();
        if (n_expect >= 0 && (long) n != n_expect)
            die(name + ": " + std::to_string(n) + " values, " + std::to_string(n_expect) + " expected");
        std::vector<float> h = host_f32(*t);
        float* d = dalloc(n);
        CK(cudaMemcpy(d, h.data(), n * 4, cudaMemcpyHostToDevice));
        vram_weights += n * 4;
        return d;
    }
    std::vector<float> host_f32(const strata::TensorInfo& t) {
        const size_t n = t.elements();
        std::vector<float> h(n);
        const uint8_t* p = g->tensor_data(t);
        if (t.type == 0) std::memcpy(h.data(), p, n * 4);
        else if (t.type == 1) strata::dequantize_f16(p, h.data(), n);
        else if (t.type == 30) strata::dequantize_bf16(p, h.data(), (int) n);
        else die(t.name + ": " + t.type_name() + ", F32, F16 or BF16 expected");
        if (ram_free) ramfree::drop(p, t.type == 0 ? n * 4 : n * 2);
        return h;
    }
    DW upload_w(const std::string& name, int n_in, int n_out) {
        DW w;
        const strata::TensorInfo* t = T(name);
        if (t->shape.size() != 2 || (int) t->shape[0] != n_in || (int) t->shape[1] != n_out)
            die(name + ": shape " + std::to_string(t->shape[0]) + " x " + std::to_string(t->shape.size() > 1 ? t->shape[1] : 1) +
                ", " + std::to_string(n_in) + " x " + std::to_string(n_out) + " expected");
        const bool flt = t->type == 0 || t->type == 1 || t->type == 30;
        if ((!flt && !k::native_mmvq_supported((int) t->type)) || n_in % 32)
            die(name + ": " + t->type_name() + " has no kernel here (Q8_0, the K types, MXFP4 ... do)");
        w.n_in = n_in;
        w.n_out = n_out;
        w.type = (int) t->type;
        size_t bytes = strata::ggml_row_bytes(t->type, t->shape[0]) * t->shape[1];
        const uint8_t* src = g->tensor_data(*t);
        std::vector<uint8_t> conv;
        if (flt) {
            // (F32, F16 or BF16, as unsloth's UD quants keep some matrices and a BF16 MTP head all of them: Q8_0 on
            // the GPU, ggml's reference quantizer, as llama-quantize would make them)
            conv = quant_q8_0(host_f32(*t));
            w.type = 8;
            src = conv.data();
            bytes = conv.size();
            ++n_float_w;
        }
        if (dense_q != 0 && w.type == 8 && (dense_q_head || name != "output.weight")) {
            if (flt) {   // (from the Q8_0 just made)
                std::vector<uint8_t> q8 = std::move(conv);
                conv = requant_q8_0(q8.data(), bytes / 34, dense_q);
            } else {
                conv = requant_q8_0(src, bytes / 34, dense_q);
            }
            w.type = dense_q == 4 ? 2 : 6;
            src = conv.data();
            bytes = conv.size();
        }
        void* d = nullptr;
        CK(cudaMalloc(&d, bytes));
        CK(cudaMemcpy(d, src, bytes, cudaMemcpyHostToDevice));
        if (ram_free) ramfree::drop(g->tensor_data(*t), strata::ggml_row_bytes(t->type, t->shape[0]) * t->shape[1]);
        vram_weights += bytes;
        w.p = d;
        return w;
    }
    // NEMO_DENSE_Q=5 (or 4): the Q8_0 matrices on the GPU as Q5_0 (Q4_0), as ggml's reference quantizer makes them
    // from the Q8_0 values - a third (half) less VRAM, the room going to the experts' cache; the output head stays
    // Q8_0 unless NEMO_DENSE_Q_HEAD=1.  Off by default: it changes the model's numbers.
    int dense_q = 0;
    bool dense_q_head = false;
    bool ram_free = false;   // NEMO_RAM_FREE=1 (see ramfree): off, on the laptop 15% fewer SSD reads but no faster
    int n_float_w = 0;   // matrices the file holds in F32 / F16 / BF16, run as Q8_0
    // ggml's quantize_row_q8_0_ref: d = amax / 127 (F16), q = round(x / d), in blocks of 32
    static std::vector<uint8_t> quant_q8_0(const std::vector<float>& x) {
        const size_t nb = x.size() / 32;
        std::vector<uint8_t> out(nb * 34);
        for (size_t b = 0; b < nb; ++b) {
            const float* v = x.data() + b * 32;
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(v[j]));
            const float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
            uint8_t* o = out.data() + b * 34;
            const __half hd = __float2half(d);
            std::memcpy(o, &hd, 2);
            for (int j = 0; j < 32; ++j) o[2 + j] = (uint8_t) (int8_t) std::lround(v[j] * id);
        }
        return out;
    }
    static std::vector<uint8_t> requant_q8_0(const uint8_t* q8, size_t nb, int bits) {
        const size_t ob = bits == 4 ? 18 : 22;
        std::vector<uint8_t> out(nb * ob);
        std::vector<std::thread> th;
        const int nt = 8;
        for (int k = 0; k < nt; ++k)
            th.emplace_back([&, k] {
                float x[32];
                for (size_t b = nb * k / nt; b < nb * (k + 1) / nt; ++b) {
                    strata::dequantize_q8_0(q8 + b * 34, x);
                    float amax = 0.0f, mx = 0.0f;
                    for (int j = 0; j < 32; ++j)
                        if (std::fabs(x[j]) > amax) { amax = std::fabs(x[j]); mx = x[j]; }
                    uint8_t* o = out.data() + b * ob;
                    const float dd = bits == 4 ? mx / -8.0f : mx / -16.0f, id = dd != 0.0f ? 1.0f / dd : 0.0f;
                    const __half hd = __float2half(dd);
                    std::memcpy(o, &hd, 2);
                    if (bits == 4) {
                        for (int j = 0; j < 16; ++j) {
                            const int a = std::min(15, (int) (x[j] * id + 8.5f)), c = std::min(15, (int) (x[j + 16] * id + 8.5f));
                            o[2 + j] = (uint8_t) (a | (c << 4));
                        }
                    } else {
                        uint32_t qh = 0;
                        for (int j = 0; j < 16; ++j) {
                            const int a = std::min(31, (int) (x[j] * id + 16.5f)), c = std::min(31, (int) (x[j + 16] * id + 16.5f));
                            o[6 + j] = (uint8_t) ((a & 0x0F) | ((c & 0x0F) << 4));
                            qh |= ((uint32_t) (a & 0x10) >> 4) << j;
                            qh |= ((uint32_t) (c & 0x10) >> 4) << (j + 16);
                        }
                        std::memcpy(o + 2, &qh, 4);
                    }
                }
            });
        for (auto& t : th) t.join();
        return out;
    }
    // y = W x (W as stored; x f32 on the GPU)
    void mv(const DW& w, const float* xin, float* yout) { mv_raw(w.p, w.type, w.n_in, w.n_out, xin, yout); }
    void mv_raw(const void* p, int type, int n_in, int n_out, const float* xin, float* yout) {
        k::native_quantize_q8_1(xin, q8, n_in, 1, s);
        k::native_mmvq(type, p, q8, yout, n_in, n_out, 1, s);
    }
    // T columns at once (xin [T][n_in] -> yout [T][n_out]), eight at a time: each column bitwise what mv gives it
    // (a prompt's batch, more than GROUP_FROM columns: on MMQ where it covers the type, unless mmq_ok is false)
    void mvb(const DW& w, const float* xin, float* yout, int T, bool mmq_ok = true) {
#if defined(NEMO_MMQ)
        namespace mq = strata::prefill::mmq;
        if (mmq_ok && T > GROUP_FROM && mmq_ctx && mq_dense && w.n_in <= mq_cols && w.n_in % 256 == 0 &&
            (mq::supported(w.type) || mq::supported_extra(w.type))) {
            mq::quantize(xin, nullptr, mq_x, w.type, w.n_in, w.n_in, T, s);
            mq::Product pr;
            pr.w = w.p; pr.type = w.type; pr.w_rows = w.n_out; pr.w_cols = w.n_in;
            pr.expert_bytes = mq::matrix_bytes(w.type, w.n_out, w.n_in);
            pr.n = 1; pr.xq = mq_x; pr.bounds = mq_bnd + 2 * T; pr.ids = mq_ids;
            pr.total_rows = T; pr.max_rows = T; pr.dst = yout; pr.ld_dst = w.n_out;
            mmq_ctx->run(pr, s);
            return;
        }
#else
        (void) mmq_ok;
#endif
        for (int c = 0; c < T; c += 8) {
            const int nc = std::min(8, T - c);
            k::native_quantize_q8_1(xin + (size_t) c * w.n_in, q8, w.n_in, nc, s);
            k::native_mmvq(w.type, w.p, q8, yout + (size_t) c * w.n_out, w.n_in, w.n_out, nc, s);
        }
    }
    void rms(const float* xin, const float* w, float* yout, int n, int rows = 1) {
        k_rms_rows<<<rows, TB, 0, s>>>(xin, w, yout, n, eps);
    }

    // ---- the MTP head (--mtp FILE: tools/nemochonk_mtp_gguf.py's GGUF, or llama.cpp's convert_hf_to_gguf.py --mtp):
    // one attention + MoE block after the trunk, as L[n_layer], reading the token after a position and the trunk's
    // output there; it guesses the next tokens, which the trunk then checks in one batch
    std::string mtp_path;
    std::unique_ptr<Gguf> mtp_g;
    bool mtp = false;
    int mtp_li = -1;
    void load_mtp() {
        mtp_g = std::make_unique<Gguf>(mtp_path);
        if (mtp_g->get("prism.hadamard.version")) die(mtp_path + ": an MTP head with rotated weights has no kernel here");
        std::swap(g, mtp_g);   // (the uploads read g: the MTP file's tensors while this runs)
        L.emplace_back();
        mtp_li = (int) L.size() - 1;
        Layer& l = L.back();
        const std::string p = "blk." + std::to_string(n_layer) + ".";
        if (!T(p + "nextn.eh_proj.weight", false)) die(mtp_path + ": no " + p + "nextn.eh_proj.weight");
        // (llama.cpp's --mtp GGUF, as unsloth's MTP files, writes the head's own sizes, which may differ from the
        // trunk's: this engine shares one set; tools/nemochonk_mtp_gguf.py writes none)
        for (auto [key, want] : {std::pair<const char*, int>{"attention.indexer.head_count", idx_heads},
                                 {"attention.indexer.key_length", idx_dim}, {"embedding_length", E}, {"expert_count", n_expert}, {"moe_latent_size", latent}}) {
            const int v = meta_i(key, want);
            if (v != want)
                die(mtp_path + ": nemochonk." + key + " is " + std::to_string(v) + ", the model's " + std::to_string(want));
        }
        if (meta_i("attention.indexer.top_k", idx_top_k) != idx_top_k)
            std::fprintf(stderr, "nemochonk: the MTP head's indexer keeps %d positions, the trunk's %d: %d here\n",
                         meta_i("attention.indexer.top_k", idx_top_k), idx_top_k, idx_top_k);
        l.mixer = Mixer::Mqa;
        l.ffn = Ffn::Moe;
        l.no_cache = true;
        l.eh_proj = upload_w(p + "nextn.eh_proj.weight", 2 * E, E);
        l.enorm = upload_f32(p + "nextn.enorm.weight", E);
        l.hnorm = upload_f32(p + "nextn.hnorm.weight", E);
        l.head_norm = upload_f32(p + "nextn.shared_head_norm.weight", E);
        l.attn_norm = upload_f32(p + "attn_norm.weight", E);
        l.q = upload_w(p + "attn_q.weight", E, n_head * head);
        l.k = upload_w(p + "attn_k.weight", E, head);
        l.v = upload_w(p + "attn_v.weight", E, head);
        l.o = upload_w(p + "attn_output.weight", n_head * head, E);
        l.iq_b = upload_w(p + "indexer.attn_q_b.weight", E, idx_heads * idx_dim);
        l.ik = upload_w(p + "indexer.attn_k.weight", E, idx_dim);
        l.iproj = upload_w(p + "indexer.proj.weight", E, idx_heads);
        l.iq_norm = upload_f32(p + "indexer.q_norm.weight", E);
        l.iq_norm_b = upload_f32(p + "indexer.q_norm.bias", E);
        l.ik_norm = upload_f32(p + "indexer.k_norm.weight", idx_dim);
        l.ik_norm_b = upload_f32(p + "indexer.k_norm.bias", idx_dim);
        l.ffn_norm = upload_f32(p + "ffn_norm.weight", E);
        l.pre_exp_norm = upload_f32(p + "ffn_pre_exp_norm.weight", E);
        {
            const strata::TensorInfo* r = T(p + "ffn_gate_inp.weight");
            if (r->type != 0 && r->type != 1 && r->type != 30)
                die(p + "ffn_gate_inp.weight: " + r->type_name() + ", F32, F16 or BF16 expected");
            l.router = upload_f32(p + "ffn_gate_inp.weight", (long) E * n_expert);
        }
        l.bias = host_f32(*T(p + "exp_probs_b.bias"));
        if ((int) l.bias.size() != n_expert) die(p + "exp_probs_b.bias's size");
        l.lat_down = upload_w(p + "ffn_latent_down.weight", E, latent);
        l.lat_up = upload_w(p + "ffn_latent_up.weight", latent, E);
        l.routed_norm = upload_f32(p + "ffn_routed_norm.weight", latent);
        const strata::TensorInfo* up = T(p + "ffn_up_exps.weight");
        const strata::TensorInfo* dn = T(p + "ffn_down_exps.weight");
        if (up->shape.size() != 3 || (int) up->shape[0] != latent || (int) up->shape[2] != n_expert || dn->shape.size() != 3 ||
            (int) dn->shape[1] != latent || dn->shape[0] != up->shape[1] || (int) dn->shape[2] != n_expert)
            die(p + "the experts' shapes");
        l.n_ff_exp = (int) up->shape[1];
        l.sh_up = upload_w(p + "ffn_up_shexp.weight", E, l.n_ff_exp);
        l.sh_down = upload_w(p + "ffn_down_shexp.weight", l.n_ff_exp, E);
        l.up_type = (int) up->type;
        l.dn_type = (int) dn->type;
        if (!g4cpu::supported(l.up_type) || !g4cpu::supported(l.dn_type))
            die(p + "the MTP head's experts' types (" + std::string(up->type_name()) + ", " + dn->type_name() +
                ") have no CPU kernel");
        l.up_bytes = strata::ggml_row_bytes(up->type, up->shape[0]) * up->shape[1];
        l.dn_bytes = strata::ggml_row_bytes(dn->type, dn->shape[0]) * dn->shape[1];
        l.host_up = g->tensor_data(*up);
        l.host_dn = g->tensor_data(*dn);
        std::swap(g, mtp_g);
        mtp = true;
    }

    void load(const std::string& path, double cache_gb) {
        dense_q = env_int("NEMO_DENSE_Q", 0, 0, 8);
        if (dense_q != 0 && dense_q != 4 && dense_q != 5) die("NEMO_DENSE_Q: 4 or 5");
        dense_q_head = env_on("NEMO_DENSE_Q_HEAD", false);
        ram_free = env_on("NEMO_RAM_FREE", false);
        if (ram_free) { ramfree::process_priority(true); ramfree::thread_priority(true); }
        g = std::make_unique<Gguf>(path);
        const strata::MetaValue* arch = g->get("general.architecture");
        if (!arch || arch->s != "nemochonk") die(path + ": architecture " + (arch ? arch->s : "?") + ", not nemochonk");
        try {
            had = strata::read_hadamard(*g);
        } catch (const std::exception& e) {
            die(path + ": " + e.what());
        }
        static const std::regex expert(R"(^blk\.\d+\.ffn_(up|down)_exps\.weight$)");
        for (const std::string& w : had.weights)
            if (!std::regex_match(w, expert)) die(path + ": " + w + " is stored rotated, this engine rotates the experts' inputs only");
        const int n_nextn = meta_i("nextn_predict_layers", 0);
        n_layer = meta_i("block_count") - n_nextn;
        E = meta_i("embedding_length");
        n_head = meta_i("attention.head_count");
        head = meta_i("attention.key_length");
        eps = (float) meta_f("attention.layer_norm_rms_epsilon", 1e-5);
        ln_eps = (float) meta_f("attention.layer_norm_epsilon", 1e-6);
        idx_heads = meta_i("attention.indexer.head_count");
        idx_dim = meta_i("attention.indexer.key_length");
        idx_top_k = meta_i("attention.indexer.top_k");
        DK = meta_i("ssm.state_size");
        H = meta_i("ssm.group_count");
        if (meta_i("ssm.time_step_rank") != H) die("ssm.time_step_rank differs from ssm.group_count");
        DV = meta_i("ssm.inner_size") / H;
        if (meta_i("ssm.conv_kernel") != 4) die("a convolution of other than 4 taps");
        decay_min = (float) meta_f("ssm.decay_min", 0.0);
        n_stream = meta_i("hyper_connection.count");
        latent = meta_i("moe_latent_size");
        n_expert = meta_i("expert_count");
        n_used = meta_i("expert_used_count");
        if (n_used < 1 || n_used > 16) die("expert_used_count " + std::to_string(n_used) + ": 1 to 16 here");
        w_scale = (float) meta_f("expert_weights_scale", 1.0);
        w_norm = meta_i("expert_weights_norm", 0) != 0;
        if (meta_i("expert_gating_func") != 2) die("a router other than the sigmoid");
        if (meta_i("expert_shared_count") != 1) die("other than one shared expert");
        if (const strata::MetaValue* v = g->get("nemochonk.router_bias_space")) bias_on_logits = v->s == "logit";
        // the sizes the kernels compile in (llama.cpp's load_arch_hparams refuses the others too)
        if (DK != 128 || DV != 64 || n_stream != 3 || n_stream > 4 || head > TB || n_used > 64)
            die("NemoChonk sizes this engine does not take (state " + std::to_string(DK) + " x " + std::to_string(DV) +
                ", " + std::to_string(n_stream) + " streams, heads of " + std::to_string(head) + ")");
        C = H * DK + R * H * (DK + DV);
        const std::vector<int> kv = meta_arr("attention.head_count_kv", n_layer);
        const std::vector<int> ff = meta_arr("feed_forward_length", n_layer);
        const std::vector<int> ffe = meta_arr("expert_feed_forward_length", n_layer);

        embd = T("token_embd.weight");
        n_vocab = (int) embd->shape[1];
        if ((int) embd->shape[0] != E) die("token_embd's width");
        CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
        const double t0 = now_s();
        head_w = upload_w("output.weight", E, n_vocab);
        out_norm = upload_f32("output_norm.weight", E);
        hc_head_read = upload_f32("hc_head_read.weight", n_stream);
        L.resize(n_layer);
        int n_mqa = 0;
        for (int i = 0; i < n_layer; ++i) {
            Layer& l = L[i];
            const std::string p = "blk." + std::to_string(i) + ".";
            l.mixer = kv[i] == 0 ? Mixer::Gdp : Mixer::Mqa;
            if (l.mixer == Mixer::Mqa && kv[i] != 1) die("layer " + std::to_string(i) + ": " + std::to_string(kv[i]) + " KV heads");
            l.ffn = ffe[i] > 0 ? Ffn::Moe : ff[i] > 0 ? Ffn::Dense : Ffn::None;
            l.attn_norm = upload_f32(p + "attn_norm.weight", E);
            l.hc_attn_read = upload_f32(p + "hc_attn_read.weight", n_stream);
            l.hc_attn_write = upload_f32(p + "hc_attn_write.weight", n_stream);
            l.hc_attn_mix = upload_f32(p + "hc_attn_mix.weight", n_stream * n_stream);
            if (l.mixer == Mixer::Gdp) {
                l.q = upload_w(p + "attn_q.weight", E, H * DK);
                l.k = upload_w(p + "attn_k.weight", E, R * H * DK);
                l.v = upload_w(p + "attn_v.weight", E, R * H * DV);
                l.gate = upload_w(p + "attn_gate.weight", E, H * DV);
                l.o = upload_w(p + "attn_output.weight", H * DV, E);
                l.alpha = upload_w(p + "ssm_alpha.weight", E, H);
                l.beta = upload_w(p + "ssm_beta.weight", E, R * H);
                l.conv_w = upload_f32(p + "ssm_conv1d.weight", (long) C * 4);
                l.dt_b = upload_f32(p + "ssm_dt.bias", H);
                l.ssm_a = upload_f32(T(p + "ssm_a.weight", false) ? p + "ssm_a.weight" : p + "ssm_a", H);
                l.ssm_norm = upload_f32(p + "ssm_norm.weight", H * DV);
                l.conv_state = dalloc((size_t) 3 * C);
                l.state = dalloc((size_t) H * DK * DV);
            } else {
                ++n_mqa;
                l.q = upload_w(p + "attn_q.weight", E, n_head * head);
                l.k = upload_w(p + "attn_k.weight", E, head);
                l.v = upload_w(p + "attn_v.weight", E, head);
                l.o = upload_w(p + "attn_output.weight", n_head * head, E);
                l.iq_b = upload_w(p + "indexer.attn_q_b.weight", E, idx_heads * idx_dim);
                l.ik = upload_w(p + "indexer.attn_k.weight", E, idx_dim);
                l.iproj = upload_w(p + "indexer.proj.weight", E, idx_heads);
                l.iq_norm = upload_f32(p + "indexer.q_norm.weight", E);
                l.iq_norm_b = upload_f32(p + "indexer.q_norm.bias", E);
                l.ik_norm = upload_f32(p + "indexer.k_norm.weight", idx_dim);
                l.ik_norm_b = upload_f32(p + "indexer.k_norm.bias", idx_dim);
            }
            if (l.ffn == Ffn::None) continue;
            l.ffn_norm = upload_f32(p + "ffn_norm.weight", E);
            l.hc_ffn_read = upload_f32(p + "hc_ffn_read.weight", n_stream);
            l.hc_ffn_write = upload_f32(p + "hc_ffn_write.weight", n_stream);
            l.hc_ffn_mix = upload_f32(p + "hc_ffn_mix.weight", n_stream * n_stream);
            if (l.ffn == Ffn::Dense) {
                l.up = upload_w(p + "ffn_up.weight", E, ff[i]);
                l.down = upload_w(p + "ffn_down.weight", ff[i], E);
                continue;
            }
            ++n_moe;
            l.n_ff_exp = ffe[i];
            l.hc_moe_read = upload_f32(p + "hc_moe_read.weight", n_stream);
            l.pre_exp_norm = upload_f32(p + "ffn_pre_exp_norm.weight", E);
            {
                const strata::TensorInfo* r = T(p + "ffn_gate_inp.weight");
                if (r->type != 0 && r->type != 1 && r->type != 30)
                    die(p + "ffn_gate_inp.weight: " + r->type_name() + ", F32, F16 or BF16 expected");
                l.router = upload_f32(p + "ffn_gate_inp.weight", (long) E * n_expert);
            }
            l.bias = host_f32(*T(p + "exp_probs_b.bias"));
            if ((int) l.bias.size() != n_expert) die(p + "exp_probs_b.bias's size");
            l.lat_down = upload_w(p + "ffn_latent_down.weight", E, latent);
            l.lat_up = upload_w(p + "ffn_latent_up.weight", latent, E);
            l.routed_norm = upload_f32(p + "ffn_routed_norm.weight", latent);
            l.sh_up = upload_w(p + "ffn_up_shexp.weight", E, l.n_ff_exp);
            l.sh_down = upload_w(p + "ffn_down_shexp.weight", l.n_ff_exp, E);
            const strata::TensorInfo* up = T(p + "ffn_up_exps.weight");
            const strata::TensorInfo* dn = T(p + "ffn_down_exps.weight");
            if (up->shape.size() != 3 || (int) up->shape[0] != latent || (int) up->shape[1] != l.n_ff_exp ||
                (int) up->shape[2] != n_expert || dn->shape.size() != 3 || (int) dn->shape[0] != l.n_ff_exp ||
                (int) dn->shape[1] != latent || (int) dn->shape[2] != n_expert)
                die(p + "the experts' shapes");
            l.up_type = (int) up->type;
            l.dn_type = (int) dn->type;
            auto runs = [](int t) { return k::native_mmvq_supported(t) || k::tq_supported(t); };
            if (!runs(l.up_type) || !runs(l.dn_type))
                die(p + "the experts' types (" + std::string(up->type_name()) + ", " + dn->type_name() + ") have no kernel here");
            l.up_bytes = strata::ggml_row_bytes(up->type, up->shape[0]) * up->shape[1];
            l.dn_bytes = strata::ggml_row_bytes(dn->type, dn->shape[0]) * dn->shape[1];
            l.host_up = g->tensor_data(*up);
            l.host_dn = g->tensor_data(*dn);
            l.up_signs = rotation_of(up->name, latent);
            l.dn_signs = rotation_of(dn->name, l.n_ff_exp);
            if (l.dn_signs) l.dn_signs_h = had.signs_for(l.n_ff_exp).data();
            {
                std::string pu, pd;
                l.up_foff = g->file_pos(*up, pu);
                l.dn_foff = g->file_pos(*dn, pd);
                if (pu == pd) {
                    auto it = std::find(tier_files.begin(), tier_files.end(), pu);
                    l.tier_file = (int) (it - tier_files.begin());
                    if (it == tier_files.end()) tier_files.push_back(pu);
                }
            }
            slot_bytes = std::max(slot_bytes, (l.up_bytes + l.dn_bytes + 255) / 256 * 256);
        }
        if (n_mqa == 0) die("no attention layer");
        bool slot_unit_ok = env_on("NEMO_GEN_MMQ", false);
        if (slot_unit_ok) {   // (slots a whole number of every expert type's 256-value blocks apart: MMQ over the slots)
            size_t unit = 16;
            for (const Layer& l : L)
                if (l.ffn == Ffn::Moe && l.up_type >= 0)
                    for (int ty : {l.up_type, l.dn_type}) unit = std::lcm(unit, strata::ggml_row_bytes(ty, 256));
            if (unit <= (size_t) 1 << 16) slot_bytes = (slot_bytes + unit - 1) / unit * unit;
            else slot_unit_ok = false;
        }
        if (!mtp_path.empty()) load_mtp();
        // activations
        int wide = std::max({E, n_head * head, C, R * H * DK, n_vocab / 64});
        for (const Layer& l : L) wide = std::max({wide, l.n_ff_exp, l.up.n_out});
        streams = dalloc((size_t) n_stream * E);
        x = dalloc(E); y = dalloc(E); sc_in = dalloc(E); mix = dalloc(E); f = dalloc(E);
        t1 = dalloc(wide); t2 = dalloc(wide); t3 = dalloc(wide); t4 = dalloc(wide); t5 = dalloc(wide);
        lat = dalloc(std::max(latent, 1)); acc = dalloc(std::max(latent, 1));
        logits = dalloc(n_vocab);
        h_logits.resize(n_vocab);
        h_router.resize(n_expert);
        // a batch's (step_batch)
        PMAX = env_int("NEMO_BATCH", 256, 1, 16384);   // (the experts grouped over it, see moe_grouped)
        prompt_chunked = PMAX > GROUP_FROM && !env_on("NEMO_PROMPT_SEQ", false);
        prompt_kernels = env_int("NEMO_PROMPT_KERNELS", 1, 0, 2);
        rows_cfg = prompt_chunked ? std::min(PMAX, env_int("NEMO_ROWS", 512, GROUP_FROM + 1, 4096)) : std::min(PMAX, 4096);
        if (!prompt_chunked || n_moe == 0) PMAX = rows_cfg;
        group_rows_cfg = std::max(rows_cfg, std::min(PMAX, env_int("NEMO_GROUP_ROWS", 2048, 256, 4096)));
        // (mapped: a generated token's kernels read and write them over PCIe, no copy call; NEMO_MAPPED=0: copies)
        mapped = env_on("NEMO_MAPPED", true);
        const unsigned hf = mapped ? cudaHostAllocMapped : cudaHostAllocDefault;
        CK(cudaHostAlloc(&h_router_b, (size_t) PMAX * n_expert * 4, hf));
        CK(cudaHostAlloc(&h_lat_b, (size_t) PMAX * std::max(latent, 1) * 4, hf));
        CK(cudaHostAlloc(&h_acc_b, (size_t) PMAX * std::max(latent, 1) * 4, hf));
        if (mapped) {
            CK(cudaHostGetDevicePointer((void**) &m_router_b, h_router_b, 0));
            CK(cudaHostGetDevicePointer((void**) &m_lat_b, h_lat_b, 0));
            CK(cudaHostGetDevicePointer((void**) &m_acc_b, h_acc_b, 0));
        }
        pick_rank.assign((size_t) PMAX * n_expert, 0);
        {
            // each buffer as wide as the widest row written into it (a batch of 2048 with every one as wide as the
            // widest projection took ~0.8 GB the expert cache then lacked)
            pch = env_int("NEMO_PCH", 256, GROUP_FROM + 1, 4096);
            int wq = n_head * head, wk = std::max(E, head), wv = head, wa = idx_dim, wb = idx_dim,
                wg = idx_heads, wo = std::max(H * DV, n_head * head), wu = E;
            for (const Layer& l : L) {
                wq = std::max(wq, l.q.n_out); wk = std::max(wk, l.k.n_out); wv = std::max({wv, l.v.n_out, l.iq_b.n_out});
                wa = std::max({wa, l.alpha.n_out, l.ik.n_out}); wb = std::max({wb, l.beta.n_out, idx_heads});
                wg = std::max({wg, l.gate.n_out, l.iproj.n_out});
                wu = std::max({wu, l.up.n_out, l.sh_up.n_out, l.n_ff_exp, l.lat_up.n_out});
            }
            const int w8[8] = {wq, wk, wv, wa, wb, wg, wo, wu};
            std::copy(w8, w8 + 8, row_w);
        }
        CK(cudaMalloc(&q8, k::native_q8_1_bytes((std::max(wide, E) + 255) / 256 * 256, 8)));
        // the attention caches
        for (Layer& l : L) {
            if (l.mixer != Mixer::Mqa) continue;
            CK(cudaMalloc(&l.Kc, (size_t) max_ctx * head * 2));
            CK(cudaMalloc(&l.Vc, (size_t) max_ctx * head * 2));
            CK(cudaMalloc(&l.IKc, (size_t) max_ctx * idx_dim * 2));
        }
        scores = dalloc((size_t) n_head * std::max(max_ctx, idx_top_k));
        attn_idx = env_on("NEMO_ATTN_IDX", true);
        CK(cudaMalloc(&a_idx, (size_t) std::max(idx_top_k, 1) * sizeof(int)));
        pv_z = dalloc((size_t) n_head);
        pv_part = dalloc((size_t) ((std::max(idx_top_k, 1) + PV_CHUNK - 1) / PV_CHUNK) * n_head * head);
        iscores = dalloc(max_ctx);
        h_iscores.resize(max_ctx);
        h_keep.resize(max_ctx);
        CK(cudaMalloc(&keep, max_ctx));
        // the staging slots (NEMO_STAGE, 48 by default; 0: the CPU lane alone for a batch's experts)
        n_stage = 0;   // (staging measured no faster on a 31 GB laptop, and it takes cache slots: off unless NEMO_STAGE)
        if (const char* v = std::getenv("NEMO_STAGE")) n_stage = std::max(0, std::atoi(v));
        if (const char* v = std::getenv("NEMO_STAGE_MIN")) stage_min = std::max(2, std::atoi(v));
        if (n_stage > 0) CK(cudaMalloc(&stage, (size_t) n_stage * slot_bytes));
        split_pct = env_int("NEMO_SPLIT", 0, 0, 100);
        multi_mv = env_on("NEMO_MULTI_MV", true);
        lane_early = env_on("NEMO_LANE_EARLY", true);
        gen_pf = env_on("NEMO_GEN_PREFETCH", true);
        gpf_n = env_int("NEMO_PF_THREADS", 4, 1, 32);
        freq_shift = env_int("NEMO_FREQ_SHIFT", 8, 0, 31);
        freq_half = env_int("NEMO_FREQ_HALF", 128, 0, 1 << 20);
        tier_guess_n = env_int("NEMO_GUESS", n_used, 0, 64);   // (a generated token's next layer read ahead: 0 off)
        if (split_pct > 0 && n_moe > 0) {
            int ffmax = 0;
            for (const Layer& l : L) ffmax = std::max(ffmax, l.n_ff_exp);
            n_split = env_int("NEMO_SPLIT_MAX", 4, 1, 16);
            CK(cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking));
            CK(cudaEventCreateWithFlags(&ev_split, cudaEventDisableTiming));
            CK(cudaMalloc(&split_d, (size_t) n_split * slot_bytes));
            CK(cudaMallocHost(&split_h, (size_t) n_split * slot_bytes));
            CK(cudaMalloc(&split_q, k::native_q8_1_bytes((latent + 255) / 256 * 256, 1)));
            CK(cudaMalloc(&split_q3, k::native_q8_1_bytes(ffmax, 1) * n_split));
            split_t3 = dalloc((size_t) n_split * ffmax);
            split_t4 = dalloc((size_t) n_split * latent);
            split_acc = dalloc(latent);
        }
        if (n_moe > 0) {
            int ffmax = 0;
            for (const Layer& l : L) ffmax = std::max(ffmax, l.n_ff_exp);
            e_t3 = dalloc((size_t) n_used * ffmax);
            e_t4 = dalloc((size_t) n_used * latent);
            CK(cudaMalloc(&e_q3, k::native_q8_1_bytes(ffmax, 1) * n_used));
        }
        if (prompt_chunked) {
            pf_ahead = env_int("NEMO_PREFETCH", 2, 0, 16);
            pf_min = env_int("NEMO_PREFETCH_MIN", 75, 0, 100);
            pf_threads = env_int("NEMO_PREFETCH_THREADS", 4, 1, 32);
            flush = env_on("NEMO_FLUSH", true);
        }
        if (PMAX > GROUP_FROM && n_moe > 0) {
            if (const char* v = std::getenv("NEMO_RING")) ring_cfg = std::max(1, std::atoi(v));
            const int places = std::max({ring_cfg, RING_FEW, n_expert});   // (the most any pass has)
            if (const char* v = std::getenv("NEMO_RING_MIN")) ring_min = std::max(1, std::atoi(v));
            ring_slot = slot_bytes;
            for (Layer& l : L) {
                if (l.ffn != Ffn::Moe || l.up_type < 0) continue;
                const size_t unit = std::lcm(std::lcm((size_t) 16, (size_t) strata::ggml_row_bytes(l.up_type, 256)),
                                             (size_t) strata::ggml_row_bytes(l.dn_type, 256));
                if (unit > (size_t) 1 << 18) continue;   // (more than a tenth of an expert lost)
                l.grp_bytes = (l.up_bytes + l.dn_bytes + unit - 1) / unit * unit;
                ring_slot = std::max(ring_slot, l.grp_bytes);
            }
            ring_slot = (ring_slot + 255) / 256 * 256;
            n_bounce = 16;   // (16 with 8 fill threads: 4K prompt 250-276 tok/s against 219-255 with 8)
            if (const char* v = std::getenv("NEMO_BOUNCE")) n_bounce = std::max(0, std::atoi(v));
            if (const char* v = std::getenv("NEMO_FILL")) n_fill = std::max(1, std::atoi(v));
            if (n_bounce > 0) {
                n_bounce = std::max(n_bounce, n_fill);
                CK(cudaMallocHost(&bounce, (size_t) n_bounce * slot_bytes));
                if (env_on("NEMO_FILL_READ", true)) fill_rd.open(tier_files, n_bounce);
                bounce_ev.resize(n_bounce);
                for (auto& ev : bounce_ev) CK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
                if (env_on("NEMO_COPY_STREAM", true)) {
                    CK(cudaStreamCreateWithFlags(&s_in, cudaStreamNonBlocking));
                    ring_ev.resize(places);
                    in_ev.resize(places);
                    for (auto& ev : ring_ev) CK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
                    for (auto& ev : in_ev) CK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
                }
            }
            CK(cudaMallocHost(&h_gtok, (size_t) PMAX * n_used * 4));
            CK(cudaMallocHost(&h_gw, (size_t) PMAX * n_used * 4));
            group_n = std::min(env_int("NEMO_GROUP", 8, 1, 32), ring_for(1));
            CK(cudaMallocHost(&h_grp, group_ints(PMAX) * 4));
#if defined(NEMO_MMQ)
            mmq_min = env_int("NEMO_MMQ_MIN", 16, 0, 1 << 20);
            mq_dense = env_on("NEMO_MMQ_DENSE", true);
            if (mmq_min > 0 || mq_dense) {
                namespace mq = strata::prefill::mmq;
                mq::set_whole_tiles(true);   // (an expert's bits independent of the launch's other work)
                mmq_ctx = std::make_unique<mq::Context>();
                mq_cols = latent;
                for (const Layer& l : L)
                    for (const DW* w : {&l.q, &l.k, &l.v, &l.alpha, &l.beta, &l.gate, &l.o, &l.iq_b, &l.ik, &l.iproj, &l.up,
                                        &l.down, &l.lat_down, &l.lat_up, &l.sh_up, &l.sh_down})
                        if (w->p) mq_cols = std::max(mq_cols, w->n_in);
                const int most = std::max(group_rows_cfg, SMALL_T);
                const int64_t nid = (int64_t) most + mq::IDS_PAD;
                CK(cudaMalloc(&mq_ids, (size_t) nid * 4));
                mq::iota(mq_ids, nid, s);
                std::vector<int32_t> bnd((size_t) 2 * (most + 1));
                for (int r = 0; r <= most; ++r) { bnd[2 * r] = 0; bnd[2 * r + 1] = r; }
                CK(cudaMalloc(&mq_bnd, bnd.size() * 4));
                CK(cudaMemcpy(mq_bnd, bnd.data(), bnd.size() * 4, cudaMemcpyHostToDevice));
                int n_grp = 0;
                for (const Layer& l : L) n_grp += can_group(l);
                std::fprintf(stderr, "nemochonk: a prompt's passes of up to %d tokens, %d a dense product; on MMQ: experts "
                             "picked by %d tokens or more, %d a launch in %d layers%s\n", PMAX, rows_cfg, mmq_min, group_n, n_grp,
                             mq_dense ? ", the dense products" : "");
            }
#endif
        }
        // a generated token's rows, and the prompt's: the cache lends it slots (NEMO_LEND=0: memory of its own)
        lending = prompt_chunked && n_moe > 0 && PMAX > SMALL_T && env_on("NEMO_LEND", true);
        {
            const int P = lending ? SMALL_T : PMAX, t = lending ? SMALL_T : rows_cfg, r = lending ? SMALL_T : group_rows_cfg;
            const bool prompt = !lending && PMAX > GROUP_FROM && n_moe > 0;
            uint8_t* base = nullptr;
            CK(cudaMalloc(&base, carve(tok_bufs, nullptr, P, t, r, prompt)));
            carve(tok_bufs, base, P, t, r, prompt);
            RowBufs::operator=(tok_bufs);
        }
        // the expert cache: what --cache-gb asks, else the free VRAM less a margin (NEMO_VRAM_MARGIN_GB, 0.75 GB by
        // default: the desktop and other apps' share of the card, which Windows would otherwise page out)
        size_t fr = 0, tot = 0;
        CK(cudaMemGetInfo(&fr, &tot));
        size_t margin = 768ull << 20;
        if (const char* v = std::getenv("NEMO_VRAM_MARGIN_GB")) margin = (size_t) (std::max(0.25, std::atof(v)) * 1073741824.0);
        size_t want = cache_gb >= 0 ? (size_t) (cache_gb * 1073741824.0) : (fr > margin ? fr - margin : (size_t) 0);
        want = std::min<size_t>(want, fr > (256ull << 20) ? fr - (256ull << 20) : (size_t) 0);
        n_slots = slot_bytes ? (int) (want / slot_bytes) : 0;
        if (n_slots < n_used) die("VRAM for " + std::to_string(n_slots) + " experts, a token needs " + std::to_string(n_used) +
                                  " (free " + std::to_string(fr >> 20) + " MB)");
        CK(cudaMalloc(&slots, (size_t) n_slots * slot_bytes));
        slot_key.assign(n_slots, -1);
        slot_used.assign(n_slots, 0);
        if (lending) {
            const int most = std::max(1, n_slots * 3 / 4);   // (a pass keeps a quarter of the cache at least)
            ring_most = std::max(n_expert, RING_FEW);
            while (ring_most > RING_FEW && slots_for(PMAX) > most) ring_most = std::max(RING_FEW, ring_most - 32);
            while (PMAX > rows_cfg && slots_for(PMAX) > most) PMAX /= 2;
            if (slots_for(PMAX) > n_slots) die("VRAM for " + std::to_string(n_slots) + " experts, a prompt's buffers take " +
                                               std::to_string(slots_for(PMAX)) + " of them: set a smaller NEMO_ROWS");
            std::fprintf(stderr, "nemochonk: a prompt's buffers in the cache's slots while it is read: %d of %d for %d tokens "
                         "(%d experts at a time), %d for 100\n", slots_for(PMAX), n_slots, PMAX, ring_for(PMAX),
                         slots_for(std::min(PMAX, 100)));
        }
#if defined(NEMO_MMQ)
        if (mmq_ctx && slot_unit_ok) {
            gen_mmq = true;
            for (const Layer& l : L)
                if (l.ffn == Ffn::Moe && !l.no_cache)
                    gen_mmq = gen_mmq && strata::prefill::mmq::supported(l.up_type) && strata::prefill::mmq::supported(l.dn_type);
            if (gen_mmq) {
                CK(cudaMalloc(&g1_bnd, (size_t) (n_slots + 1) * 4));
                CK(cudaMallocHost(&h1_bnd, (size_t) (n_slots + 1) * 4));
                CK(cudaMalloc(&g1_zero, (size_t) (n_used + strata::prefill::mmq::IDS_PAD) * 4));
                CK(cudaMemset(g1_zero, 0, (size_t) (n_used + strata::prefill::mmq::IDS_PAD) * 4));
            }
        }
#endif
        std::fprintf(stderr, "nemochonk: %d layers (%d attention, %d with experts), %.2f GB of weights on the GPU, "
                     "%d experts cached (%.2f GB), context %d, loaded in %.1f s\n",
                     n_layer, n_mqa, n_moe, vram_weights / 1e9, n_slots, (double) n_slots * slot_bytes / 1e9, max_ctx,
                     now_s() - t0);
        if (n_float_w > 0)
            std::fprintf(stderr, "nemochonk: %d matrices stored in F32 / F16 / BF16 run as Q8_0\n", n_float_w);
        if (ram_free) { ramfree::process_priority(false); ramfree::thread_priority(false); }
        freq.assign((size_t) L.size() * n_expert, 0);
        // NEMO_ARENA_GB=G: up to G GB of the experts copied out of the mapped file into the process's own memory, whole
        // layers from the first.  The CPU lane reads them there: a mapped file's pages leave the working set and each
        // touch brings one back with a page fault (about 4,300 a generated token on the laptop), private memory
        // doesn't.  (Qwen's engine does the same with its resident expert arena.)
        if (const char* v = std::getenv("NEMO_ARENA_GB"); v != nullptr && std::atof(v) > 0) {
            const double t_ar = now_s();
            size_t budget = (size_t) (std::atof(v) * 1073741824.0), took = 0;
            int layers = 0;
            for (int i = 0; i < n_layer; ++i) {
                Layer& l = L[i];
                if (l.ffn != Ffn::Moe || l.no_cache) continue;
                const size_t nu = (size_t) n_expert * l.up_bytes, nd = (size_t) n_expert * l.dn_bytes;
                if (took + nu + nd > budget) break;
                uint8_t* a = nullptr;
#if defined(_WIN32)
                a = (uint8_t*) VirtualAlloc(nullptr, nu + nd, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
#else
                a = (uint8_t*) std::malloc(nu + nd);
#endif
                if (a == nullptr) break;
                std::vector<std::thread> cp;
                const int nt = 8;
                for (int k = 0; k < nt; ++k)
                    cp.emplace_back([&, k] {
                        const size_t tot = nu + nd, c0 = tot * k / nt, c1 = tot * (k + 1) / nt;
                        for (size_t o = c0; o < c1;) {
                            const size_t n = std::min(c1, o < nu ? nu : tot) - o;
                            std::memcpy(a + o, o < nu ? l.host_up + o : l.host_dn + (o - nu), n);
                            o += n;
                        }
                    });
                for (auto& t : cp) t.join();
                l.host_up = a;
                l.host_dn = a + nu;
                l.tier_file = -1;
                took += nu + nd;
                ++layers;
            }
            std::fprintf(stderr, "nemochonk: expert arena %.2f GB, %d layers, copied in %.1f s\n", took / 1073741824.0,
                         layers, now_s() - t_ar);
        }
        // NEMO_LOCK_GB=G: up to G GB of the mapped experts locked into the working set, whole layers from the first
        // (the working-set minimum raised to fit, then VirtualLock on the mapped view; Linux: mlock).  The pages stay the
        // page cache's own, so nothing is held twice as with NEMO_ARENA_GB, and the lane stops faulting on them.
        if (const char* v = std::getenv("NEMO_LOCK_GB"); v != nullptr && std::atof(v) > 0) {
            const double t_lk = now_s();
            const size_t budget = (size_t) (std::atof(v) * 1073741824.0);
            size_t took = 0;
            int layers = 0;
            std::string why = "budget";
#if defined(_WIN32)
            SIZE_T mn = 0, mx = 0;
            DWORD fl = 0;
            if (GetProcessWorkingSetSizeEx(GetCurrentProcess(), &mn, &mx, &fl)) {
                const SIZE_T nmn = mn + budget + ((SIZE_T) 512 << 20);
                if (!SetProcessWorkingSetSizeEx(GetCurrentProcess(), nmn, std::max(mx, nmn + ((SIZE_T) 512 << 20)),
                                                QUOTA_LIMITS_HARDWS_MIN_DISABLE | QUOTA_LIMITS_HARDWS_MAX_DISABLE))
                    why = "working-set minimum refused (" + std::to_string(GetLastError()) + ")";
            }
#endif
            for (int i = 0; i < n_layer && why == "budget"; ++i) {
                Layer& l = L[i];
                if (l.ffn != Ffn::Moe || l.no_cache) continue;
                const size_t nu = (size_t) n_expert * l.up_bytes, nd = (size_t) n_expert * l.dn_bytes;
                if (took + nu + nd > budget) break;
                bool ok = true;
                for (const auto& [p0, n] : {std::make_pair(l.host_up, nu), std::make_pair(l.host_dn, nd)}) {
#if defined(_WIN32)
                    for (size_t o = 0; o < n && ok; o += (size_t) 1 << 30)
                        if (!VirtualLock((LPVOID) (p0 + o), (SIZE_T) std::min(n - o, (size_t) 1 << 30))) {
                            ok = false;
                            why = "VirtualLock refused (" + std::to_string(GetLastError()) + ")";
                        }
#else
                    if (mlock(p0, n) != 0) { ok = false; why = "mlock refused"; }
#endif
                }
                if (!ok) break;
                took += nu + nd;
                ++layers;
            }
            std::fprintf(stderr, "nemochonk: experts locked in RAM %.2f GB, %d layers, in %.1f s (stopped: %s)\n",
                         took / 1073741824.0, layers, now_s() - t_lk, why.c_str());
        }
        // NEMO_PIN_GB=G: up to G GB of the mapped experts page-locked where the file maps them (cudaHostRegister, as
        // llama.cpp's MoE cache does), whole layers, every second one first so the others' reads have time in between.  A
        // prompt then copies them straight from there, with no bounce buffer to fill, and nothing is held twice.  Windows
        // locks the pages at the GPU's first use.  0: off
        if (const char* v = std::getenv("NEMO_PIN_GB"); v != nullptr && std::atof(v) > 0 && s_in) {
            const double t_pin = now_s();
            const size_t budget = (size_t) (std::atof(v) * 1073741824.0);
            std::vector<int> order, odd;
            int nth = 0;
            for (int i = 0; i < n_layer; ++i)
                if (L[i].ffn == Ffn::Moe && !L[i].no_cache && L[i].host_up) (nth++ % 2 ? odd : order).push_back(i);
            order.insert(order.end(), odd.begin(), odd.end());
            size_t took = 0;
            int layers = 0;
            std::string why = "all";
            for (int i : order) {
                Layer& l = L[i];
                const size_t nu = (size_t) n_expert * l.up_bytes, nd = (size_t) n_expert * l.dn_bytes;
                if (took + nu + nd > budget) { why = "budget"; break; }
                const unsigned fl = cudaHostRegisterPortable | cudaHostRegisterReadOnly;
                cudaError_t er = cudaHostRegister(const_cast<uint8_t*>(l.host_up), nu, fl);
                if (er == cudaSuccess) {
                    er = cudaHostRegister(const_cast<uint8_t*>(l.host_dn), nd, fl);
                    if (er != cudaSuccess) cudaHostUnregister(const_cast<uint8_t*>(l.host_up));
                }
                if (er != cudaSuccess) {
                    why = cudaGetErrorString(er);
                    cudaGetLastError();   // (cleared: the engine goes on without)
                    break;
                }
                l.pinned = true;
                took += nu + nd;
                ++layers;
            }
            std::fprintf(stderr, "nemochonk: experts pinned in place %.2f GB, %d layers, in %.1f s (stopped: %s)\n",
                         took / 1073741824.0, layers, now_s() - t_pin, why.c_str());
            far_pct = env_int("NEMO_PIN_SPLIT", 0, 0, 100);
            if (far_pct > 0 && layers > 0) {
                n_far = env_int("NEMO_PIN_SPLIT_MAX", 6, 1, 16);
                CK(cudaMalloc(&far_d, (size_t) n_far * slot_bytes));
                far_acc = dalloc((size_t) GRAPH_T * latent);
                CK(cudaEventCreateWithFlags(&ev_far, cudaEventDisableTiming));
                std::fprintf(stderr, "nemochonk: %d%% of a pinned layer's missing experts copied to the GPU, at most %d\n",
                             far_pct, n_far);
            }
        }
        bool types_ok = true;
        for (const Layer& l : L)
            if (l.ffn == Ffn::Moe) types_ok &= g4cpu::fast(l.up_type) && g4cpu::fast(l.dn_type);
        if (const char* v = std::getenv("NEMO_ADMIT")) admit_max = std::max(0, std::atoi(v));
        prof = env_on("NEMO_PROFILE", false);
        CK(cudaEventCreateWithFlags(&ev_route, cudaEventDisableTiming));
        use_graphs = env_on("NEMO_GRAPHS", true);
        g_pre.assign((size_t) (GRAPH_T + 1) * n_layer, nullptr);
        g_post.assign((size_t) (GRAPH_T + 1) * n_layer, nullptr);
        g_route.assign((size_t) (GRAPH_T + 1) * n_layer, nullptr);
        if (mtp) {
            if (const char* v = std::getenv("NEMO_MTP_DRAFT")) mtp_draft = std::max(1, std::min(3, std::atoi(v)));
            mtp_vocab = env_int("NEMO_MTP_VOCAB", 32768, 0, 1 << 30);
            if (const char* v = std::getenv("NEMO_MTP_P")) mtp_p = (float) std::max(0.0, std::min(1.0, std::atof(v)));
            mtp_pause_after = env_int("NEMO_MTP_PAUSE_AFTER", 4, 0, 1000);
            mtp_pause = env_int("NEMO_MTP_PAUSE", 16, 1, 1000);
            for (int i = 0; i < n_layer; ++i) {
                Layer& l = L[i];
                if (l.mixer != Mixer::Gdp) continue;
                for (int j = 0; j < 3; ++j) {
                    l.snap_state[j] = dalloc((size_t) H * DK * DV);
                    l.snap_conv[j] = dalloc((size_t) 3 * C);
                }
            }
            m_hin = dalloc((size_t) (std::max(rows_cfg, SMALL_T) + GRAPH_T + MTP_REST_ROWS) * E);
            logits_all = dalloc((size_t) (GRAPH_T) * n_vocab);
            h_logits_all.resize((size_t) GRAPH_T * n_vocab);
            std::fprintf(stderr, "nemochonk: MTP on, %d guesses a step\n", mtp_draft);
        }
        // (a hybrid CPU: its P-cores only - on a Core Ultra 9 285H 6 threads made 11.5 tok/s, 8 made 10.7, 12 made 9.6;
        // else half the hardware threads)
        int threads = g4cpu::perf_cores() > 0 ? g4cpu::perf_cores() : (int) std::thread::hardware_concurrency() / 2;
        if (const char* v = std::getenv("NEMO_CPU_THREADS")) threads = std::atoi(v);
        if (cpu_lane && threads > 0 && types_ok && g4cpu::available()) {
            // (NEMO_CPU_PIN=1: each worker tied to a core.  Off by default: on the 285H a pinned worker a DPC or another
            // process took its core from held the whole phase, and unpinned the lane ran 16.9 tok/s against 14.6)
            pool = std::make_unique<g4cpu::Pool>(threads, env_on("NEMO_CPU_PIN", false));
            // (how long an idle worker spins, or waits in umwait's light sleep, for the next phase before it sleeps:
            // a sleeping worker takes a while to wake, and a token has 3 phases in each of 28 layers)
            // (2000 us: longer than a layer's gap, so the workers don't sleep between layers - 1000-3000 measured the
            // lane ~3 ms a token faster than 50 on the 285H)
            pool->set_spin_us(env_int("NEMO_POOL_SPIN_US", 2000, 0, 1 << 20));
            if (const char* v = std::getenv("NEMO_UMWAIT_US"); v && std::atoi(v) > 0 && g4cpu::has_umwait())
                pool->set_wait_us(std::atoi(v));
            lane = true;
            route_first = mapped && env_on("NEMO_ROUTE_FIRST", true);
            q_lat_b.resize(PMAX);
            tier_init();
            if (n_slots > 0 && env_on("NEMO_ADMIT_ASYNC", true)) adm_init();
            if (mtp && !g4cpu::fast(L[mtp_li].up_type)) die("the MTP head's experts have no CPU kernel");
            if (env_on("NEMO_LANE_BENCH", false)) lane_bench();
            if (const char* v = std::getenv("NEMO_LANE_BENCH2"); v != nullptr && std::atoi(v) > 0) lane_bench2(std::atoi(v));
            std::fprintf(stderr, "nemochonk: CPU lane on, %d threads: the experts the cache doesn't hold computed from "
                         "RAM%s, at most %d a token taken into the cache\n", pool->size(),
                         route_first ? " while the GPU runs the mixer" : "", admit_max);
        } else {
            if (mtp) {
                std::fprintf(stderr, "nemochonk: the MTP head needs the CPU lane: MTP off\n");
                mtp = false;
            }
            std::fprintf(stderr, "nemochonk: CPU lane off (%s): the experts the cache doesn't hold copied in\n",
                         !cpu_lane ? "--no-cpu-lane" : threads <= 0 ? "NEMO_CPU_THREADS=0" :
                         !types_ok ? "an expert type without a CPU kernel" : "no AVX2");
        }
    }

    // the RAM tier (NEMO_TIER=1, off by default: on the laptop it held ~10 GB where Windows' file cache held ~15, and
    // its reads came at ~500 MB/s): as much of the free RAM as NEMO_TIER_MARGIN_GB (default 3) leaves, or NEMO_TIER_GB
    void tier_init() {
        if (!env_on("NEMO_TIER", false) || tier_files.empty()) return;
        double avail_gb = 0;
#if defined(_WIN32)
        MEMORYSTATUSEX ms{};
        ms.dwLength = sizeof ms;
        if (GlobalMemoryStatusEx(&ms)) avail_gb = ms.ullAvailPhys / 1073741824.0;
#else
        std::ifstream mi("/proc/meminfo");
        std::string k;
        long long v = 0;
        std::string unit;
        while (mi >> k >> v >> unit)
            if (k == "MemAvailable:") { avail_gb = v / 1048576.0; break; }
#endif
        double gb = avail_gb - (std::getenv("NEMO_TIER_MARGIN_GB") ? std::atof(std::getenv("NEMO_TIER_MARGIN_GB")) : 3.0);
        if (const char* v = std::getenv("NEMO_TIER_GB")) gb = std::atof(v);
        if (gb < 1.0) {
            std::fprintf(stderr, "nemochonk: RAM tier off, %.1f GB free\n", avail_gb);
            return;
        }
        std::vector<ExpertTier::LayerInfo> li(L.size());
        for (size_t i = 0; i < L.size(); ++i) {
            const Layer& l = L[i];
            if (l.ffn != Ffn::Moe || l.tier_file < 0 || l.no_cache) continue;
            li[i] = {l.tier_file, l.up_foff, l.dn_foff, l.up_bytes, l.dn_bytes, l.host_up, l.host_dn};
        }
        const double t0 = now_s();
        if (!tier.init((size_t) (gb * 1073741824.0), tier_files, std::move(li), n_expert, env_int("NEMO_TIER_IO", 16, 1, 64),
                       (size_t) env_int("NEMO_TIER_CHUNK_KB", 4096, 4, 1 << 16) * 1024)) {
            std::fprintf(stderr, "nemochonk: RAM tier off, %.1f GB could not be set aside\n", gb);
            return;
        }
        std::fprintf(stderr, "nemochonk: RAM tier %.2f GB, %d experts, of %.1f GB free, reads of %zu KB, %d guessed a layer "
                     "ahead, in %.2f s\n", tier.bytes() / 1073741824.0, tier.slots(), avail_gb, tier.chunk() / 1024,
                     tier_guess_n, now_s() - t0);
    }
    // the layer whose experts a generated token's layer li guesses (the next one with experts), -1: none
    int tier_guess_n = 0;
    // (NEMO_PROFILE: the experts guessed and asked of the file, and how many of them the next layer then picked)
    int guess_li = -1;
    std::vector<int> guess_e;
    long guess_asked = 0, guess_used = 0;
    int guess_layer(int li, int T) const {
        if (T != 1 || tier_guess_n <= 0 || !mapped || !lane || li >= n_layer) return -1;
        for (int j = li + 1; j < n_layer; ++j)
            if (L[j].ffn == Ffn::Moe) return L[j].no_cache || L[j].pinned ? -1 : tier.on() ? (tier.has(j) ? j : -1) : (gen_pf ? j : -1);
        return -1;
    }
    // the guess read ahead: the next layer's top picks by its router on this layer's input, those neither the GPU's
    // cache nor the tier holds read now behind the lane's own reads (NEMO_TIER_GUESS: how many, 0 off)
    void tier_guess(int li) {
        const int nx = guess_layer(li, 1);
        if (nx < 0) return;
        const Layer& m = L[nx];
        const float* hr = h_router_b + n_expert;
        std::vector<float> sel(n_expert);
        std::vector<int> ord(n_expert);
        for (int e = 0; e < n_expert; ++e) {
            sel[e] = (bias_on_logits ? hr[e] : 1.0f / (1.0f + std::exp(-hr[e]))) + m.bias[e];
            ord[e] = e;
        }
        const int k = std::min(tier_guess_n, n_expert);
        std::partial_sort(ord.begin(), ord.begin() + k, ord.end(), [&](int a, int b) { return sel[a] > sel[b]; });
        std::vector<int> ups, dns;
        std::vector<std::pair<const void*, size_t>> r;
        guess_li = nx;
        guess_e.clear();
        for (int i = 0; i < k; ++i) {   // (a look at the GPU's cache that doesn't touch its order: find_slot would)
            const int e = ord[i];
            if (slot_of.find(nx << 16 | e) != slot_of.end()) continue;
            if (prof) guess_e.push_back(e);
            if (tier.on()) {
                tier.want(nx, e, ExpertTier::Soon, ups, dns);
            } else {   // (without the tier: asked of the file cache, behind this layer's own)
                r.emplace_back(m.host_up + (size_t) e * m.up_bytes, m.up_bytes);
                r.emplace_back(m.host_dn + (size_t) e * m.dn_bytes, m.dn_bytes);
            }
        }
        if (tier.on()) tier.submit(ups, dns, ExpertTier::Soon);
        else if (!r.empty()) gen_prefetch(std::move(r), false);
    }

    // NEMO_DISK_BENCH=1: what the SSD gives for the experts' bytes, then exit - random unbuffered reads of each size at
    // each number of reads at once (MB/s, mean and p95 latency), and the mapped file's 4 KB faults for comparison
    void disk_bench() {
        std::vector<std::pair<uint64_t, uint64_t>> rg;   // [start, end) of each layer's up and down experts
        std::vector<std::pair<const uint8_t*, size_t>> mrg;
        for (const Layer& l : L)
            if (l.ffn == Ffn::Moe && l.tier_file == 0) {
                rg.emplace_back(l.up_foff, l.up_foff + (uint64_t) n_expert * l.up_bytes);
                rg.emplace_back(l.dn_foff, l.dn_foff + (uint64_t) n_expert * l.dn_bytes);
                mrg.emplace_back(l.host_up, (size_t) n_expert * l.up_bytes);
                mrg.emplace_back(l.host_dn, (size_t) n_expert * l.dn_bytes);
            }
        if (rg.empty()) die("disk bench: no experts in the first file");
        const std::string path = tier_files[0];
        auto run = [&](size_t sz, int qd, bool mapped_reads) {
            std::atomic<bool> stop{false};
            std::vector<std::vector<double>> lat(qd);
            std::vector<long long> got(qd, 0);
            std::vector<std::thread> th;
            for (int q = 0; q < qd; ++q)
                th.emplace_back([&, q] {
                    std::mt19937_64 r(1234 + q * 7919 + sz);
#if defined(_WIN32)
                    HANDLE h = mapped_reads ? INVALID_HANDLE_VALUE
                                            : CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING, nullptr);
                    uint8_t* buf = (uint8_t*) VirtualAlloc(nullptr, sz, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
#else
                    int h = mapped_reads ? -1 : ::open(path.c_str(), O_RDONLY
#if defined(O_DIRECT)
                                                                     | O_DIRECT
#endif
                    );
                    uint8_t* buf = (uint8_t*) aligned_alloc(4096, sz);
#endif
                    volatile uint8_t sink = 0;
                    while (!stop.load(std::memory_order_relaxed)) {
                        const size_t k = r() % rg.size();
                        const auto t0 = std::chrono::steady_clock::now();
                        if (mapped_reads) {
                            const auto& [p0, n] = mrg[k];
                            const size_t o = (r() % ((n - sz) / 4096)) * 4096;
                            for (size_t i = 0; i < sz; i += 4096) sink ^= p0[o + i];
                        } else {
                            const auto [a, b] = rg[k];
                            const uint64_t a0 = (a + 4095) / 4096 * 4096, span = (b - a0 - sz) / 4096;
                            const uint64_t o = a0 + (r() % span) * 4096;
#if defined(_WIN32)
                            OVERLAPPED ov{};
                            ov.Offset = (DWORD) o;
                            ov.OffsetHigh = (DWORD) (o >> 32);
                            DWORD n = 0;
                            if (!ReadFile(h, buf, (DWORD) sz, &n, &ov)) break;
#else
                            if (::pread(h, buf, sz, (off_t) o) <= 0) break;
#endif
                        }
                        lat[q].push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
                        got[q] += (long long) sz;
                    }
#if defined(_WIN32)
                    if (h != INVALID_HANDLE_VALUE) CloseHandle(h);
                    VirtualFree(buf, 0, MEM_RELEASE);
#else
                    if (h >= 0) ::close(h);
                    std::free(buf);
#endif
                    (void) sink;
                });
            const double t0 = now_s();
            std::this_thread::sleep_for(std::chrono::seconds(3));
            stop = true;
            for (auto& t : th) t.join();
            const double dt = now_s() - t0;
            std::vector<double> all;
            long long b = 0;
            for (int q = 0; q < qd; ++q) { all.insert(all.end(), lat[q].begin(), lat[q].end()); b += got[q]; }
            std::sort(all.begin(), all.end());
            double mean = 0;
            for (double x : all) mean += x;
            mean = all.empty() ? 0 : mean / all.size();
            std::fprintf(stderr, "disk bench: %-8s %5zu KB x %2d at once: %7.0f MB/s, %6zu reads, mean %.2f ms, p95 %.2f ms\n",
                         mapped_reads ? "mapped" : "direct", sz / 1024, qd, b / 1048576.0 / dt, all.size(), mean,
                         all.empty() ? 0.0 : all[all.size() * 95 / 100]);
        };
        for (size_t sz : {(size_t) 128 << 10, (size_t) 832 << 10, (size_t) 4 << 20})
            for (int qd : {1, 4, 16, 32}) run(sz, qd, false);
        for (int qd : {1, 12}) run((size_t) 832 << 10, qd, true);
    }
    // after a prompt: the free slots of the tier filled with the experts picked most so far, in the background
    void tier_warm() {
        if (!tier.on() || !env_on("NEMO_TIER_WARM", true)) return;
        std::vector<std::pair<uint32_t, int>> v;   // (picks, key)
        for (size_t i = 0; i < L.size(); ++i)
            if (tier.has((int) i))
                for (int e = 0; e < n_expert; ++e)
                    if (const uint32_t f = freq[i * n_expert + e]; f > 0) v.emplace_back(f, (int) (i * n_expert + e));
        std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        std::vector<int> ups, dns;
        tier.begin();
        for (const auto& [f, key] : v)
            if (tier.want(key / n_expert, key % n_expert, ExpertTier::Later, ups, dns) < 0) break;
        tier.submit(ups, dns, ExpertTier::Later);
    }

    // the counters, and with NEMO_PROFILE=1 where a token's time went
    void report() {
        std::fprintf(stderr, "nemochonk: experts %ld hits, %ld copies, %ld on the CPU, %ld staged, %ld products on MMQ\n", hits,
                     misses, cpu_experts, staged_experts, mmq_experts);
        if (n_far > 0) std::fprintf(stderr, "nemochonk: %ld experts from the pinned layers to the GPU beside the lane\n", far_experts);
        if (tier.on())
            std::fprintf(stderr, "nemochonk: RAM tier (%s reads) %ld found, %ld read, %ld guessed, %.2f GB read at %.0f MB/s a reader, "
                         "the lane waited %.2f s for reads%s\n", tier.how(), tier.hits_, tier.misses_, tier.guessed_, tier.rd_bytes / 1073741824.0,
                         tier.rd_ns > 0 ? tier.rd_bytes / 1048576.0 / (tier.rd_ns * 1e-9) : 0.0, tier.wait_ns * 1e-9,
                         tier.rd_fail > 0 ? (", " + std::to_string(tier.rd_fail.load()) + " reads failed and came from the mapping").c_str() : "");
        if (prof && prof_tokens > 0)
            std::fprintf(stderr, "nemochonk: per token: GPU waits %.1f ms, routing %.2f ms, CPU lane %.1f ms, copies %.1f ms\n",
                         1e3 * t_wait / prof_tokens, 1e3 * t_route / prof_tokens, 1e3 * t_lane / prof_tokens,
                         1e3 * t_copy / prof_tokens);
        if (prof && prof_tokens > 0)
            std::fprintf(stderr, "nemochonk: per token: step %.2f ms, of which the output head %.2f ms; %ld experts split to the "
                         "GPU, waits for the split %.2f ms\n", 1e3 * t_step / prof_tokens, 1e3 * t_head / prof_tokens,
                         split_experts, 1e3 * t_split_join / prof_tokens);
        if (prof && guess_asked > 0)
            std::fprintf(stderr, "nemochonk: %ld experts guessed a layer ahead and asked of the file, %ld of them used\n",
                         guess_asked, guess_used);
        if (prof && gen_mmq_layers > 0)
            std::fprintf(stderr, "nemochonk: %ld layers' cached experts on MMQ\n", gen_mmq_layers);
        if (prof && t_moe_wall > 0)
            std::fprintf(stderr, "nemochonk: grouped experts per token: wall %.2f ms, GPU %.2f ms, fill copies %.2f ms "
                         "(thread-summed, %.2f GB/s), fill waits for the GPU %.2f ms, ring waits for a fill %.2f ms\n",
                         1e3 * t_moe_wall / prof_tokens, 1e3 * t_gpu_moe / prof_tokens, 1e-6 * fill_ns / prof_tokens,
                         fill_ns > 0 ? g_bytes / (fill_ns * 1e-9) / n_fill / 1e9 * n_fill : 0.0,
                         1e-6 * fillwait_ns / prof_tokens, 1e3 * t_ready / prof_tokens);
        if (prof && lane_calls > 0)
            std::fprintf(stderr, "nemochonk: CPU lane per call (%ld): quantize %.3f, up %.3f, relu2 %.3f, down %.3f, sum %.3f ms\n",
                         lane_calls, 1e3 * lane_ph[0] / lane_calls, 1e3 * lane_ph[1] / lane_calls, 1e3 * lane_ph[2] / lane_calls,
                         1e3 * lane_ph[3] / lane_calls, 1e3 * lane_ph[4] / lane_calls);
    }

    static bool env_on(const char* name, bool dflt) {
        const char* v = std::getenv(name);
        if (!v || !*v) return dflt;
        return !(std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0 || std::strcmp(v, "false") == 0);
    }

    // ---- the buffers of RowBufs
    static constexpr int SMALL_T = 72;   // (a step's tokens, and the head's rows when it wakes: GRAPH_T + MTP_REST_ROWS)
    RowBufs tok_bufs;                    // a generated token's set (its CUDA graphs hold these addresses)
    bool lending = false;                // a prompt's in the cache's last slots
    int lent = 0;                        // the slots it has now
    int row_w[8] = {};                   // bq .. bup's widths
    size_t group_ints(int P) const {     // (a row, a token and a first row a pick, a bound an expert, two ends a group)
        return (size_t) 3 * P * n_used + 3 * (size_t) n_expert;
    }
    // the attention's scratch for one token that reads `last` positions (mqa_prompt)
    size_t attn_token_bytes(int last) const {
        const int kq = std::min(last, idx_top_k);
        return attn_idx ? (size_t) last * (4 + 1) + (size_t) kq * (n_head * 4 + 4) + 16 : (size_t) last * (n_head * 4 + 4 + 1);
    }
    // b for passes of P tokens, T of them a dense product, R rows an expert's product, from `base` on: the bytes they take
    // (base null: those alone).  prompt: with what only a prompt uses
    size_t carve(RowBufs& b, uint8_t* base, int P, int T, int R, bool prompt) const {
        size_t at = 0;
        const auto take = [&](auto*& p, size_t bytes) {
            p = base ? reinterpret_cast<std::remove_reference_t<decltype(p)>>(base + at) : nullptr;
            at += (bytes + 255) / 256 * 256;
        };
        const size_t e = (size_t) E * 4, lt = (size_t) std::max(latent, 1) * 4;
        const int m = prompt && prompt_chunked ? std::min(T, pch) : T;   // (a prompt's mixers take pch tokens at a time)
        b.TMAX = T;
        b.RMAX = R;
        take(b.streams_b, P * n_stream * e);
        take(b.lat_b, P * lt);
        take(b.acc_b, P * lt);
        take(b.dcpu_b, T * lt);
        for (float** p : {&b.sc_b, &b.y_b, &b.f_b, &b.x_b, &b.mix_b}) take(*p, T * e);
        take(b.bq, std::max((size_t) T * n_expert, (size_t) m * row_w[0]) * 4);   // (the routers' too)
        float** mix[6] = {&b.bk, &b.bv, &b.ba, &b.bb, &b.bg, &b.bo};
        for (int i = 0; i < 6; ++i) take(*mix[i], (size_t) m * row_w[i + 1] * 4);
        take(b.bup, (size_t) T * row_w[7] * 4);
        if (mtp) {
            for (float** p : {&b.hid_b, &b.m_e, &b.m_h0, &b.m_h1, &b.m_out}) take(*p, T * e);
            take(b.m_cat, 2 * T * e);
        }
        if (prompt_chunked) {   // (a generated token's set: for the MTP head when it wakes)
            b.conv_tok = prompt ? (int) std::max<size_t>(1, std::min<size_t>(m, (16u << 20) / ((size_t) C * 4))) : 1;
            take(b.t_conv, (size_t) b.conv_tok * C * 4);
            b.p_attn_bytes = std::max(attn_token_bytes(max_ctx),
                                      std::min((size_t) 32 << 20, std::max((size_t) 2 << 20, (size_t) (prompt ? P : 1) << 16)));
            take(b.p_attn, b.p_attn_bytes);
        }
        int ffmax = 0;
        for (const Layer& l : L) ffmax = std::max(ffmax, l.n_ff_exp);
#if defined(NEMO_MMQ)
        namespace mq = strata::prefill::mmq;
        if (mmq_ctx) {
            take(b.mq_x, std::max(mq::q8_bytes(T, mq_cols), mq::q8_bytes(R, latent)));
            take(b.mq_h, mq::q8_bytes(R, ffmax));   // (NEMO_GEN_MMQ's too)
            if (prompt)
                for (const Layer& l : L)
                    if (k::tq_supported(l.up_type) || k::tq_supported(l.dn_type)) {
                        take(b.tq_q8, mq::matrix_bytes(8, ffmax, latent));
                        break;
                    }
        }
#endif
        if (!prompt) return at;
        b.n_ring = ring_for(P);
        take(b.ring, (size_t) b.n_ring * ring_slot);
        take(b.g_qall, k::native_q8_1_bytes(latent, 1) * P);
        take(b.g_qg, k::native_q8_1_bytes(latent, 1) * R);
        take(b.g_q3, k::native_q8_1_bytes(ffmax, 1) * R);
        take(b.g_t3, (size_t) R * ffmax * 4);
        take(b.g_t4, R * lt);
        take(b.g_tok, (size_t) P * n_used * 4);
        take(b.g_w, (size_t) P * n_used * 4);
        take(b.g_grp, group_ints(P) * 4);
        return at;
    }
    // a pass of T tokens: the rows of its dense products and of its experts'
    std::pair<int, int> pass_rows(int T) const {
        const int t = std::min(T, rows_cfg);
        return {t, std::max(t, (int) std::min<long>(group_rows_cfg, (long) T * n_used))};
    }
    int slots_for(int T) const {
        RowBufs b;
        const auto [t, r] = pass_rows(T);
        return (int) ((carve(b, nullptr, T, t, r, true) + 255 + slot_bytes - 1) / slot_bytes);   // (255: its alignment)
    }
    uint32_t slot_freq(int i) const {
        return slot_key[i] < 0 ? 0 : freq[(size_t) (slot_key[i] >> 16) * n_expert + (slot_key[i] & 0xFFFF)];
    }
    // the prompt's buffers for a pass of T tokens laid over the cache's last slots. Their experts go, those picked most
    // to the slots before them, in the place of ones picked less
    void lend_for(int T) {
        if (!lending) return;
        CK(cudaStreamSynchronize(s));   // (the pass before may still read where this one's buffers go)
        if (s_in) CK(cudaStreamSynchronize(s_in));
        const int need = slots_for(T);
        if (need > lent) {
            while (!adm_jobs.empty()) {   // (the copies on their way into those slots)
                adm_poll();
                std::this_thread::yield();
            }
            const int open = n_slots - need;
            std::vector<int> stay(open), go;
            std::iota(stay.begin(), stay.end(), 0);
            for (int i = open; i < n_slots - lent; ++i)
                if (slot_key[i] >= 0) go.push_back(i);
            const auto rank = [&](int i) { return std::make_tuple(slot_key[i] >= 0, slot_freq(i), slot_used[i]); };
            std::sort(stay.begin(), stay.end(), [&](int a, int b) { return rank(a) < rank(b); });
            std::sort(go.begin(), go.end(), [&](int a, int b) { return rank(b) < rank(a); });
            for (size_t k = 0; k < go.size(); ++k) {
                const int from = go[k], to = k < stay.size() ? stay[k] : -1;
                const int key = slot_key[from];
                slot_of.erase(key);
                if (to >= 0 && rank(to) < rank(from)) {
                    if (slot_key[to] >= 0) slot_of.erase(slot_key[to]);
                    CK(cudaMemcpyAsync(slots + (size_t) to * slot_bytes, slots + (size_t) from * slot_bytes, slot_bytes,
                                       cudaMemcpyDeviceToDevice, s));
                    slot_key[to] = key;
                    slot_used[to] = slot_used[from];
                    slot_of[key] = to;
                }
                slot_key[from] = -1;
            }
            CK(cudaStreamSynchronize(s));
            lent = need;
        }
        const auto [t, r] = pass_rows(T);
        const uintptr_t at = (uintptr_t) (slots + (size_t) (n_slots - need) * slot_bytes);
        carve(*this, (uint8_t*) ((at + 255) / 256 * 256), T, t, r, true);
    }
    // the prompt is read: its slots are the cache's again, filled with the experts it lacks that were picked most
    void take_back() {
        if (lent == 0) return;
        CK(cudaStreamSynchronize(s));
        if (s_in) CK(cudaStreamSynchronize(s_in));
        const int first = n_slots - lent;
        lent = 0;
        if (!lane || !bounce) return;   // (without the lane every expert picked is copied in anyway)
        const double t0 = now_s();
        std::vector<std::pair<uint32_t, int>> want;   // (picks, key)
        for (int li = 0; li < n_layer; ++li) {
            if (L[li].ffn != Ffn::Moe || L[li].no_cache) continue;
            for (int e = 0; e < n_expert; ++e)
                if (const uint32_t f = freq[(size_t) li * n_expert + e]; f > 1 && slot_of.find(li << 16 | e) == slot_of.end())
                    want.emplace_back(f, li << 16 | e);
        }
        const size_t n = std::min(want.size(), (size_t) (n_slots - first));
        std::partial_sort(want.begin(), want.begin() + (long) n, want.end(), std::greater<>());
        want.resize(n);
        std::sort(want.begin(), want.end(), [](const auto& a, const auto& b) { return a.second < b.second; });   // (the file's order)
        std::vector<int> ts(n, -1);   // (its place in the RAM tier)
        std::vector<std::pair<const void*, size_t>> reads;
        for (size_t i = 0; i < n; ++i) {
            const int li = want[i].second >> 16, e = want[i].second & 0xFFFF;
            const Layer& l = L[li];
            if (tier.has(li)) ts[i] = tier.ready_slot(li, e);
            if (ts[i] >= 0) continue;
            reads.emplace_back(l.host_up + (size_t) e * l.up_bytes, l.up_bytes);
            reads.emplace_back(l.host_dn + (size_t) e * l.dn_bytes, l.dn_bytes);
        }
        if (!reads.empty()) gen_prefetch(std::move(reads));
        for (size_t i0 = 0; i0 < n; i0 += (size_t) n_bounce) {
            const int nb = (int) std::min(n - i0, (size_t) n_bounce);
            pool->run(nb, [&](int b) {
                const size_t i = i0 + (size_t) b;
                const int e = want[i].second & 0xFFFF;
                const Layer& l = L[want[i].second >> 16];
                uint8_t* h = bounce + (size_t) b * slot_bytes;
                if (ts[i] >= 0) {
                    std::memcpy(h, tier.up(ts[i]), l.up_bytes);
                    std::memcpy(h + l.up_bytes, tier.dn(ts[i]), l.dn_bytes);
                    return;
                }
                fill_expert(b, l, e, h);
                if (ram_free) {
                    ramfree::drop(l.host_up + (size_t) e * l.up_bytes, l.up_bytes);
                    ramfree::drop(l.host_dn + (size_t) e * l.dn_bytes, l.dn_bytes);
                }
            });
            for (int b = 0; b < nb; ++b) {
                const size_t i = i0 + (size_t) b;
                const int key = want[i].second, sl = first + (int) i;
                const Layer& l = L[key >> 16];
                if (ts[i] >= 0) tier.unpin(ts[i]);
                CK(cudaMemcpyAsync(slots + (size_t) sl * slot_bytes, bounce + (size_t) b * slot_bytes, l.up_bytes + l.dn_bytes,
                                   cudaMemcpyHostToDevice, s));
                slot_key[sl] = key;
                slot_used[sl] = ++tick;
                slot_of[key] = sl;
            }
            CK(cudaStreamSynchronize(s));
        }
        if (prof)
            std::fprintf(stderr, "nemochonk: %zu experts into the %d slots the prompt had, %.0f ms\n", n, n_slots - first,
                         (now_s() - t0) * 1e3);
    }

    // the slot holding expert e of layer li, -1 when the cache doesn't hold it
    int find_slot(int li, int e) {
        auto it = slot_of.find(li << 16 | e);
        if (it == slot_of.end()) return -1;
        slot_used[it->second] = ++tick;
        return it->second;
    }

    // the slot a newly admitted expert goes into: a free one, else (lane: only when it is picked more often) the
    // least used; -1 for none
    int admit_slot(int li, int e) {
        adm_poll();
        const int n_open = n_slots - lent;
        int victim = -1;
        for (int i = 0; i < n_open; ++i) {
            if (!adm_busy.empty() && adm_busy[i]) continue;
            if (slot_key[i] < 0) return i;
            if (victim < 0 || slot_used[i] < slot_used[victim]) victim = i;
        }
        if (!lane) return victim;
        if (admit_left <= 0) return -1;
        // (the lane: the least picked slot, if this expert is picked more)
        int lf = -1;
        uint32_t lfv = 0;
        for (int i = 0; i < n_open; ++i) {
            if (slot_key[i] < 0) continue;   // (a slot being filled)
            const uint32_t f = freq[(size_t) (slot_key[i] >> 16) * n_expert + (slot_key[i] & 0xFFFF)];
            if (lf < 0 || f < lfv || (f == lfv && slot_used[i] < slot_used[lf])) { lf = i; lfv = f; }
        }
        if (freq[(size_t) li * n_expert + e] <= lfv + 1) return -1;
        --admit_left;
        return lf;
    }

    // An admission from the mapped file without holding the host: the slot leaves the cache now, a thread of its own
    // copies the expert into a pinned buffer and over PCIe on stream s2 (after the work queued on s so far, which may
    // still read the slot's old expert), and the slot joins the cache once that copy is done (adm_poll: s waits for
    // it).  A pageable cudaMemcpyAsync held the host ~0.5 ms an expert.  NEMO_ADMIT_ASYNC=0: copy_in's copies
    struct AdmJob { int sl, li, e, buf, ts = -1; cudaEvent_t ready, done; std::atomic<int> state{0}; };   // 1 copied, 2 polled
    bool adm_async = false;
    int n_adm = 0;
    uint8_t* adm_h = nullptr;
    std::vector<std::unique_ptr<AdmJob>> adm_jobs;   // in flight, oldest first
    std::vector<char> adm_busy, adm_buf_busy;
    std::deque<AdmJob*> adm_q;
    std::mutex adm_m;
    std::condition_variable adm_cv;
    std::vector<cudaEvent_t> adm_ev_free;
    void adm_init() {
        n_adm = env_int("NEMO_ADMIT_BUFS", 8, 1, 64);
        if (!s2) CK(cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking));
        CK(cudaMallocHost(&adm_h, (size_t) n_adm * slot_bytes));
        adm_busy.assign(n_slots, 0);
        adm_buf_busy.assign(n_adm, 0);
        adm_async = true;
        std::thread([this] {
            if (ram_free) ramfree::thread_priority(true);   // (what it copies to the GPU, the RAM's first to go)
            for (;;) {
                AdmJob* j;
                {
                    std::unique_lock<std::mutex> lk(adm_m);
                    adm_cv.wait(lk, [&] { return !adm_q.empty(); });
                    j = adm_q.front();
                    adm_q.pop_front();
                }
                const Layer& l = L[j->li];
                uint8_t* h = adm_h + (size_t) j->buf * slot_bytes;
                if (j->ts >= 0) {   // (from the RAM tier, pinned there until copied)
                    std::memcpy(h, tier.up(j->ts), l.up_bytes);
                    std::memcpy(h + l.up_bytes, tier.dn(j->ts), l.dn_bytes);
                    tier.unpin(j->ts);
                } else {
                    const uint8_t* up = l.host_up + (size_t) j->e * l.up_bytes;
                    const uint8_t* dn = l.host_dn + (size_t) j->e * l.dn_bytes;
                    if (ram_free) { ramfree::drop(up, l.up_bytes); ramfree::drop(dn, l.dn_bytes); }   // (read again low)
                    std::memcpy(h, up, l.up_bytes);
                    std::memcpy(h + l.up_bytes, dn, l.dn_bytes);
                    if (ram_free) { ramfree::drop(up, l.up_bytes); ramfree::drop(dn, l.dn_bytes); }
                }
                CK(cudaStreamWaitEvent(s2, j->ready, 0));
                CK(cudaMemcpyAsync(slots + (size_t) j->sl * slot_bytes, h, l.up_bytes + l.dn_bytes, cudaMemcpyHostToDevice, s2));
                CK(cudaEventRecord(j->done, s2));
                j->state.store(1, std::memory_order_release);
            }
        }).detach();
    }
    cudaEvent_t adm_event() {
        if (adm_ev_free.empty()) {
            cudaEvent_t ev;
            CK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
            return ev;
        }
        cudaEvent_t ev = adm_ev_free.back();
        adm_ev_free.pop_back();
        return ev;
    }
    // the admissions the thread has queued on s2: s waits for each, the slot joins the cache; a pinned buffer is free
    // again once its copy is done on the GPU
    void adm_poll() {
        if (!adm_async) return;
        for (auto& j : adm_jobs) {
            if (j->state.load(std::memory_order_acquire) != 1) continue;
            CK(cudaStreamWaitEvent(s, j->done, 0));
            const int key = j->li << 16 | j->e;
            slot_key[j->sl] = key;
            slot_used[j->sl] = ++tick;
            slot_of[key] = j->sl;
            adm_busy[j->sl] = 0;
            j->state.store(2);
        }
        for (size_t k = 0; k < adm_jobs.size();) {
            AdmJob* j = adm_jobs[k].get();
            if (j->state.load() == 2 && cudaEventQuery(j->done) == cudaSuccess) {
                if (j->buf >= 0) adm_buf_busy[j->buf] = 0;
                adm_ev_free.push_back(j->ready);
                adm_ev_free.push_back(j->done);
                adm_jobs.erase(adm_jobs.begin() + (long) k);
            } else {
                ++k;
            }
        }
    }
    void copy_in_host(int sl, int li, int e) {
        if (!adm_async) { copy_in(sl, li, e); return; }
        if (const Layer& l = L[li]; l.pinned) {   // (straight from the mapped pages: no buffer, no thread)
            if (slot_key[sl] >= 0) slot_of.erase(slot_key[sl]);
            slot_key[sl] = -1;
            adm_busy[sl] = 1;
            auto j = std::make_unique<AdmJob>();
            j->sl = sl; j->li = li; j->e = e; j->buf = -1;
            j->ready = adm_event();
            j->done = adm_event();
            uint8_t* d = slots + (size_t) sl * slot_bytes;
            CK(cudaEventRecord(j->ready, s));
            CK(cudaStreamWaitEvent(s2, j->ready, 0));
            CK(cudaMemcpyAsync(d, l.host_up + (size_t) e * l.up_bytes, l.up_bytes, cudaMemcpyHostToDevice, s2));
            CK(cudaMemcpyAsync(d + l.up_bytes, l.host_dn + (size_t) e * l.dn_bytes, l.dn_bytes, cudaMemcpyHostToDevice, s2));
            CK(cudaEventRecord(j->done, s2));
            j->state.store(1, std::memory_order_release);
            adm_jobs.push_back(std::move(j));
            return;
        }
        int buf = -1;
        for (int b = 0; b < n_adm; ++b)
            if (!adm_buf_busy[b]) { buf = b; break; }
        if (buf < 0) return;   // (every buffer in flight: this one stays out)
        const double t = prof ? now_s() : 0;
        if (slot_key[sl] >= 0) slot_of.erase(slot_key[sl]);
        slot_key[sl] = -1;
        adm_busy[sl] = 1;
        adm_buf_busy[buf] = 1;
        auto j = std::make_unique<AdmJob>();
        j->sl = sl; j->li = li; j->e = e; j->buf = buf;
        if (tier.has(li)) j->ts = tier.ready_slot(li, e);
        j->ready = adm_event();
        j->done = adm_event();
        CK(cudaEventRecord(j->ready, s));
        AdmJob* jp = j.get();
        adm_jobs.push_back(std::move(j));
        {
            std::lock_guard<std::mutex> lk(adm_m);
            adm_q.push_back(jp);
        }
        adm_cv.notify_one();
        if (prof) t_copy += now_s() - t;
    }

    // an expert's two matrices to d on stream st: from the RAM tier when it holds them read, else the mapped file (a
    // copy from pageable memory has left it when the call returns, so the slot needs no pin past it)
    void h2d_expert(uint8_t* d, const Layer& l, int li, int e, cudaStream_t st) {
        const int ts = tier.has(li) ? tier.ready_slot(li, e) : -1;
        CK(cudaMemcpyAsync(d, ts >= 0 ? tier.up(ts) : l.host_up + (size_t) e * l.up_bytes, l.up_bytes, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d + l.up_bytes, ts >= 0 ? tier.dn(ts) : l.host_dn + (size_t) e * l.dn_bytes, l.dn_bytes,
                           cudaMemcpyHostToDevice, st));
        if (ts >= 0) tier.unpin(ts);
    }
    void copy_in(int sl, int li, int e, const uint8_t* dsrc = nullptr) {   // (dsrc: from the GPU, a ring slot)
        const double t = prof ? now_s() : 0;
        if (slot_key[sl] >= 0) slot_of.erase(slot_key[sl]);
        const Layer& l = L[li];
        uint8_t* d = slots + (size_t) sl * slot_bytes;
        if (dsrc) {
            CK(cudaMemcpyAsync(d, dsrc, l.up_bytes + l.dn_bytes, cudaMemcpyDeviceToDevice, s));
        } else {
            h2d_expert(d, l, li, e, s);
        }
        const int key = li << 16 | e;
        slot_key[sl] = key;
        slot_used[sl] = ++tick;
        slot_of[key] = sl;
        if (prof) t_copy += now_s() - t;
    }

    // the CPU lane's part of a layer: each expert (from the mapped file) for the tokens that picked it, its weights
    // read once for all of them (a chunk of rows stays in the core's cache from one token to the next); each token's
    // weighted sum, in the order of its own picks, into h_acc_b
    // (launch: the GPU's own experts, queued by this thread once the workers have the up products)
    void lane_experts(const Layer& l, const std::vector<std::pair<int, std::vector<std::pair<int, float>>>>& cpu, int T,
                      const std::function<void()>* launch = nullptr) {
        const int ne = (int) cpu.size(), F = l.n_ff_exp;
        const size_t up_rb = l.up_bytes / F, dn_rb = l.dn_bytes / latent;
        std::vector<int> first(ne + 1, 0);   // each expert's pairs: first[m] .. first[m + 1] - 1
        for (int m = 0; m < ne; ++m) first[m + 1] = first[m] + (int) cpu[m].second.size();
        const int np = first[ne];
        if ((int) hid.size() < np) {
            hid.resize(np, std::vector<float>(F));
            dout.resize(np, std::vector<float>(latent));
            q_hid.resize(np);
        }
        std::vector<char> used(T, 0);
        for (const auto& c : cpu)
            for (const auto& tw : c.second) used[tw.first] = 1;
        // the RAM tier: each expert's slot, its missing reads queued now (ups first: the up products come first); the
        // ones it holds already are computed first, the read ones in the order asked
        const int li = (int) (&l - L.data());
        std::vector<int> ts(ne, -1), perm(ne);
        std::iota(perm.begin(), perm.end(), 0);
        if (tier.has(li)) {
            std::vector<int> ups, dns, late;
            tier.begin();
            int k = 0;
            for (int m = 0; m < ne; ++m) {
                const size_t before = ups.size();
                ts[m] = tier.want(li, cpu[m].first, ExpertTier::Now, ups, dns);
                if (ups.size() == before) perm[k++] = m;
                else late.push_back(m);
            }
            for (int m : late) perm[k++] = m;
            tier.submit(ups, dns, ExpertTier::Now);
        }
        auto wup = [&](int m) { return ts[m] >= 0 ? tier.up(ts[m]) : l.host_up + (size_t) cpu[m].first * l.up_bytes; };
        auto wdn = [&](int m) { return ts[m] >= 0 ? tier.dn(ts[m]) : l.host_dn + (size_t) cpu[m].first * l.dn_bytes; };
        double tp = prof ? now_s() : 0;
        auto phase = [&](int i) {
            if (!prof) return;
            const double tn = now_s();
            lane_ph[i] += tn - tp;
            tp = tn;
        };
        for (int t = 0; t < T; ++t)
            if (used[t]) g4cpu::quantize(h_lat_b + (size_t) t * latent, latent, q_lat_b[t]);
        phase(0);
        const int upc = lane_up_chunk, upn = (F + upc - 1) / upc;
        // (a chunk of whole 256s: each task also squares its rows and quantizes its blocks, no phase of their own)
        const bool fused = upc % 256 == 0 && F % 256 == 0;
        auto relu2 = [](float* h, int n) {
            for (int i = 0; i < n; ++i) {
                if (!(h[i] > 0.0f)) { h[i] = 0.0f; continue; }   // (the clamp's 0 without the tanh: the same bits)
                const float c = std::max(16.0f * std::tanh(h[i] * (1.0f / 16.0f)), 0.0f);
                h[i] = c * c;
            }
        };
        if (fused)
            for (int k = 0; k < np; ++k) g4cpu::quantize_prepare(F, q_hid[k]);
        pool->run(ne * upn, [&](int it) {
            const int m = perm[it / upn], r0 = (it % upn) * upc, r1 = std::min(F, r0 + upc);
            const uint8_t* w = wup(m);
            for (int k = first[m]; k < first[m + 1]; ++k) {
                g4cpu::rows(l.up_type, w, up_rb, r0, r1, q_lat_b[cpu[m].second[k - first[m]].first], hid[k].data() + r0);
                if (fused) {
                    relu2(hid[k].data() + r0, r1 - r0);
                    if (l.dn_signs_h) strata::hadamard128(hid[k].data() + r0, l.dn_signs_h + r0, r1 - r0);
                    g4cpu::quantize_range(hid[k].data(), r0 / 256, r1 / 256, q_hid[k]);
                }
            }
        }, launch);
        phase(1);
        if (!fused)
            pool->run(np, [&](int k) {
                relu2(hid[k].data(), F);
                if (l.dn_signs_h) strata::hadamard128(hid[k].data(), l.dn_signs_h, F);
                g4cpu::quantize(hid[k].data(), F, q_hid[k]);
            });
        phase(2);
        const int dnc = lane_dn_chunk, dnn = (latent + dnc - 1) / dnc;
        pool->run(ne * dnn, [&](int it) {
            const int m = perm[it / dnn], r0 = (it % dnn) * dnc, r1 = std::min(latent, r0 + dnc);
            const uint8_t* w = wdn(m);
            for (int k = first[m]; k < first[m + 1]; ++k)
                g4cpu::rows(l.dn_type, w, dn_rb, r0, r1, q_hid[k], dout[k].data() + r0);
        });
        phase(3);
        // each token's pairs in the order it picked them (the order token at a time sums them in)
        std::vector<std::vector<std::pair<int, float>>> mine(T);   // (pair, weight)
        std::vector<std::pair<int, int>> order;                     // (token's pick rank, pair) by token
        for (int m = 0; m < ne; ++m)
            for (int k = first[m]; k < first[m + 1]; ++k) {
                const auto& tw = cpu[m].second[k - first[m]];
                mine[tw.first].emplace_back(k, tw.second);
            }
        for (int t = 0; t < T; ++t) {
            auto& v = mine[t];
            std::sort(v.begin(), v.end(), [&](const std::pair<int, float>& a, const std::pair<int, float>& b) {
                return pick_rank[(size_t) t * n_expert + pair_expert(cpu, first, a.first)] <
                       pick_rank[(size_t) t * n_expert + pair_expert(cpu, first, b.first)];
            });
            float* out = h_acc_b + (size_t) t * latent;
            for (int j = 0; j < latent; ++j) {
                float a = 0.0f;
                for (const auto& [k, w] : v) a += w * dout[k][j];
                out[j] = a;
            }
        }
        phase(4);
        ++lane_calls;
    }
    // NEMO_LANE_BENCH=1: one MoE layer's experts from the file, up and down for one token: one core, then the pool
    void lane_bench() {
        int li = -1;
        for (int i = 0; i < n_layer && li < 0; ++i) if (L[i].ffn == Ffn::Moe) li = i;
        const Layer& l = L[li];
        const int F = l.n_ff_exp, ne = 64;
        const size_t up_rb = l.up_bytes / F, dn_rb = l.dn_bytes / latent;
        std::vector<float> xl(latent, 0.5f), h(F), o(latent);
        for (int i = 0; i < latent; ++i) xl[i] = std::sin(0.37f * i);
        g4cpu::Q8 qx, qh;
        g4cpu::quantize(xl.data(), latent, qx);
        for (int i = 0; i < F; ++i) h[i] = std::cos(0.11f * i);
        g4cpu::quantize(h.data(), F, qh);
        for (int rep = 0; rep < 3; ++rep) {
            double t0 = now_s();
            for (int e = 0; e < ne; ++e) g4cpu::rows(l.up_type, l.host_up + (size_t) e * l.up_bytes, up_rb, 0, F, qx, h.data());
            const double tu = now_s() - t0;
            t0 = now_s();
            for (int e = 0; e < ne; ++e) g4cpu::rows(l.dn_type, l.host_dn + (size_t) e * l.dn_bytes, dn_rb, 0, latent, qh, o.data());
            const double td = now_s() - t0;
            t0 = now_s();
            for (int e = 0; e < ne; ++e)
                pool->run((F + 127) / 128, [&](int it) {
                    const int r0 = it * 128, r1 = std::min(F, r0 + 128);
                    float tmp[128];
                    g4cpu::rows(l.up_type, l.host_up + (size_t) e * l.up_bytes, up_rb, r0, r1, qx, tmp);
                });
            const double tp = now_s() - t0;
            std::fprintf(stderr, "nemochonk: lane bench %d (%s up, %s down): one core %.3f ms an up, %.3f a down "
                         "(%.1f GB/s); %d threads %.3f ms an up\n", rep, strata::ggml_type_name(l.up_type),
                         strata::ggml_type_name(l.dn_type), tu / ne * 1e3, td / ne * 1e3,
                         (double) ne * (l.up_bytes + l.dn_bytes) / (tu + td) / 1e9, pool->size(), tp / ne * 1e3);
        }
    }
    // the rows a lane task takes: an up's (of F) and a down's (of the latent); NEMO_UP_CHUNK / NEMO_DN_CHUNK
    int lane_up_chunk = env_int("NEMO_UP_CHUNK", 256, 16, 1 << 16), lane_dn_chunk = env_int("NEMO_DN_CHUNK", 64, 8, 1 << 16);
    static int env_int(const char* name, int dflt, int lo, int hi) {
        const char* v = std::getenv(name);
        return v == nullptr ? dflt : std::max(lo, std::min(hi, std::atoi(v)));
    }
    // NEMO_LANE_BENCH2=K: the lane as a generated token runs it - K random experts of a random MoE layer, one token -
    // 300 calls over all the layers (cold, from the mapped file), then the same 300 calls again (now in the page cache
    // and the working set), the phases per call each time
    void lane_bench2(int K) {
        std::vector<int> moe;
        for (int i = 0; i < n_layer; ++i) if (L[i].ffn == Ffn::Moe && !L[i].no_cache) moe.push_back(i);
        if (moe.empty()) return;
        std::mt19937 rng(7);
        std::vector<std::pair<int, std::vector<int>>> calls;
        for (int c = 0; c < 300; ++c) {
            const int li = moe[rng() % moe.size()];
            std::vector<int> es;
            while ((int) es.size() < K) {
                const int e = (int) (rng() % n_expert);
                if (std::find(es.begin(), es.end(), e) == es.end()) es.push_back(e);
            }
            calls.emplace_back(li, es);
        }
        for (int i = 0; i < latent; ++i) h_lat_b[i] = std::sin(0.37f * i);
        for (int rep = 0; rep < 2; ++rep) {
            const bool pf = prof;
            prof = true;
            for (double& x : lane_ph) x = 0;
            lane_calls = 0;
            const double t0 = now_s();
            for (const auto& [li, es] : calls) {
                std::vector<std::pair<int, std::vector<std::pair<int, float>>>> cpu;
                for (int k = 0; k < (int) es.size(); ++k) {
                    pick_rank[es[k]] = k;
                    cpu.push_back({es[k], {{0, 0.1f}}});
                }
                lane_experts(L[li], cpu, 1);
            }
            const double tt = now_s() - t0;
            std::fprintf(stderr, "nemochonk: lane bench2 %s, %d experts a call: %.3f ms a call (quantize %.3f, up %.3f, "
                         "relu2 %.3f, down %.3f, sum %.3f)\n", rep ? "again" : "cold", K, tt / calls.size() * 1e3,
                         lane_ph[0] / lane_calls * 1e3, lane_ph[1] / lane_calls * 1e3, lane_ph[2] / lane_calls * 1e3,
                         lane_ph[3] / lane_calls * 1e3, lane_ph[4] / lane_calls * 1e3);
            prof = pf;
            for (double& x : lane_ph) x = 0;
            lane_calls = 0;
        }
    }
    double lane_ph[5] = {};
    long lane_calls = 0;
    static int pair_expert(const std::vector<std::pair<int, std::vector<std::pair<int, float>>>>& cpu,
                           const std::vector<int>& first, int k) {
        const int m = (int) (std::upper_bound(first.begin(), first.end(), k) - first.begin()) - 1;
        return cpu[m].first;
    }

    // gdp for T tokens: the projections batched (mvb), the convolution and the recurrence token after token
    void gdp_batch(Layer& l, int T) {
        if (T > GROUP_FROM && t_conv) {   // (a prompt's batch: PCH tokens at a time, the projections' rows that many)
            for (int c = 0; c < T; c += pch) gdp_prompt(l, std::min(pch, T - c), x_b + (size_t) c * E, mix_b + (size_t) c * E);
            return;
        }
        mvb(l.q, x_b, bq, T);
        mvb(l.k, x_b, bk, T);
        mvb(l.v, x_b, bv, T);
        mvb(l.alpha, x_b, ba, T);
        mvb(l.beta, x_b, bb, T);
        mvb(l.gate, x_b, bg, T);
        gdp_tokens(l, T);   // (t1's layout: q | k | v, as gdp's)
    }
    void gdp_prompt(Layer& l, int T, const float* xb, float* mixo) {
        const int nq = l.q.n_out, nk = l.k.n_out, nv = l.v.n_out;
        mvb(l.q, xb, bq, T);
        mvb(l.k, xb, bk, T);
        mvb(l.v, xb, bv, T);
        mvb(l.alpha, xb, ba, T);
        mvb(l.beta, xb, bb, T);
        mvb(l.gate, xb, bg, T);
        {
            // a prompt's batch: the convolution and the recurrence over conv_tok tokens in one launch each, the state
            // kept on chip between them, then the gate and the norm for all of them (the same operations, token by token)
            for (int t0 = 0; t0 < T; t0 += conv_tok) {
                const int n = std::min(conv_tok, T - t0);
                k_conv_silu_seq<<<nblk(C), TB, 0, s>>>(bq + (size_t) t0 * nq, bk + (size_t) t0 * nk, bv + (size_t) t0 * nv,
                                                       nq, nk, l.conv_state, l.conv_w, t_conv, C, n);
                if (prompt_kernels) {   // (the same bits)
                    float *al = ba + (size_t) t0 * l.alpha.n_out, *be = bb + (size_t) t0 * l.beta.n_out;
                    nemo::k_gdp_prep<128, 3><<<dim3(4 * H, n), 128, 0, s>>>(t_conv, al, be, l.dt_b, l.ssm_a, decay_min, H,
                                                                            (size_t) C, (size_t) l.alpha.n_out,
                                                                            (size_t) l.beta.n_out);
                    nemo::k_gdp_seq<128, 64, 3><<<H, 256, 0, s>>>(t_conv, al, be, l.state, bo + (size_t) t0 * H * DV, H, n,
                                                                  (size_t) C, (size_t) l.alpha.n_out,
                                                                  (size_t) l.beta.n_out, (size_t) H * DV);
                    continue;
                }
                k_gdp<128, 64, 3><<<H, 256, 0, s>>>(t_conv, ba + (size_t) t0 * l.alpha.n_out, bb + (size_t) t0 * l.beta.n_out,
                                                    l.dt_b, l.ssm_a, decay_min, l.state, bo + (size_t) t0 * H * DV, H, n,
                                                    (size_t) C, (size_t) l.alpha.n_out, (size_t) l.beta.n_out,
                                                    (size_t) H * DV);
            }
            k_mul_silu<<<nblk((long) T * H * DV), TB, 0, s>>>(bo, bg, T * H * DV);
            k_rms_rows<<<H * T, 64, 0, s>>>(bo, nullptr, bo, DV, eps);
            k_mul_rows<<<nblk((long) T * H * DV), TB, 0, s>>>(bo, l.ssm_norm, T * H * DV, H * DV);
            mvb(l.o, bo, mixo, T);
        }
    }
    void gdp_tokens(Layer& l, int T) {
        const int nq = l.q.n_out, nk = l.k.n_out, nv = l.v.n_out;
        for (int t = 0; t < T; ++t) {
            CK(cudaMemcpyAsync(t1, bq + (size_t) t * nq, (size_t) nq * 4, cudaMemcpyDeviceToDevice, s));
            CK(cudaMemcpyAsync(t1 + nq, bk + (size_t) t * nk, (size_t) nk * 4, cudaMemcpyDeviceToDevice, s));
            CK(cudaMemcpyAsync(t1 + nq + nk, bv + (size_t) t * nv, (size_t) nv * 4, cudaMemcpyDeviceToDevice, s));
            k_conv_silu<<<nblk(C), TB, 0, s>>>(t1, l.conv_state, l.conv_w, t2, C);
            CK(cudaMemcpyAsync(t3, ba + (size_t) t * l.alpha.n_out, (size_t) l.alpha.n_out * 4, cudaMemcpyDeviceToDevice, s));
            CK(cudaMemcpyAsync(t3 + 64, bb + (size_t) t * l.beta.n_out, (size_t) l.beta.n_out * 4, cudaMemcpyDeviceToDevice, s));
            float* go = bo + (size_t) t * H * DV;
            k_gdp<128, 64, 3><<<H, 256, 0, s>>>(t2, t3, t3 + 64, l.dt_b, l.ssm_a, decay_min, l.state, go, H);
            k_mul_silu<<<nblk(H * DV), TB, 0, s>>>(go, bg + (size_t) t * H * DV, H * DV);
            k_rms_rows<<<H, 64, 0, s>>>(go, nullptr, go, DV, eps);
            k_mul<<<nblk(H * DV), TB, 0, s>>>(go, l.ssm_norm, H * DV);
            if (mtp && T <= GRAPH_T && t < T - 1) {   // (a check's tokens: where to go back to)
                CK(cudaMemcpyAsync(l.snap_state[t], l.state, (size_t) H * DK * DV * 4, cudaMemcpyDeviceToDevice, s));
                CK(cudaMemcpyAsync(l.snap_conv[t], l.conv_state, (size_t) 3 * C * 4, cudaMemcpyDeviceToDevice, s));
            }
        }
        mvb(l.o, bo, mix_b, T);
    }

    // mqa for T tokens at positions p ..: every token's key, value and indexer key written first, then each token's
    // attention over the positions up to its own
    void mqa_batch(Layer& l, int T, int p) {
        const int nq = n_head * head;
        if (T > GROUP_FROM && t_conv) {   // (a prompt's batch: PCH tokens at a time, each reading the ones before)
            for (int c = 0; c < T; c += pch) {
                const int n = std::min(pch, T - c);
                const float* xb = x_b + (size_t) c * E;
                mvb(l.q, xb, bq, n);
                mvb(l.k, xb, bk, n);
                mvb(l.v, xb, bv, n);
                mvb(l.ik, xb, ba, n);
                mqa_prompt(l, n, p + c, xb, mix_b + (size_t) c * E);
            }
            return;
        }
        mvb(l.q, x_b, bq, T);
        mvb(l.k, x_b, bk, T);
        mvb(l.v, x_b, bv, T);
        mvb(l.ik, x_b, ba, T);
        for (int t = 0; t < T; ++t) {
            k_to_f16<<<nblk(head), TB, 0, s>>>(bk + (size_t) t * head, l.Kc + (size_t) (p + t) * head, head);
            k_to_f16<<<nblk(head), TB, 0, s>>>(bv + (size_t) t * head, l.Vc + (size_t) (p + t) * head, head);
            k_layernorm<<<1, 128, 0, s>>>(ba + (size_t) t * idx_dim, l.ik_norm, l.ik_norm_b, t3, idx_dim, ln_eps);
            k_to_f16<<<nblk(idx_dim), TB, 0, s>>>(t3, l.IKc + (size_t) (p + t) * idx_dim, idx_dim);
        }
        for (int t = 0; t < T; ++t) {
            const int n_pos = p + t + 1;
            const float* xin = x_b + (size_t) t * E;
            const uint8_t* kp = nullptr;
            if (n_pos > idx_top_k) kp = indexer_keep(l, xin, n_pos);
            if (attn_idx) {   // (only the positions read: a long context's attention costs its top k, not every position)
                const int k = idx_top_k, cnt = std::min(n_pos, k);
                k_keep_idx<<<1, 1024, 0, s>>>(kp, n_pos, k, a_idx);
                k_attn_scores_idx<<<nblk((long) cnt * 32), TB, 0, s>>>(bq + (size_t) t * nq, l.Kc, a_idx, scores, n_head,
                                                                       head, n_pos, k, 1.0f / std::sqrt((float) head));
                const int nch = (cnt + PV_CHUNK - 1) / PV_CHUNK, tb = std::min(head, 1024);
                k_softmax_rows<<<n_head, TB, 0, s>>>(scores, pv_z, k, cnt);
                k_pv_split<<<dim3(nch, (n_head + 7) / 8), tb, 0, s>>>(scores, l.Vc, a_idx, pv_part, head, k, cnt, n_head);
                k_pv_reduce<<<n_head, tb, 0, s>>>(pv_part, pv_z, bo + (size_t) t * nq, nch, n_head, head);
                continue;
            }
            k_attn_scores<<<nblk((long) n_pos * 32), TB, 0, s>>>(bq + (size_t) t * nq, l.Kc, kp, scores, n_head, head,
                                                                  n_pos, 1.0f / std::sqrt((float) head));
            k_attn_out<<<n_head, TB, 0, s>>>(scores, l.Vc, bo + (size_t) t * nq, head, n_pos);
        }
        mvb(l.o, bo, mix_b, T);
    }

    // mqa_batch for a prompt's batch: the caches' rows written in one launch each, then the attention of up to tc
    // tokens at once (each token a row of blocks; scores, indexer scores and keep side by side in p_attn).  Each token's
    // operations are the ones mqa_batch's token loop gives it
    void mqa_prompt(Layer& l, int T, int p, const float* xb, float* mixo) {
        const int nq = n_head * head;
        k_to_f16<<<nblk((long) T * head), TB, 0, s>>>(bk, l.Kc + (size_t) p * head, T * head);
        k_to_f16<<<nblk((long) T * head), TB, 0, s>>>(bv, l.Vc + (size_t) p * head, T * head);
        k_layernorm<<<dim3(1, T), 128, 0, s>>>(ba, l.ik_norm, l.ik_norm_b, bb, idx_dim, ln_eps, idx_dim, idx_dim);
        k_to_f16<<<nblk((long) T * idx_dim), TB, 0, s>>>(bb, l.IKc + (size_t) p * idx_dim, T * idx_dim);
        const float scale = 1.0f / std::sqrt((float) head), isc = 1.0f / std::sqrt((float) (idx_dim * idx_heads));
        const int last = p + T;   // (the batch's last token reads this many positions)
        // (attn_idx: a token's scores a row of its top k, not of every position - more tokens at once at long contexts)
        const int tc = (int) std::max<size_t>(1, std::min<size_t>(T, p_attn_bytes / attn_token_bytes(last)));
        const bool tiles = prompt_kernels == 1 && n_head == 16 && head == 256;
        for (int t0 = 0; t0 < T; t0 += tc) {
            const int n = std::min(tc, T - t0), n0 = p + t0 + 1, nmax = n0 + n - 1;
            if (attn_idx) {
                const int k = idx_top_k, ks = std::min(nmax, k);   // (ks: a token's row of scores)
                float* sc = (float*) p_attn;
                float* isc_b = sc + (size_t) n * n_head * ks;
                int* ix = (int*) (isc_b + (size_t) n * nmax);
                uint8_t* kp = (uint8_t*) (ix + (size_t) n * ks);
                const bool idx = nmax > k;
                if (idx) {
                    const float* xin = xb + (size_t) t0 * E;
                    k_layernorm<<<dim3(1, n), TB, 0, s>>>(xin, l.iq_norm, l.iq_norm_b, bk, E, ln_eps, E, E);
                    mvb(l.iq_b, bk, bv, n, tiles);
                    mvb(l.iproj, xin, bg, n, tiles);
                    CK(cudaMemsetAsync(bb, 0, (size_t) n * idx_heads * 4, s));
                    k_axpy<<<nblk(n * idx_heads), TB, 0, s>>>(bb, bg, isc, n * idx_heads);
                    if (tiles && idx_heads == 4 && idx_dim == 128)
                        nemo::k_idx_scores_4<<<dim3((nmax + 511) / 512, n), 256, 0, s>>>(
                            bv, l.IKc, bb, isc_b, n0, 64, (size_t) l.iq_b.n_out, (size_t) idx_heads, (size_t) nmax);
                    else
                        k_idx_scores<<<dim3(nblk((long) nmax * 32), n), TB, 0, s>>>(
                            bv, l.IKc, bb, isc_b, idx_heads, idx_dim, n0, (size_t) l.iq_b.n_out, (size_t) idx_heads,
                            (size_t) nmax);
                    k_topk_keep<<<n, 1024, 0, s>>>(isc_b, n0, k, kp, (size_t) nmax, (size_t) nmax);
                }
                // (a row's positions: its keep's, or all of them for a token at k or fewer)
                k_keep_idx<<<n, 1024, 0, s>>>(idx ? kp : nullptr, n0, ks, ix, (size_t) nmax, (size_t) ks);
                if (tiles) {
                    nemo::k_attn_scores_16<<<dim3((ks + 511) / 512, n), 256, 0, s>>>(
                        bq + (size_t) t0 * nq, l.Kc, ix, sc, n0, ks, 64, scale, (size_t) nq, (size_t) ks, (size_t) n_head * ks);
                    nemo::k_attn_out_16<<<n, 256, 0, s>>>(sc, l.Vc, ix, bo + (size_t) t0 * nq, n0, ks, (size_t) n_head * ks,
                                                          (size_t) ks, (size_t) nq);
                    continue;
                }
                k_attn_scores_idx<<<dim3(nblk((long) ks * 32), n), TB, 0, s>>>(bq + (size_t) t0 * nq, l.Kc, ix, sc, n_head,
                                                                               head, n0, ks, scale, (size_t) nq,
                                                                               (size_t) ks, (size_t) n_head * ks);
                k_attn_out_idx<<<dim3(n_head, n), TB, 0, s>>>(sc, l.Vc, ix, bo + (size_t) t0 * nq, head, n0, ks,
                                                              (size_t) n_head * ks, (size_t) ks, (size_t) nq);
                continue;
            }
            float* sc = (float*) p_attn;
            float* isc_b = sc + (size_t) n * n_head * nmax;
            uint8_t* kp = (uint8_t*) (isc_b + (size_t) n * nmax);
            const bool idx = nmax > idx_top_k;
            if (idx) {
                const float* xin = xb + (size_t) t0 * E;
                k_layernorm<<<dim3(1, n), TB, 0, s>>>(xin, l.iq_norm, l.iq_norm_b, bk, E, ln_eps, E, E);
                mvb(l.iq_b, bk, bv, n, false);
                mvb(l.iproj, xin, bg, n, false);
                CK(cudaMemsetAsync(bb, 0, (size_t) n * idx_heads * 4, s));
                k_axpy<<<nblk(n * idx_heads), TB, 0, s>>>(bb, bg, isc, n * idx_heads);
                k_idx_scores<<<dim3(nblk((long) nmax * 32), n), TB, 0, s>>>(bv, l.IKc, bb, isc_b, idx_heads, idx_dim, n0,
                                                                            (size_t) l.iq_b.n_out, (size_t) idx_heads,
                                                                            (size_t) nmax);
                k_topk_keep<<<n, 1024, 0, s>>>(isc_b, n0, idx_top_k, kp, (size_t) nmax, (size_t) nmax);
            }
            k_attn_scores<<<dim3(nblk((long) nmax * 32), n), TB, 0, s>>>(bq + (size_t) t0 * nq, l.Kc, idx ? kp : nullptr, sc,
                                                                         n_head, head, n0, scale, (size_t) nq,
                                                                         (size_t) nmax, (size_t) n_head * nmax, idx_top_k);
            k_attn_out<<<dim3(n_head, n), TB, 0, s>>>(sc, l.Vc, bo + (size_t) t0 * nq, head, n0, (size_t) n_head * nmax,
                                                      (size_t) nq);
        }
        mvb(l.o, bo, mixo, T);
    }

    // past top_k positions: the lightning indexer's choice of the positions a query reads (keep, on the GPU)
    const uint8_t* indexer_keep(Layer& l, const float* xin, int n_pos) {
        k_layernorm<<<1, TB, 0, s>>>(xin, l.iq_norm, l.iq_norm_b, t4, E, ln_eps);
        mv(l.iq_b, t4, t2);
        mv(l.iproj, xin, t3);
        const float sc = 1.0f / std::sqrt((float) (idx_dim * idx_heads));
        CK(cudaMemsetAsync(t5, 0, (size_t) idx_heads * 4, s));
        k_axpy<<<nblk(idx_heads), TB, 0, s>>>(t5, t3, sc, idx_heads);
        k_idx_scores<<<nblk((long) n_pos * 32), TB, 0, s>>>(t2, l.IKc, t5, iscores, idx_heads, idx_dim, n_pos);
        if (!host_topk) {
            k_topk_keep<<<1, 1024, 0, s>>>(iscores, n_pos, idx_top_k, keep);
            return keep;
        }
        CK(cudaMemcpyAsync(h_iscores.data(), iscores, (size_t) n_pos * 4, cudaMemcpyDeviceToHost, s));
        CK(cudaStreamSynchronize(s));
        std::vector<int> ord(n_pos);
        for (int i = 0; i < n_pos; ++i) ord[i] = i;
        std::nth_element(ord.begin(), ord.begin() + idx_top_k, ord.end(),
                         [&](int a, int b) { return h_iscores[a] > h_iscores[b] || (h_iscores[a] == h_iscores[b] && a < b); });
        std::fill(h_keep.begin(), h_keep.begin() + n_pos, 0);
        for (int i = 0; i < idx_top_k; ++i) h_keep[ord[i]] = 1;
        CK(cudaMemcpyAsync(keep, h_keep.data(), n_pos, cudaMemcpyHostToDevice, s));
        CK(cudaStreamSynchronize(s));   // (h_keep is the host's, and the next token writes it)
        return keep;
    }


    // ---- a mixture-of-experts layer for T tokens at once (T = 1 when generating): (A) each token's router, latent
    // and shared expert, then one wait for the GPU; (B) the picks, the cached experts on the GPU, each other expert
    // computed once by the CPU lane for all the tokens that picked it (its weights read from RAM or the SSD once,
    // where token at a time read them T times); (C) each token's sum normed and brought back up
    // (A) alone: no wait, so a generated token's (T = 1) goes into a layer's CUDA graph
    void moe_pre(int li, int T) {
        moe_route(li, T);
        moe_shared(li, T);
    }
    // the routers and the latent, sent to the host: they read sc_b alone, which layer_front makes before the mixer
    // (c: the pass's token sc_b's first row is)
    void moe_route(int li, int T, int c = 0) {
        Layer& l = L[li];
        float* lat_c = lat_b + (size_t) c * latent;
        if (prompt_kernels && T > GROUP_FROM && E == 3072)   // (the same bits)
            nemo::k_mv_f32_batch<96><<<dim3((n_expert + 63) / 64, (T + 15) / 16), 256, 0, s>>>(l.router, sc_b, bq, n_expert,
                                                                                               64, T);
        else
            k_mv_f32<<<dim3(nblk((long) n_expert * 32), T), TB, 0, s>>>(l.router, sc_b, bq, E, n_expert);
        // (a generated token: the next layer's router on this layer's input too, its guess at that layer's experts,
        // which the RAM tier starts reading now - see tier_guess)
        const int nx = guess_layer(li, T);
        if (nx >= 0) k_mv_f32<<<dim3(nblk((long) n_expert * 32), 1), TB, 0, s>>>(L[nx].router, sc_b, bq + n_expert, E, n_expert);
        mvb(l.lat_down, sc_b, lat_c, T);
        // (only the experts read the latent: rotated in place, the CPU lane's copy with it)
        if (l.up_signs) k::rotate128(lat_c, l.up_signs, latent, T, s);
        if (mapped && T <= GRAPH_T && c == 0) {
            const int na = (T + (nx >= 0 ? 1 : 0)) * n_expert, nb = lane ? T * latent : 0;
            k_to_host2<<<nblk(na + nb), TB, 0, s>>>(bq, m_router_b, na, lat_b, m_lat_b, nb);
        } else {
            CK(cudaMemcpyAsync(h_router_b + (size_t) c * n_expert, bq, (size_t) T * n_expert * 4, cudaMemcpyDeviceToHost, s));
            if (lane)
                CK(cudaMemcpyAsync(h_lat_b + (size_t) c * latent, lat_c, (size_t) T * latent * 4, cudaMemcpyDeviceToHost, s));
        }
    }
    // the shared expert meanwhile
    void moe_shared(int li, int T) {
        Layer& l = L[li];
        mvb(l.sh_up, y_b, bup, T);
        k_relu2<<<nblk((long) T * l.n_ff_exp), TB, 0, s>>>(bup, T * l.n_ff_exp);
        mvb(l.sh_down, bup, f_b, T);
    }
    // (C) alone: the routed experts' sum normed, brought back up and added to the shared expert's
    void moe_post(int li, int T, int c = 0) {
        Layer& l = L[li];
        float* ac = acc_b + (size_t) c * latent;
        rms(ac, l.routed_norm, ac, latent, T);
        mvb(l.lat_up, ac, bup, T);
        k_add<<<nblk((long) T * E), TB, 0, s>>>(f_b, bup, T * E);
    }
    // T tokens' experts on the GPU, each token's weighted sum into its row of acc: cached_at[t] in the cache's slots, at[t]
    // in the slots at base (a slot and a weight each)
    void gpu_experts(const Layer& l, const std::vector<std::vector<std::pair<int, float>>>& cached_at,
                     const std::vector<std::vector<std::pair<int, float>>>& at, const uint8_t* base, float* acc, int T) {
        for (int t = 0; t < T; ++t) {
            float* lt = lat_b + (size_t) t * latent;
            float* ac = acc + (size_t) t * latent;
            // (each expert's up, then one relu2 and one quantization for all of them, each one's down, one sum: the
            // same operations as one expert after another, in fewer launches)
            const int F = l.n_ff_exp, ng = (int) (cached_at[t].size() + at[t].size());
            const size_t cb3 = k::native_q8_1_bytes(F, 1);
            Wk wk{};
            std::vector<const uint8_t*> dp(ng);
            for (int g = 0; g < ng; ++g) {
                const bool cached = g < (int) cached_at[t].size();
                const auto [sl, w] = cached ? cached_at[t][g] : at[t][g - cached_at[t].size()];
                dp[g] = (cached ? slots : base) + (size_t) sl * slot_bytes;
                wk.w[g] = w;
            }
            if (ng > 0) {
                k::native_quantize_q8_1(lt, q8, latent, 1, s);   // (one quantization of the latent for every expert's up)
                // (each product of all the experts in one launch: the same sums as a launch an expert)
                std::vector<const void*> dd(ng);
                for (int g = 0; g < ng; ++g) dd[g] = dp[g] + l.up_bytes;
                if (!multi_mv || !k::iq_mmvq_experts(l.up_type, (const void* const*) dp.data(), ng, q8, 0, e_t3, latent, F, s))
                    for (int g = 0; g < ng; ++g) k::native_mmvq(l.up_type, dp[g], q8, e_t3 + (size_t) g * F, latent, F, 1, s);
                squash(l, e_t3, ng, s);
                for (int c = 0; c < ng; c += 8)
                    k::native_quantize_q8_1(e_t3 + (size_t) c * F, e_q3 + c * cb3, F, std::min(8, ng - c), s);
                if (!multi_mv || !k::iq_mmvq_experts(l.dn_type, dd.data(), ng, e_q3, (int) (cb3 / 36), e_t4, F, latent, s))
                    for (int g = 0; g < ng; ++g)
                        k::native_mmvq(l.dn_type, dp[g] + l.up_bytes, e_q3 + g * cb3, e_t4 + (size_t) g * latent, F, latent, 1, s);
            }
            k_combine<<<nblk(latent), TB, 0, s>>>(ac, e_t4, wk, ng, latent);
        }
    }
    // pre_done: (A) already queued; post: queue (C) too; routed: ev_route follows the routers and the latent on s, with
    // the mixer and the shared expert behind it, so the wait ends there
    void moe_batch(int li, int T, bool pre_done = false, bool post = true, bool routed = false) {
        Layer& l = L[li];
        if (!pre_done) moe_pre(li, T);
        double tm = prof ? now_s() : 0;
        if (routed) CK(cudaEventSynchronize(ev_route));
        else CK(cudaStreamSynchronize(s));
        if (prof) { t_wait += now_s() - tm; tm = now_s(); }
        if (T > GROUP_FROM && ring) {
            moe_grouped(l, li, T);
            if (post) moe_post(li, T);
            return;
        }
        // the picks: sigmoid probabilities, chosen by logit or probability plus the bias
        std::vector<std::vector<std::pair<int, float>>> gpu(T);
        std::vector<std::pair<int, std::vector<std::pair<int, float>>>> cpu;   // expert -> (token, weight)
        std::unordered_map<int, int> cpu_at;
        std::vector<float> prob(n_expert), sel(n_expert);
        std::vector<int> ord(n_expert);
        for (int t = 0; t < T; ++t) {
            const float* hr = h_router_b + (size_t) t * n_expert;
            for (int e = 0; e < n_expert; ++e) {
                prob[e] = 1.0f / (1.0f + std::exp(-hr[e]));
                sel[e] = (bias_on_logits ? hr[e] : prob[e]) + l.bias[e];
                ord[e] = e;
            }
            std::partial_sort(ord.begin(), ord.begin() + n_used, ord.end(),
                              [&](int a, int b) { return sel[a] > sel[b] || (sel[a] == sel[b] && a < b); });
            float sum = 0.0f;
            for (int i = 0; i < n_used; ++i) sum += prob[ord[i]];
            sum = std::max(sum, 6.103515625e-5f);
            for (int i = 0; i < n_used; ++i) {
                const int e = ord[i];
                const float w = (w_norm ? prob[e] / sum : prob[e]) * w_scale;
                pick_rank[(size_t) t * n_expert + e] = i;
                ++freq[(size_t) li * n_expert + e];
                int sl = l.no_cache ? -1 : find_slot(li, e);
                if (sl >= 0) {
                    ++hits;
                    gpu[t].emplace_back(sl, w);
                    continue;
                }
                auto it = cpu_at.find(e);
                if (lane && it != cpu_at.end()) {
                    cpu[it->second].second.emplace_back(t, w);
                    continue;
                }
                if (!lane) {
                    ++misses;
                    sl = admit_slot(li, e);
                    copy_in(sl, li, e);
                    gpu[t].emplace_back(sl, w);
                    continue;
                }
                cpu_at[e] = (int) cpu.size();
                cpu.push_back({e, {{t, w}}});
            }
        }
        if (prof) t_route += now_s() - tm;
        if (gen_pf && lane && !cpu.empty() && !tier.has(li) && !l.pinned) {
            std::vector<std::pair<const void*, size_t>> r;
            for (const auto& c : cpu) {
                r.emplace_back(l.host_up + (size_t) c.first * l.up_bytes, l.up_bytes);
                r.emplace_back(l.host_dn + (size_t) c.first * l.dn_bytes, l.dn_bytes);
            }
            gen_prefetch(std::move(r));
        }
        if (prof && T == 1 && guess_li == li) {
            guess_asked += (long) guess_e.size();
            for (const auto& c : cpu) guess_used += std::count(guess_e.begin(), guess_e.end(), c.first);
        }
        if (T == 1) tier_guess(li);
        // the experts several tokens picked: staged and run on the GPU (the most picked first)
        std::vector<std::vector<std::pair<int, float>>> gpu_staged(T);
        if (lane && n_stage > 0 && T > 1) {
            std::vector<int> big;
            for (int m = 0; m < (int) cpu.size(); ++m)
                if ((int) cpu[m].second.size() >= stage_min) big.push_back(m);
            std::stable_sort(big.begin(), big.end(), [&](int a, int b) { return cpu[a].second.size() > cpu[b].second.size(); });
            if ((int) big.size() > n_stage) big.resize(n_stage);
            std::vector<char> staged(cpu.size(), 0);
            const double tc = prof ? now_s() : 0;
            for (int k = 0; k < (int) big.size(); ++k) {
                const int m = big[k], e = cpu[m].first;
                uint8_t* d = stage + (size_t) k * slot_bytes;
                h2d_expert(d, l, li, e, s);
                for (const auto& [t, w] : cpu[m].second) gpu_staged[t].emplace_back(k, w);
                staged[m] = 1;
                staged_experts += (long) cpu[m].second.size();
            }
            if (prof) t_copy += now_s() - tc;
            if (!big.empty()) {
                std::vector<std::pair<int, std::vector<std::pair<int, float>>>> rest;
                for (int m = 0; m < (int) cpu.size(); ++m)
                    if (!staged[m]) rest.push_back(std::move(cpu[m]));
                cpu.swap(rest);
            }
        }
        // a pinned layer's share for the GPU (far_pct): copied now, before anything else; the experts most tokens picked
        // first, then the ones picked most lately, which the cache takes from the copy
        std::vector<int> share;
        std::vector<std::vector<std::pair<int, float>>> gpu_far(T);
        if (n_far > 0 && l.pinned && lane && T <= GRAPH_T && cpu.size() >= 2) {
            const int j = std::min(n_far, (int) ((cpu.size() * far_pct + 50) / 100));
            std::stable_sort(cpu.begin(), cpu.end(), [&](const auto& a, const auto& b) {
                if (a.second.size() != b.second.size()) return a.second.size() < b.second.size();
                return freq[(size_t) li * n_expert + a.first] < freq[(size_t) li * n_expert + b.first];
            });
            for (int k = 0; k < j; ++k) {
                const int e = cpu.back().first;
                uint8_t* d = far_d + (size_t) k * slot_bytes;   // (free: s ran all of the layer before)
                CK(cudaMemcpyAsync(d, l.host_up + (size_t) e * l.up_bytes, l.up_bytes, cudaMemcpyHostToDevice, s_in));
                CK(cudaMemcpyAsync(d + l.up_bytes, l.host_dn + (size_t) e * l.dn_bytes, l.dn_bytes, cudaMemcpyHostToDevice, s_in));
                for (const auto& [t, w] : cpu.back().second) gpu_far[t].emplace_back(k, w);
                share.push_back(e);
                cpu.pop_back();
            }
            if (j > 0) {
                CK(cudaEventRecord(ev_far, s_in));
                cudaStreamQuery(s_in);   // (Windows: the copies leave now)
                far_experts += j;
            }
        }
        // the GPU's own: the cached experts (and the staged ones), then the share above.  Queued by this thread while
        // the lane's workers are at theirs already (lane_early), else before them
        const std::function<void()> launch = [&] {
#if defined(NEMO_MMQ)
            if (T == 1 && gen_mmq && gpu_staged[0].empty() && gpu[0].size() >= 2) gen_cached_mmq(l, gpu[0]);
            else
#endif
                gpu_experts(l, gpu, gpu_staged, stage, acc_b, T);
            if (!share.empty()) {
                CK(cudaStreamWaitEvent(s, ev_far, 0));
                gpu_experts(l, std::vector<std::vector<std::pair<int, float>>>(T), gpu_far, far_d, far_acc, T);
                k_add<<<nblk((long) T * latent), TB, 0, s>>>(acc_b, far_acc, T * latent);
            }
        };
        const bool early = lane_early && T <= GRAPH_T && !cpu.empty() && n_split == 0;
        if (!early) launch();
        // a generated token: part of the lane's experts to the GPU, on a thread and a stream of their own
        std::vector<std::pair<int, float>> split;   // (expert, weight)
        std::thread split_th;
        if (T == 1 && n_split > 0 && !cpu.empty() && !l.no_cache) {
            const int j = std::min(n_split, (int) ((cpu.size() * split_pct + 50) / 100));
            for (int k = 0; k < j; ++k) {
                split.emplace_back(cpu.back().first, cpu.back().second[0].second);
                cpu.pop_back();
            }
            if (!split.empty())
                split_th = std::thread([&] {
                    const int F = l.n_ff_exp, ng = (int) split.size();
                    const size_t cb3 = k::native_q8_1_bytes(F, 1);
                    k::native_quantize_q8_1(lat_b, split_q, latent, 1, s2);
                    Wk wk{};
                    for (int g = 0; g < ng; ++g) {
                        const int e = split[g].first;
                        uint8_t* h = split_h + (size_t) g * slot_bytes;
                        uint8_t* d = split_d + (size_t) g * slot_bytes;
                        std::memcpy(h, l.host_up + (size_t) e * l.up_bytes, l.up_bytes);
                        std::memcpy(h + l.up_bytes, l.host_dn + (size_t) e * l.dn_bytes, l.dn_bytes);
                        CK(cudaMemcpyAsync(d, h, l.up_bytes + l.dn_bytes, cudaMemcpyHostToDevice, s2));
                        k::native_mmvq(l.up_type, d, split_q, split_t3 + (size_t) g * F, latent, F, 1, s2);
                        squash(l, split_t3 + (size_t) g * F, 1, s2);
                        k::native_quantize_q8_1(split_t3 + (size_t) g * F, split_q3 + g * cb3, F, 1, s2);
                        k::native_mmvq(l.dn_type, d + l.up_bytes, split_q3 + g * cb3, split_t4 + (size_t) g * latent, F,
                                       latent, 1, s2);
                        wk.w[g] = split[g].second;
                    }
                    k_combine<<<nblk(latent), TB, 0, s2>>>(split_acc, split_t4, wk, ng, latent);
                    CK(cudaEventRecord(ev_split, s2));
                });
        }
        if (!split.empty() && cpu.empty()) {
            const double tj = prof ? now_s() : 0;
            split_th.join();
            if (prof) t_split_join += now_s() - tj;
        }
        if (!cpu.empty()) {
            // (the GPU runs the cached ones meanwhile: everything above is queued)
            const double tl = prof ? now_s() : 0;
            lane_experts(l, cpu, T, early ? &launch : nullptr);
            for (const auto& c : cpu) cpu_experts += (long) c.second.size();
            if (prof) t_lane += now_s() - tl;
            if (mapped && T <= GRAPH_T) {
                k_add<<<nblk((long) T * latent), TB, 0, s>>>(acc_b, m_acc_b, T * latent);
            } else {
                CK(cudaMemcpyAsync(dcpu_b, h_acc_b, (size_t) T * latent * 4, cudaMemcpyHostToDevice, s));
                k_add<<<nblk((long) T * latent), TB, 0, s>>>(acc_b, dcpu_b, T * latent);
            }
            if (split_th.joinable()) {
                const double tj = prof ? now_s() : 0;
                split_th.join();
                if (prof) t_split_join += now_s() - tj;
            }
            // some of them into the cache, for the tokens after
            for (const auto& c : cpu) {
                if (l.no_cache) break;
                const int sl = admit_slot(li, c.first);
                if (sl < 0) continue;
                ++misses;
                copy_in_host(sl, li, c.first);
            }
        }
        for (int k = 0; k < (int) share.size(); ++k) {   // (into the cache from the GPU's copy)
            const int sl = admit_slot(li, share[k]);
            if (sl < 0) continue;
            ++misses;
            copy_in(sl, li, share[k], far_d + (size_t) k * slot_bytes);
        }
        if (!split.empty()) {
            CK(cudaStreamWaitEvent(s, ev_split, 0));
            k_add<<<nblk(latent), TB, 0, s>>>(acc_b, split_acc, latent);
            split_experts += (long) split.size();
            for (int g = 0; g < (int) split.size(); ++g) {   // (into the cache from the GPU's copy)
                const int sl = admit_slot(li, split[g].first);
                if (sl < 0) continue;
                ++misses;
                copy_in(sl, li, split[g].first, split_d + (size_t) g * slot_bytes);
            }
        }
        if (post) moe_post(li, T);
    }

#if defined(NEMO_MMQ)
    // a generated token's cached experts on MMQ: the rows in slot order (an expert a row), the latent quantized once a
    // row, the up product over all the slots in one launch (the slots no row names have none), relu2, the down product
    // the same way, the rows summed with their weights in slot order
    void gen_cached_mmq(const Layer& l, std::vector<std::pair<int, float>> g) {
        namespace mq = strata::prefill::mmq;
        std::sort(g.begin(), g.end());
        const int R = (int) g.size(), F = l.n_ff_exp;
        int r = 0;
        for (int sl = 0, k = 0; sl <= n_slots; ++sl) {
            h1_bnd[sl] = r;
            if (k < R && g[k].first == sl) { ++r; ++k; }
        }
        CK(cudaMemcpyAsync(g1_bnd, h1_bnd, (size_t) (n_slots + 1) * 4, cudaMemcpyHostToDevice, s));
        Wk wk{};
        for (int k = 0; k < R; ++k) wk.w[k] = g[k].second;
        mq::quantize(lat_b, g1_zero, mq_x, l.up_type, latent, latent, R, s);
        mq::Product pr;
        pr.n = n_slots; pr.bounds = g1_bnd; pr.ids = mq_ids; pr.total_rows = R; pr.max_rows = 1;
        pr.w = slots; pr.type = l.up_type; pr.w_rows = F; pr.w_cols = latent; pr.expert_bytes = slot_bytes;
        pr.xq = mq_x; pr.dst = e_t3; pr.ld_dst = F;
        mmq_ctx->run(pr, s);
        squash(l, e_t3, R, s);
        mq::quantize(e_t3, nullptr, mq_h, l.dn_type, F, F, R, s);
        pr.w = slots + l.up_bytes; pr.type = l.dn_type; pr.w_rows = latent; pr.w_cols = F;
        pr.xq = mq_h; pr.dst = e_t4; pr.ld_dst = latent;
        mmq_ctx->run(pr, s);
        k_combine<<<nblk(latent), TB, 0, s>>>(acc_b, e_t4, wk, R, latent);
        ++gen_mmq_layers;
    }
#endif

    // whether a prompt runs layer l's experts group_n a launch
    bool can_group(const Layer& l) const {
#if defined(NEMO_MMQ)
        return group_n > 1 && mmq_ctx && mmq_min > 0 && l.grp_bytes > 0 && strata::prefill::mmq::supported(l.up_type) &&
               strata::prefill::mmq::supported(l.dn_type);
#else
        (void) l;
        return false;
#endif
    }
    // (B) for a long batch: the picks grouped by expert; each expert the GPU runs (cached, or copied into a ring
    // slot) takes all its tokens in one pass over its weights, 8 columns at a time; the experts picked by fewer than
    // ring_min tokens and not cached go to the CPU lane, at the same time.  The sums' order is the experts', so the
    // logits differ from token at a time by roundings
    void moe_grouped(Layer& l, int li, int T) {
        const double tm = prof ? now_s() : 0;
        if (prof) {
            if (!pe0) { CK(cudaEventCreate(&pe0)); CK(cudaEventCreate(&pe1)); }
            CK(cudaEventRecord(pe0, s));
        }
        std::vector<std::vector<std::pair<int, float>>> by(n_expert);
        // (each token's picks on the lane's threads, idle until its experts are known: on one thread the GPU waited 6 ms
        // for them in every layer of a batch of 2,048.  The picks then join their experts token after token)
        std::vector<std::pair<int, float>> picks((size_t) T * n_used);
        auto pick = [&](int t0, int t1) {
            std::vector<float> prob(n_expert), sel(n_expert);
            std::vector<int> ord(n_expert);
            for (int t = t0; t < t1; ++t) {
                const float* hr = h_router_b + (size_t) t * n_expert;
                for (int e = 0; e < n_expert; ++e) {
                    prob[e] = 1.0f / (1.0f + std::exp(-hr[e]));
                    sel[e] = (bias_on_logits ? hr[e] : prob[e]) + l.bias[e];
                    ord[e] = e;
                }
                std::partial_sort(ord.begin(), ord.begin() + n_used, ord.end(),
                                  [&](int a, int b) { return sel[a] > sel[b] || (sel[a] == sel[b] && a < b); });
                float sum = 0.0f;
                for (int i = 0; i < n_used; ++i) sum += prob[ord[i]];
                sum = std::max(sum, 6.103515625e-5f);
                for (int i = 0; i < n_used; ++i) {
                    const int e = ord[i];
                    pick_rank[(size_t) t * n_expert + e] = i;
                    picks[(size_t) t * n_used + i] = {e, (w_norm ? prob[e] / sum : prob[e]) * w_scale};
                }
            }
        };
        constexpr int kPickChunk = 32;
        if (lane && pool && T >= 2 * kPickChunk)
            pool->run((T + kPickChunk - 1) / kPickChunk,
                      [&](int c) { pick(c * kPickChunk, std::min(T, (c + 1) * kPickChunk)); });
        else
            pick(0, T);
        for (int t = 0; t < T; ++t)
            for (int i = 0; i < n_used; ++i) {
                const auto& [e, w] = picks[(size_t) t * n_used + i];
                ++freq[(size_t) li * n_expert + e];
                by[e].emplace_back(t, w);
            }
        std::vector<std::pair<int, int>> cached, copied;   // (expert, slot)
        std::vector<std::pair<int, std::vector<std::pair<int, float>>>> cpu;
        for (int e = 0; e < n_expert; ++e) {
            if (by[e].empty()) continue;
            const int sl = l.no_cache ? -1 : find_slot(li, e);
            if (sl >= 0) { cached.emplace_back(e, sl); hits += (long) by[e].size(); }
            else if (!l.no_cache && (!lane || (int) by[e].size() >= ring_min)) copied.emplace_back(e, -1);
            else cpu.push_back({e, by[e]});
        }
        // the file's reads: the next layers whole, or this layer's picks alone (read_ahead.hpp)
        {
            std::vector<char> want(n_expert, 0);
            int picked = 0;
            for (int e = 0; e < n_expert; ++e) picked += !by[e].empty();
            for (const auto& c : copied) want[c.first] = 1;
            for (const auto& c : cpu) want[c.first] = 1;
            if (!tier.has(li)) prefetch_picks(l, li, want);
            prefetch_ahead(li, picked);
        }
        // (experts with alike numbers of tokens next to each other, for the launches they share)
        if (tile_plan && can_group(l)) {
            const auto more = [&](const std::pair<int, int>& a, const std::pair<int, int>& b) {
                return by[a.first].size() > by[b.first].size();
            };
            std::stable_sort(cached.begin(), cached.end(), more);
            if (tile_sort) std::stable_sort(copied.begin(), copied.end(), more);
        }
        // the GPU's pairs, expert after expert: tokens and weights in one copy
        std::vector<int> at(n_expert, 0);
        int np = 0;
        for (const auto* v : {&cached, &copied})
            for (const auto& [e, sl] : *v) {
                at[e] = np;
                for (const auto& [t, w] : by[e]) { h_gtok[np] = t; h_gw[np] = w; ++np; }
            }
        // the groups: consecutive experts of cached, then copied, in consecutive places of the ring, at most RMAX rows (what
        // the products' buffers hold), or one expert with more
        // (alike in rows: tile_groups.hpp; NEMO_TILE_PLAN=0: group_n neighbours, the tiles for the busiest)
        struct Group { int i0, n, at0, rows, most, r0, bnd, tok, n_tok, tile; };
        std::vector<Group> groups;
        const bool grouped = can_group(l);
        const int n_items = (int) (cached.size() + copied.size());
        const auto item = [&](int i) -> const std::pair<int, int>& {
            return i < (int) cached.size() ? cached[i] : copied[i - cached.size()];
        };
        if (grouped) {
            int r = 0;
            for (int part = 0; part < 2 && tile_plan; ++part) {
                const int i0 = part ? (int) cached.size() : 0, i1 = part ? n_items : (int) cached.size();
                std::vector<int> rows;
                for (int i = i0; i < i1; ++i) rows.push_back((int) by[item(i).first].size());
                for (const auto& q : strata::prefill::tiles::plan(rows, std::min(group_n, n_ring), RMAX)) {
                    if (r + q.n > n_ring) r = 0;
                    Group g{i0 + q.first, q.n, at[item(i0 + q.first).first], 0, 0, r, 0, 0, 0, q.j};
                    for (int i = q.first; i < q.first + q.n; ++i) {
                        g.rows += rows[(size_t) i];
                        g.most = std::max(g.most, rows[(size_t) i]);
                    }
                    r += q.n;
                    groups.push_back(g);
                }
            }
            for (int i = 0; i < n_items && !tile_plan; ++i) {
                const int n = (int) by[item(i).first].size();
                if (groups.empty() || groups.back().n >= group_n || groups.back().rows + n > RMAX || r >= n_ring) {
                    if (r >= n_ring) r = 0;
                    groups.push_back({i, 0, at[item(i).first], 0, 0, r, 0, 0, 0, 0});
                }
                Group& g = groups.back();
                ++g.n;
                g.rows += n;
                g.most = std::max(g.most, n);
                ++r;
            }
            // each group's rows by token: h_gw reordered with them, and the ints: bounds, tokens, first rows, then rows
            int* ints = h_grp + np;   // (h_grp's first np: the rows)
            int ni = 0;
            std::vector<int> cnt(T, 0), seen;
            std::vector<float> wt(h_gw, h_gw + np);
            for (Group& g : groups) {
                if (g.n == 1) continue;   // (run's: its rows are its tokens)
                g.bnd = np + ni;
                int b = 0;
                for (int i = g.i0; i < g.i0 + g.n; ++i) { ints[ni++] = b; b += (int) by[item(i).first].size(); }
                ints[ni++] = b;
                seen.clear();
                for (int q = 0; q < g.rows; ++q)
                    if (cnt[h_gtok[g.at0 + q]]++ == 0) seen.push_back(h_gtok[g.at0 + q]);
                g.n_tok = (int) seen.size();
                g.tok = np + ni;
                for (int t : seen) ints[ni++] = t;
                int f = 0;
                for (int t : seen) { ints[ni++] = f; const int c = cnt[t]; cnt[t] = f; f += c; }   // (cnt: the next place)
                ints[ni++] = f;
                for (int q = 0; q < g.rows; ++q) {
                    const int o = cnt[h_gtok[g.at0 + q]]++;
                    h_grp[g.at0 + o] = q;
                    h_gw[g.at0 + o] = wt[g.at0 + q];
                }
                for (int t : seen) cnt[t] = 0;
            }
            CK(cudaMemcpyAsync(g_grp, h_grp, (size_t) (np + ni) * 4, cudaMemcpyHostToDevice, s));
        }
        CK(cudaMemcpyAsync(g_tok, h_gtok, (size_t) np * 4, cudaMemcpyHostToDevice, s));
        CK(cudaMemcpyAsync(g_w, h_gw, (size_t) np * 4, cudaMemcpyHostToDevice, s));
        if (prof) t_route += now_s() - tm;
        // the copied experts the RAM tier holds: copied from there (pinned until then; taken before the lane's thread
        // can give their slots away)
        std::vector<int> fts(copied.size(), -1);
        if (tier.has(li))
            for (size_t i = 0; i < copied.size(); ++i) fts[i] = tier.ready_slot(li, copied[i].first);
        // the CPU lane's experts on their own thread meanwhile
        std::thread side;
        if (!cpu.empty()) side = std::thread([&] { lane_experts(l, cpu, T); });
        CK(cudaMemsetAsync(acc_b, 0, (size_t) T * latent * 4, s));
        const size_t cb = k::native_q8_1_bytes(latent, 1), cb3 = k::native_q8_1_bytes(l.n_ff_exp, 1);
        for (int c = 0; c < T && !grouped; c += 8)
            k::native_quantize_q8_1(lat_b + (size_t) c * latent, g_qall + c * cb, latent, std::min(8, T - c), s);
        auto run = [&](int e, const uint8_t* d) {
          for (int q0 = 0; q0 < (int) by[e].size(); q0 += RMAX) {
            const int n = std::min(RMAX, (int) by[e].size() - q0), F = l.n_ff_exp;
            const int* tk = g_tok + at[e] + q0;
            const float* wt = g_w + at[e] + q0;
#if defined(NEMO_MMQ)
            namespace mq = strata::prefill::mmq;
            // (Gyro's types have no MMQ kernels: each matrix written out as Q8_0, the same int8 weights, and multiplied)
            auto mq_type = [&](int t) { return k::tq_supported(t) && tq_q8 ? 8 : t; };
            auto mq_weights = [&](int t, const uint8_t* w) {
                if (mq_type(t) == t) return w;
                k::tq_to_q8_0(t, w, tq_q8, (int64_t) F * latent, s);
                return (const uint8_t*) tq_q8;
            };
            const int ut = mq_type(l.up_type), dt = mq_type(l.dn_type);
            if (mmq_ctx && mmq_min > 0 && (grouped || n >= mmq_min) && mq::supported(ut) && mq::supported(dt)) {
                mq::Product pr;
                pr.n = 1; pr.bounds = mq_bnd + 2 * n; pr.ids = mq_ids; pr.total_rows = n; pr.max_rows = n;
                mq::quantize(lat_b, tk, mq_x, ut, latent, latent, n, s);
                pr.w = mq_weights(l.up_type, d); pr.type = ut; pr.w_rows = F; pr.w_cols = latent;
                pr.expert_bytes = mq::matrix_bytes(ut, F, latent);
                pr.xq = mq_x; pr.dst = g_t3; pr.ld_dst = F;
                mmq_ctx->run(pr, s);
                squash(l, g_t3, n, s);
                mq::quantize(g_t3, nullptr, mq_h, dt, F, F, n, s);
                pr.w = mq_weights(l.dn_type, d + l.up_bytes); pr.type = dt; pr.w_rows = latent; pr.w_cols = F;
                pr.expert_bytes = mq::matrix_bytes(dt, latent, F);
                pr.xq = mq_h; pr.dst = g_t4; pr.ld_dst = latent;
                mmq_ctx->run(pr, s);
                k_scatter_axpy<<<nblk((long) n * latent), TB, 0, s>>>(acc_b, g_t4, tk, wt, n, latent);
                mmq_experts += q0 == 0;
                continue;
            }
#endif
            k_gather_cols<<<nblk((long) n * (cb / 4)), TB, 0, s>>>((const uint32_t*) g_qall, (uint32_t*) g_qg, tk, n, (int) (cb / 4));
            for (int c = 0; c < n; c += 8)
                k::native_mmvq(l.up_type, d, g_qg + c * cb, g_t3 + (size_t) c * F, latent, F, std::min(8, n - c), s);
            squash(l, g_t3, n, s);
            for (int c = 0; c < n; c += 8)
                k::native_quantize_q8_1(g_t3 + (size_t) c * F, g_q3 + c * cb3, F, std::min(8, n - c), s);
            for (int c = 0; c < n; c += 8)
                k::native_mmvq(l.dn_type, d + l.up_bytes, g_q3 + c * cb3, g_t4 + (size_t) c * latent, F, latent,
                               std::min(8, n - c), s);
            k_scatter_axpy<<<nblk((long) n * latent), TB, 0, s>>>(acc_b, g_t4, tk, wt, n, latent);
          }
        };
        // a group, its experts in the ring from place g.r0 on, grp_bytes apart
        const auto in_ring = [&](const Group& g, int k) { return ring + (size_t) g.r0 * ring_slot + (size_t) k * l.grp_bytes; };
        const auto run_group = [&](const Group& g) {
            if (g.n == 1) return run(item(g.i0).first, in_ring(g, 0));
#if defined(NEMO_MMQ)
            namespace mq = strata::prefill::mmq;
            const int F = l.n_ff_exp;
            const uint8_t* d = in_ring(g, 0);
            mq::Product pr;
            pr.n = g.n; pr.bounds = g_grp + g.bnd; pr.ids = mq_ids; pr.total_rows = g.rows; pr.max_rows = g.most;
            pr.expert_bytes = l.grp_bytes; pr.tile_rows = g.tile;
            mq::quantize(lat_b, g_tok + g.at0, mq_x, l.up_type, latent, latent, g.rows, s);
            pr.w = d; pr.type = l.up_type; pr.w_rows = F; pr.w_cols = latent;
            pr.xq = mq_x; pr.dst = g_t3; pr.ld_dst = F;
            mmq_ctx->run(pr, s);
            squash(l, g_t3, g.rows, s);
            mq::quantize(g_t3, nullptr, mq_h, l.dn_type, F, F, g.rows, s);
            pr.w = d + l.up_bytes; pr.type = l.dn_type; pr.w_rows = latent; pr.w_cols = F;
            pr.xq = mq_h; pr.dst = g_t4; pr.ld_dst = latent;
            mmq_ctx->run(pr, s);
            k_group_axpy<<<g.n_tok, TB, 0, s>>>(acc_b, g_t4, g_grp + g.tok, g_grp + g.tok + g.n_tok, g_grp + g.at0,
                                                g_w + g.at0, latent);
            mmq_experts += g.n;
#endif
        };
        if (!grouped)
            for (const auto& [e, sl] : cached) run(e, slots + (size_t) sl * slot_bytes);
        // (the cached ones are queued first: a copy into the cache below can only replace one already run)
        const double tc = prof ? now_s() : 0;
        const int nc = (int) copied.size();
        // the fill threads: copy i into bounce buffer i % n_bounce once the GPU has read copy i - n_bounce out of it
        std::atomic<int> issued{0};
        std::unique_ptr<std::atomic<char>[]> ready(new std::atomic<char>[std::max(nc, 1)]);
        for (int i = 0; i < nc; ++i) ready[i].store(0);
        std::vector<std::thread> fillers;
        if (bounce && !l.pinned)
            for (int f = 0; f < n_fill; ++f)
                fillers.emplace_back([&, f] {
                    for (int i = f; i < nc; i += n_fill) {
                        const int b = i % n_bounce, e = copied[i].first;
                        const auto f0 = std::chrono::steady_clock::now();
                        if (i >= n_bounce) {
                            while (issued.load(std::memory_order_acquire) <= i - n_bounce) std::this_thread::yield();
                            CK(cudaEventSynchronize(bounce_ev[b]));
                        }
                        const auto f1 = std::chrono::steady_clock::now();
                        uint8_t* h = bounce + (size_t) b * slot_bytes;
                        if (fts[i] >= 0) {
                            std::memcpy(h, tier.up(fts[i]), l.up_bytes);
                            std::memcpy(h + l.up_bytes, tier.dn(fts[i]), l.dn_bytes);
                        } else {
                            fill_expert(f, l, e, h);
                        }
                        ready[i].store(1, std::memory_order_release);
                        if (prof) {
                            const auto f2 = std::chrono::steady_clock::now();
                            fillwait_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(f1 - f0).count();
                            fill_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(f2 - f1).count();
                        }
                    }
                });
        // copied expert i to d, in the ring; the caller has the place's last products done (ring_ev), and waits for the
        // copy on s
        const auto copy_expert = [&](int i, uint8_t* d, cudaStream_t sc) {
            const int e = copied[i].first;
            if (bounce && !l.pinned) {
                const double tr = prof ? now_s() : 0;
                while (!ready[i].load(std::memory_order_acquire)) std::this_thread::yield();
                if (prof) { t_ready += now_s() - tr; g_bytes += (long long) (l.up_bytes + l.dn_bytes); }
                const int b = i % n_bounce;
                CK(cudaMemcpyAsync(d, bounce + (size_t) b * slot_bytes, l.up_bytes + l.dn_bytes, cudaMemcpyHostToDevice, sc));
                CK(cudaEventRecord(bounce_ev[b], sc));
                issued.store(i + 1, std::memory_order_release);
            } else {   // (a pinned layer's from where the file maps it - s_in is there: NEMO_PIN_GB asks for it)
                CK(cudaMemcpyAsync(d, l.host_up + (size_t) e * l.up_bytes, l.up_bytes, cudaMemcpyHostToDevice, sc));
                CK(cudaMemcpyAsync(d + l.up_bytes, l.host_dn + (size_t) e * l.dn_bytes, l.dn_bytes, cudaMemcpyHostToDevice, sc));
            }
        };
        const cudaStream_t sc = s_in ? s_in : s;
        const auto admit_from = [&](int e, const uint8_t* d) {   // (into the cache from the ring: no second read of the file)
            staged_experts += (long) by[e].size();
            const int sl = admit_slot(li, e);
            if (sl >= 0) { ++misses; copy_in(sl, li, e, d); }
        };
        for (const Group& g : groups) {
            const int c0 = std::max(0, (int) cached.size() - g.i0);   // (its first copied expert)
            if (c0 > 0) {
                Sl from;
                for (int k = 0; k < 32; ++k) from.sl[k] = k < std::min(c0, g.n) ? cached[g.i0 + k].second : -1;
                const size_t used16 = (l.up_bytes + l.dn_bytes + 15) / 16;
                k_gather_slots<<<dim3(nblk((long) used16) / 4 + 1, std::min(c0, g.n)), TB, 0, s>>>(
                    (const uint4*) slots, (uint4*) in_ring(g, 0), from, slot_bytes / 16, l.grp_bytes / 16, used16);
            }
            if (c0 < g.n) {
                if (s_in)
                    for (int k = c0; k < g.n; ++k) CK(cudaStreamWaitEvent(s_in, ring_ev[g.r0 + k], 0));
                for (int k = c0; k < g.n; ++k) copy_expert(g.i0 + k - (int) cached.size(), in_ring(g, k), sc);
                if (s_in) {
                    CK(cudaEventRecord(in_ev[g.r0], s_in));
                    CK(cudaStreamWaitEvent(s, in_ev[g.r0], 0));
                    send(s_in);
                }
            }
            run_group(g);
            for (int k = c0; k < g.n; ++k)
                admit_from(copied[g.i0 + k - (int) cached.size()].first, in_ring(g, k));
            if (s_in)
                for (int k = 0; k < g.n; ++k) CK(cudaEventRecord(ring_ev[g.r0 + k], s));
            send(s);
        }
        for (int i = 0; i < nc && !grouped; ++i) {
            const int e = copied[i].first, r = i % n_ring;
            uint8_t* d = ring + (size_t) r * ring_slot;
            if (s_in) CK(cudaStreamWaitEvent(s_in, ring_ev[r], 0));   // (the slot's last expert, of any layer)
            copy_expert(i, d, sc);
            if (s_in) {
                CK(cudaEventRecord(in_ev[r], s_in));
                CK(cudaStreamWaitEvent(s, in_ev[r], 0));
            }
            run(e, d);
            admit_from(e, d);
            if (s_in) CK(cudaEventRecord(ring_ev[r], s));
        }
        for (auto& th : fillers) th.join();
        for (int t : fts)
            if (t >= 0) tier.unpin(t);
        if (prof) t_copy += now_s() - tc;
        if (side.joinable()) {
            const double tl = prof ? now_s() : 0;
            side.join();
            if (prof) t_lane += now_s() - tl;
            for (const auto& c : cpu) cpu_experts += (long) c.second.size();
            for (int t = 0; t < T; t += TMAX) {
                const int n = std::min(TMAX, T - t) * latent;
                CK(cudaMemcpyAsync(dcpu_b, h_acc_b + (size_t) t * latent, (size_t) n * 4, cudaMemcpyHostToDevice, s));
                k_add<<<nblk((long) n), TB, 0, s>>>(acc_b + (size_t) t * latent, dcpu_b, n);
            }
            for (const auto& c : cpu) {
                if (l.no_cache) break;
                const int sl = admit_slot(li, c.first);
                if (sl < 0) continue;
                ++misses;
                copy_in_host(sl, li, c.first);
            }
        }
        prefetch_passed(li);
        if (prof) {
            CK(cudaEventRecord(pe1, s));
            CK(cudaEventSynchronize(pe1));
            float ms = 0;
            CK(cudaEventElapsedTime(&ms, pe0, pe1));
            t_gpu_moe += ms * 1e-3;
            t_moe_wall += now_s() - tm;
        }
    }

    // the token's embedding row, as floats
    void embed_row(int tok, float* row) const {
        const size_t rb = strata::ggml_row_bytes(embd->type, embd->shape[0]);
        const uint8_t* src = g->tensor_data(*embd) + (size_t) tok * rb;
        if (embd->type == 8) {
            for (int b = 0; b < E / 32; ++b) strata::dequantize_q8_0(src + (size_t) b * 34, row + b * 32);
        } else if (embd->type == 0) {
            std::memcpy(row, src, (size_t) E * 4);
        } else if (embd->type == 1) {
            strata::dequantize_f16(src, row, E);
        } else if (k::embed_supported(embd->type)) {
            // (an i-quant or K-quant table, as the IQ2 files store it: the GPU's dequantizer, one row)
            if (!emb_raw) {
                CK(cudaMalloc(&emb_raw, rb));
                CK(cudaMalloc(&emb_f, (size_t) E * 4));
            }
            CK(cudaMemcpyAsync(emb_raw, src, rb, cudaMemcpyHostToDevice, s));
            k::iq_dequant_f32(embd->type, emb_raw, E, emb_f, s);
            CK(cudaMemcpyAsync(row, emb_f, (size_t) E * 4, cudaMemcpyDeviceToHost, s));
            CK(cudaStreamSynchronize(s));
        } else {
            die(std::string("token_embd in ") + embd->type_name() + ": no dequantizer here");
        }
    }
    mutable void* emb_raw = nullptr;
    mutable float* emb_f = nullptr;
    // T tokens' rows, row t at rows + t * stride: a table the GPU dequantizes in one copy and one launch for all of
    // them (a row at a time, a 4K prompt's 4096 copies and waits took 0.16 s of its reading, and as much again in the
    // MTP head following it)
    mutable void* embs_raw = nullptr;
    mutable float* embs_f = nullptr;
    mutable int embs_cap = 0;
    void embed_rows(const int* toks, int T, float* rows, size_t stride) const {
        if (T <= 0) return;
        const int ty = embd->type;
        if (T == 1 || ty == 8 || ty == 0 || ty == 1 || !k::embed_supported(ty)) {
            for (int t = 0; t < T; ++t) embed_row(toks[t], rows + (size_t) t * stride);
            return;
        }
        const size_t rb = strata::ggml_row_bytes(ty, embd->shape[0]);
        const uint8_t* base = g->tensor_data(*embd);
        if (T > embs_cap) {
            if (embs_raw) CK(cudaFree(embs_raw));
            if (embs_f) CK(cudaFree(embs_f));
            embs_cap = std::max(T, 64);
            CK(cudaMalloc(&embs_raw, (size_t) embs_cap * rb));
            CK(cudaMalloc(&embs_f, (size_t) embs_cap * E * 4));
        }
        std::vector<uint8_t> raw((size_t) T * rb);
        for (int t = 0; t < T; ++t) std::memcpy(raw.data() + (size_t) t * rb, base + (size_t) toks[t] * rb, rb);
        std::vector<float> f((size_t) T * E);
        CK(cudaMemcpyAsync(embs_raw, raw.data(), raw.size(), cudaMemcpyHostToDevice, s));
        k::iq_dequant_f32(ty, embs_raw, (int64_t) T * E, embs_f, s);   // (rows of whole blocks, one after another)
        CK(cudaMemcpyAsync(f.data(), embs_f, f.size() * 4, cudaMemcpyDeviceToHost, s));
        CK(cudaStreamSynchronize(s));
        for (int t = 0; t < T; ++t) std::memcpy(rows + (size_t) t * stride, f.data() + (size_t) t * E, (size_t) E * 4);
    }
    // rows for positions p .. p + T - 1 (toks[t] at p + t): a row --embed-rows gave, else the token's
    void input_rows(const int* toks, int T, int p, float* rows, size_t stride) const {
        std::vector<int> miss_tok, miss_t;
        for (int t = 0; t < T; ++t) {
            if (const float* pr = row_at(p + t)) std::memcpy(rows + (size_t) t * stride, pr, (size_t) E * 4);
            else miss_tok.push_back(toks[t]), miss_t.push_back(t);
        }
        if (miss_tok.empty()) return;
        if ((int) miss_tok.size() == T) return embed_rows(toks, T, rows, stride);
        std::vector<float> f(miss_tok.size() * (size_t) E);
        embed_rows(miss_tok.data(), (int) miss_tok.size(), f.data(), E);
        for (size_t i = 0; i < miss_t.size(); ++i)
            std::memcpy(rows + (size_t) miss_t[i] * stride, f.data() + i * E, (size_t) E * 4);
    }

    // what the routers and the latent read (sc_b): the streams as the mixer finds them
    // (T tokens from the pass's token c on, as in the functions below; the rows they write are c's onwards only where a
    // pass keeps them for all its tokens: the streams, the latent, the experts' sums, the host's)
    float* streams_at(int c) const { return streams_b + (size_t) c * n_stream * E; }
    void moe_read(int li, int T, int c = 0) {
        Layer& l = L[li];
        k_hc_read<<<dim3(1, T), TB, 0, s>>>(streams_at(c), n_stream, E, l.hc_moe_read, l.pre_exp_norm, sc_b, eps,
                                            (size_t) n_stream * E, E);
    }
    // a layer's mixer: its read, the mixer at positions p .., its write
    void layer_mix(int li, int T, int p, int c = 0) {
        Layer& l = L[li];
        // (each token a block row: the same operations as a launch a token)
        const size_t sst = (size_t) n_stream * E;
        k_hc_read<<<dim3(1, T), TB, 0, s>>>(streams_at(c), n_stream, E, l.hc_attn_read, l.attn_norm, x_b, eps, sst, E);
        if (l.mixer == Mixer::Gdp) gdp_batch(l, T);
        else mqa_batch(l, T, p);
        k_hc_write<<<dim3(nblk(E), T), TB, 0, s>>>(streams_at(c), n_stream, E, l.hc_attn_mix, l.hc_attn_write, mix_b, sst, E);
    }
    // the ffn's read (and a dense ffn)
    void layer_ffn(int li, int T, int c = 0) {
        Layer& l = L[li];
        if (l.ffn != Ffn::None)
            k_hc_read<<<dim3(1, T), TB, 0, s>>>(streams_at(c), n_stream, E, l.hc_ffn_read, l.ffn_norm, y_b, eps,
                                                (size_t) n_stream * E, E);
        if (l.ffn == Ffn::Dense) {
            mvb(l.up, y_b, bup, T);
            k_relu2<<<nblk((long) T * l.up.n_out), TB, 0, s>>>(bup, T * l.up.n_out);
            mvb(l.down, bup, f_b, T);
        }
    }
    // a layer's work up to its experts (routed: moe_read is already queued, with moe_route after it)
    void layer_front(int li, int T, int p, bool routed = false) {
        if (L[li].ffn == Ffn::Moe && !routed) moe_read(li, T);
        layer_mix(li, T, p);
        layer_ffn(li, T);
    }
    // after the ffn: its write into the streams
    void layer_back(int li, int T, int c = 0) {
        Layer& l = L[li];
        if (l.ffn == Ffn::None) return;
        k_hc_write<<<dim3(nblk(E), T), TB, 0, s>>>(streams_at(c), n_stream, E, l.hc_ffn_mix, l.hc_ffn_write, f_b,
                                                   (size_t) n_stream * E, E);
    }
    // the work fn queues, captured into a CUDA graph the first time and replayed after (one launch for all of it)
    bool use_graphs = true;
    std::vector<cudaGraphExec_t> g_pre, g_post;   // [T][layer], T up to GRAPH_T
    // A generated token's layer with experts, the picks first: the routers read what the mixer reads, not what it
    // makes, so they run before it.  The host waits for them alone (ev_route) and the lane starts on its experts while
    // the GPU goes on with the mixer, the shared expert and the cached ones: the lane started after all of that, and the
    // GPU then waited 14 ms of a token's 41 for it (Nsight, the laptop, 23 December).  The same operations on the same
    // values.  NEMO_ROUTE_FIRST=0: the mixer first
    bool route_first = false;
    cudaEvent_t ev_route = nullptr;
    std::vector<cudaGraphExec_t> g_route;   // (as g_pre)
    static constexpr int GRAPH_T = 4;
    template <class F> void replay(cudaGraphExec_t& ge, F&& fn) {
        if (!ge) {
            cudaGraph_t gr = nullptr;
            CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
            fn();
            CK(cudaStreamEndCapture(s, &gr));
            CK(cudaGraphInstantiate(&ge, gr, 0));
            CK(cudaGraphDestroy(gr));
        }
        CK(cudaGraphLaunch(ge, s));
    }

    // T tokens (at most TMAX) at positions p .. p + T - 1, layer by layer: each layer runs its tokens one after
    // another (the recurrent state and the caches in order), the experts shared among them (moe_batch).  The logits of
    // the last token in h_logits when want_logits.  Token at a time and in batches give the same answer: every token's
    // operations are the same, in the same order
    // The cache's pick counts (freq), which decide which expert takes a slot, fade: shifted right by freq_shift once
    // a prompt is read, and halved every freq_half generated tokens. Counts summed over a long prompt otherwise held
    // its experts in the cache for good, the answer's own never picked often enough to take their place: after a 4K
    // prompt 85 of a token's 280 experts ran on the GPU and 23 were admitted in 120 tokens, against ~148 and 15 a token
    // after a short one.  NEMO_FREQ_SHIFT (0-31, 31 clears them; 8, less after a prompt under 4,096 tokens:
    // prompt_fade_shift), NEMO_FREQ_HALF (0: never; 128)
    int freq_shift = 8, freq_half = 128, freq_gen = 0;   // (8 / 128: after 16K 26.0 / 24.9 tok/s against 24.2 / 24.0)
    void freq_fade(int sh) {
        if (sh <= 0) return;
        for (uint32_t& f : freq) f = sh >= 31 ? 0 : f >> sh;
    }
    // a prompt of n tokens is read, by prefill or by --serve's own loop
    void prompt_done(int n) {
        take_back();
        if (n > GRAPH_T) freq_fade(nemo::prompt_fade_shift(n, freq_shift));
        if (pf_q.ready() && pf_min > 0) pf_q.drop_all();
        std::fill(pf_whole.begin(), pf_whole.end(), 0);
        tier_warm();
    }
    // T tokens' input rows, at positions p .., into every one of their streams, from the pass's token c on
    void put_streams(const int* toks, int T, int p, int c = 0) {
        std::vector<float> rows((size_t) T * E);
        for (int t = 0; t < T; ++t)
            if (toks[t] < 0 || toks[t] >= n_vocab) die("token " + std::to_string(toks[t]) + " out of the vocabulary");
        input_rows(toks, T, p, rows.data(), E);
        if (T <= GRAPH_T) {   // (one copy: fewer calls for a generated token)
            std::vector<float> all;
            all.reserve(rows.size() * n_stream);
            for (int t = 0; t < T; ++t)
                for (int st = 0; st < n_stream; ++st) all.insert(all.end(), rows.begin() + (long) t * E, rows.begin() + (long) (t + 1) * E);
            CK(cudaMemcpyAsync(streams_at(c), all.data(), all.size() * 4, cudaMemcpyHostToDevice, s));
            CK(cudaStreamSynchronize(s));
            return;
        }
        const size_t w = (size_t) E * 4;
        CK(cudaMemcpyAsync(x_b, rows.data(), rows.size() * 4, cudaMemcpyHostToDevice, s));
        for (int st = 0; st < n_stream; ++st)
            CK(cudaMemcpy2DAsync(streams_at(c) + (size_t) st * E, w * n_stream, x_b, w, w, T, cudaMemcpyDeviceToDevice, s));
        CK(cudaStreamSynchronize(s));   // (rows is the host's)
    }
    // Where a pass leaves a checkpoint behind on its way: after the token before position pos, into c (ckpt_pick's).  toks:
    // the tokens before it, for a prefix checkpoint
    struct Ckpt;
    struct Mark { int pos; Ckpt* c; const int* toks; };
    // A prompt's pass: the T tokens (up to PMAX) at positions p .. p + T - 1, a layer at a time.  A layer's routers go
    // first, for all of them; while the GPU runs the mixer over the tokens, TMAX at a time, the host has the picks, reads
    // the experts and copies them over.  The experts then run once each for every token that picked them (moe_grouped),
    // and the rest of the layer follows TMAX at a time.  The logits of the last token in h_logits when want_logits, the MTP
    // head's cache brought up to it, and a checkpoint at each of the marks (positions within the pass, in order).
    // False when `stop` was set on the way: the states are then no conversation's, reset() comes next
    std::atomic<bool>* stop = nullptr;
    std::function<void(int)> on_pass;   // (called after each layer with the prompt's position it amounts to)
    bool pass(const int* toks, int T, int p, bool want_logits, const std::vector<Mark>& marks = {}) {
        if (T < 1 || T > PMAX) die("a pass of " + std::to_string(T) + " tokens");
        if (p + T > max_ctx) die("past --max-context");
        admit_left = admit_max * T;
        prof_tokens += T;
        const double ts0 = prof ? now_s() : 0;
        lend_for(T);
        struct Back {   // (whatever way it ends: a generated token's buffers)
            Engine* e;
            ~Back() { if (e->lending) e->RowBufs::operator=(e->tok_bufs); }
        } back{this};
        struct Part { int c, n; const Mark* m; };   // (n tokens from c on; m: the mark at their end)
        std::vector<Part> parts;
        size_t mk = 0;
        for (int c = 0; c < T;) {
            while (mk < marks.size() && marks[mk].pos <= p + c) ++mk;
            int n = std::min(TMAX, T - c);
            const Mark* m = mk < marks.size() && marks[mk].pos <= p + c + n ? &marks[mk] : nullptr;
            if (m) n = m->pos - p - c;
            parts.push_back({c, n, m});
            c += n;
        }
        if (T >= 1024) prefetch_ahead(-1, n_expert);   // (so many tokens pick nearly every expert)
        for (const Part& a : parts) put_streams(toks + a.c, a.n, p + a.c, a.c);
        size_t at = 0;   // (where a layer's states go in a checkpoint)
        for (int li = 0; li < n_layer; ++li) {
            Layer& l = L[li];
            const bool moe = l.ffn == Ffn::Moe;
            if (stop && *stop) return false;
            if (moe) {
                for (const Part& a : parts) { moe_read(li, a.n, a.c); moe_route(li, a.n, a.c); }
                CK(cudaEventRecord(ev_route, s));
                cudaStreamQuery(s);   // (Windows: off to the GPU now)
            }
            for (const Part& a : parts) {
                layer_mix(li, a.n, p + a.c, a.c);
                if (a.m && l.mixer == Mixer::Gdp) ckpt_layer(a.m->c, l, at);
            }
            send(s);
            if (l.mixer == Mixer::Gdp) at += ckpt_layer_floats();
            if (moe) {
                const double tw = prof ? now_s() : 0;
                if (route_first) CK(cudaEventSynchronize(ev_route));
                else CK(cudaStreamSynchronize(s));
                if (prof) t_wait += now_s() - tw;
                moe_grouped(l, li, T);
            }
            for (const Part& a : parts) {
                layer_ffn(li, a.n, a.c);
                if (moe) { moe_shared(li, a.n); moe_post(li, a.n, a.c); }
                layer_back(li, a.n, a.c);
            }
            if (on_pass) on_pass(p + (int) ((long long) T * (li + 1) / (n_layer + 1)));
        }
        pos = p + T;
        for (const Part& a : parts) {
            const bool last = a.c + a.n == T;
            if (mtp) {
                k_hc_read<<<dim3(1, a.n), TB, 0, s>>>(streams_at(a.c), n_stream, E, hc_head_read, out_norm, hid_b, eps,
                                                      (size_t) n_stream * E, E);
                if (last && want_logits) last_logits(hid_b + (size_t) (a.n - 1) * E);
                mtp_follow(toks + a.c, a.n, p + a.c);
            } else if (score_row) {
                // (every token's logits, SCORE_ROWS at a time: a vocabulary of 262,144 is 1 MB a token)
                for (int t0 = 0; t0 < a.n; t0 += SCORE_ROWS) {
                    const int n = std::min(SCORE_ROWS, a.n - t0);
                    k_hc_read<<<dim3(1, n), TB, 0, s>>>(streams_at(a.c + t0), n_stream, E, hc_head_read, out_norm, sc_hid, eps,
                                                        (size_t) n_stream * E, E);
                    mvb(head_w, sc_hid, sc_logits, n, false);
                    CK(cudaMemcpyAsync(h_score.data(), sc_logits, (size_t) n * n_vocab * 4, cudaMemcpyDeviceToHost, s));
                    CK(cudaStreamSynchronize(s));
                    for (int t = 0; t < n; ++t) score_row(p + a.c + t0 + t, h_score.data() + (size_t) t * n_vocab);
                    if (last && t0 + n == a.n)
                        std::memcpy(h_logits.data(), h_score.data() + (size_t) (n - 1) * n_vocab, (size_t) n_vocab * 4);
                }
            } else if (last && want_logits) {
                k_hc_read<<<1, TB, 0, s>>>(streams_at(T - 1), n_stream, E, hc_head_read, out_norm, x, eps, 0, 0);
                last_logits(x);
            }
            if (a.m) {
                ckpt_pend(a.m->c);
                CK(cudaStreamSynchronize(s));   // (its states are copied, and the head's rows)
                a.m->c->pos = a.m->pos;
                if (a.m->toks) a.m->c->toks.assign(a.m->toks, a.m->toks + a.m->pos);
            }
        }
        if (prof) t_step += now_s() - ts0;
        return true;
    }
    // a prompt's T tokens at p .. (up to PMAX): a pass of them, or a batch when they are few
    bool read(const int* toks, int T, int p, bool want_logits, const std::vector<Mark>& marks = {}) {
        if (prompt_chunked && T > GROUP_FROM && n_moe > 0) return pass(toks, T, p, want_logits, marks);
        step_batch(toks, T, p, want_logits);
        mtp_follow(toks, T, p);
        return true;
    }
    // h: a token's normed output -> h_logits
    void last_logits(const float* h) {
        mv(head_w, h, logits);
        CK(cudaMemcpyAsync(h_logits.data(), logits, (size_t) n_vocab * 4, cudaMemcpyDeviceToHost, s));
        CK(cudaStreamSynchronize(s));
    }
    void step_batch(const int* toks, int T, int p, bool want_logits, bool all_logits = false) {
        if (T < 1 || T > TMAX) die("a batch of " + std::to_string(T) + " tokens");
        if (p + T > max_ctx) die("past --max-context");
        if (T <= GRAPH_T && freq_half > 0 && (freq_gen += T) >= freq_half) {
            freq_gen = 0;
            freq_fade(1);
        }
        admit_left = admit_max * T;   // (a batch takes in as many as its tokens one by one would)
        prof_tokens += T;
        const double ts0 = prof ? now_s() : 0;
        struct StepTime {
            Engine* e; double t0;
            ~StepTime() { if (e->prof) e->t_step += now_s() - t0; }
        } step_time{this, ts0};
        put_streams(toks, T, p);
        // (a generated token: a gdp layer's fixed work, before and after its experts, replayed from CUDA graphs)
        const bool graphs = T <= GRAPH_T && use_graphs;
        for (int li = 0; li < n_layer; ++li) {
            Layer& l = L[li];
            const bool moe = l.ffn == Ffn::Moe, routed = moe && route_first && T <= GRAPH_T;
            if (routed) {
                const auto route = [&] { moe_read(li, T); moe_route(li, T); };
                if (graphs) replay(g_route[(size_t) T * n_layer + li], route);
                else route();
                CK(cudaEventRecord(ev_route, s));
            }
            if (graphs && l.mixer == Mixer::Gdp) {
                replay(g_pre[(size_t) T * n_layer + li], [&] {
                    layer_front(li, T, p, routed);
                    if (routed) moe_shared(li, T);
                    else if (moe) moe_pre(li, T);
                    else layer_back(li, T);
                });
                if (moe) {
                    moe_batch(li, T, true, false, routed);
                    replay(g_post[(size_t) T * n_layer + li], [&] { moe_post(li, T); layer_back(li, T); });
                }
                continue;
            }
            layer_front(li, T, p, routed);
            if (routed) moe_shared(li, T);
            if (moe) moe_batch(li, T, routed, true, routed);
            layer_back(li, T);
        }
        pos = p + T;
        const double th0 = prof ? now_s() : 0;
        struct HeadTime {
            Engine* e; double t0;
            ~HeadTime() { if (e->prof) e->t_head += now_s() - t0; }
        } head_time{this, th0};
        if (mtp) {
            // (every token's output, the MTP head's input; with all_logits, the logits of each, T <= GRAPH_T)
            k_hc_read<<<dim3(1, T), TB, 0, s>>>(streams_b, n_stream, E, hc_head_read, out_norm, hid_b, eps,
                                                (size_t) n_stream * E, E);
            if (all_logits) {
                if (T > GRAPH_T) die("all_logits past " + std::to_string(GRAPH_T) + " tokens");
                mvb(head_w, hid_b, logits_all, T);
                CK(cudaMemcpyAsync(h_logits_all.data(), logits_all, (size_t) T * n_vocab * 4, cudaMemcpyDeviceToHost, s));
                CK(cudaStreamSynchronize(s));
                std::memcpy(h_logits.data(), h_logits_all.data() + (size_t) (T - 1) * n_vocab, (size_t) n_vocab * 4);
                return;
            }
            if (!want_logits) return;
            last_logits(hid_b + (size_t) (T - 1) * E);
        } else {
            if (!want_logits) return;
            k_hc_read<<<1, TB, 0, s>>>(streams_at(T - 1), n_stream, E, hc_head_read, out_norm, x, eps, 0, 0);
            last_logits(x);
        }
    }

    // ---- MTP
    int mtp_draft = 2;
    float *m_hin = nullptr, *logits_all = nullptr;
    std::vector<float> h_logits_all;
    long mtp_rounds = 0, mtp_drafted = 0, mtp_accepted = 0, mtp_skipped = 0;
    static constexpr int MTP_REST_ROWS = 64;   // (m_hin's rows for the outputs the head reads when it wakes)
    int mtp_pause_after = 4, mtp_pause = 16, mtp_low = 0, mtp_rest = 0;
    long mtp_rested = 0;
    // NEMO_MTP_VOCAB: the head guesses among the vocabulary's first rows only (0: all of it). Tekken numbers its
    // special tokens first, then the bytes, then its pieces from the commonest; the whole 262,144-row projection, its
    // copy to the host and its softmax took about 3.5 ms of a 6.4 ms head step, as long as the trunk's own. The
    // trunk still scores every token, so a word past these rows is never guessed, never wrong
    int mtp_vocab = 32768;
    std::vector<float> h_dlog;   // (the guess's logits, mtp_vocab rows or all of them)
    float mtp_p = 0.85f;   // NEMO_MTP_P (see mtp_round): on code 24.2 tok/s against 23.4 with every guess and 22.4 without

    // ---- scoring (--score-from, --check-attn): score_row gets every position's logits of a prompt's passes
    static constexpr int SCORE_ROWS = 64;
    std::function<void(int, const float*)> score_row;
    float *sc_hid = nullptr, *sc_logits = nullptr;
    std::vector<float> h_score;
    void score_init() {
        if (sc_hid != nullptr) return;
        sc_hid = dalloc((size_t) SCORE_ROWS * E);
        sc_logits = dalloc((size_t) SCORE_ROWS * n_vocab);
        h_score.resize((size_t) SCORE_ROWS * n_vocab);
    }

    // the head for T positions q0 ..: toks[t] the token after position q0 + t, hin's row t the trunk's (or the head's
    // own, for a guess after a guess) output at q0 + t; m_out's rows its outputs, the last one's logits over the first
    // mtp_vocab rows in h_dlog
    void mtp_step(const int* toks, const float* hin, int T, int q0, bool want_logits) {
        Layer& l = L[mtp_li];
        if (T < 1) return;
        {
            std::vector<float> rows((size_t) T * E);
            input_rows(toks, T, q0 + 1, rows.data(), E);
            CK(cudaMemcpyAsync(m_e, rows.data(), rows.size() * 4, cudaMemcpyHostToDevice, s));
            CK(cudaStreamSynchronize(s));
        }
        k_rms_rows<<<T, TB, 0, s>>>(m_e, l.enorm, m_cat, E, eps, (size_t) 2 * E);
        k_rms_rows<<<T, TB, 0, s>>>(hin, l.hnorm, m_cat + E, E, eps, (size_t) 2 * E);
        mvb(l.eh_proj, m_cat, m_h0, T);
        rms(m_h0, l.attn_norm, x_b, E, T);
        rms(m_h0, l.pre_exp_norm, sc_b, E, T);
        mqa_batch(l, T, q0);
        // (only the last row's output is ever read - the next guess, or the guess after it - and nothing at all when
        // the head only follows the trunk: the rows before it need only their keys and values, which the attention
        // wrote. Their mixture of experts, each row its own 10 experts on the CPU, was most of the head's cost when it
        // caught up on a prompt or after resting)
        if (!want_logits) return;
        const size_t last = (size_t) (T - 1) * E;
        CK(cudaMemcpyAsync(m_h1, m_h0 + last, (size_t) E * 4, cudaMemcpyDeviceToDevice, s));
        k_add<<<nblk((long) E), TB, 0, s>>>(m_h1, mix_b + last, E);
        if (T > 1) CK(cudaMemcpyAsync(sc_b, sc_b + last, (size_t) E * 4, cudaMemcpyDeviceToDevice, s));
        rms(m_h1, l.ffn_norm, y_b, E, 1);
        moe_batch(mtp_li, 1);
        k_add<<<nblk((long) E), TB, 0, s>>>(m_h1, f_b, E);
        rms(m_h1, l.head_norm, m_out + last, E, 1);
        const int nv = mtp_vocab > 0 && mtp_vocab < n_vocab ? mtp_vocab : n_vocab;
        mv_raw(head_w.p, head_w.type, head_w.n_in, nv, m_out + last, logits);   // (the first nv rows, one after another)
        h_dlog.resize(nv);
        CK(cudaMemcpyAsync(h_dlog.data(), logits, (size_t) nv * 4, cudaMemcpyDeviceToHost, s));
        CK(cudaStreamSynchronize(s));
    }

    // the head's cache lags the trunk's: rows of m_hin hold the trunk's output at pend_pos .. pend_pos + pend_n - 1,
    // whose next tokens are pend_tok and then a token not chosen yet
    int pend_pos = -1, pend_n = 0;
    std::vector<int> pend_tok;
    // after the trunk ran toks[0 .. T) at p ..: the head's cache for the pending positions and those before the last,
    // each with the token after it; the last position's output becomes the pending row
    void mtp_follow(const int* toks, int T, int p) {
        if (!mtp || T < 1) return;
        if (pend_n > 0 && pend_pos + pend_n != p) pend_n = 0, pend_tok.clear();   // (another conversation)
        std::vector<int> tk = pend_tok;
        if (pend_n > 0) tk.push_back(toks[0]);
        const int q0 = pend_n > 0 ? pend_pos : p;
        for (int t = 0; t + 1 < T; ++t) tk.push_back(toks[t + 1]);
        if (T > 1)
            CK(cudaMemcpyAsync(m_hin + (size_t) pend_n * E, hid_b, (size_t) (T - 1) * E * 4, cudaMemcpyDeviceToDevice, s));
        for (int i = 0; i < (int) tk.size(); i += TMAX)
            mtp_step(tk.data() + i, m_hin + (size_t) i * E, std::min(TMAX, (int) tk.size() - i), q0 + i, false);
        CK(cudaMemcpyAsync(m_hin, hid_b + (size_t) (T - 1) * E, (size_t) E * 4, cudaMemcpyDeviceToDevice, s));
        pend_pos = p + T - 1;
        pend_n = 1;
        pend_tok.clear();
    }

    // one step of generation with the head, a the token the trunk's last logits chose (at position P, not run yet):
    // the head guesses mtp_draft tokens after it, the trunk runs a and the guesses in one batch, and pick (the
    // sampler, on a token's logits) keeps the guesses it agrees with.  Returns them and the trunk's next token, which
    // the next step starts from; the trunk's state goes back to just after the last one kept
    std::vector<int> mtp_round(int a, int P, const std::function<int(const float*)>& pick) {
        if (pend_n == 0 || pend_pos + pend_n != P) die("the MTP head is behind the trunk");
        // (the head at rest: the trunk alone, as without MTP, its output kept as one more pending row the head reads
        // in one batch when it wakes - see mtp_pause_after)
        if (mtp_rest > 0 && pend_n < std::min(TMAX, GRAPH_T + MTP_REST_ROWS)) {
            --mtp_rest;
            ++mtp_rested;
            step_batch(&a, 1, P, true);
            const int b = pick(h_logits.data());
            CK(cudaMemcpyAsync(m_hin + (size_t) pend_n * E, hid_b, (size_t) E * 4, cudaMemcpyDeviceToDevice, s));
            pend_tok.push_back(a);
            ++pend_n;
            pos = P + 1;
            return {b};
        }
        int D = mtp_draft;
        std::vector<int> d(D);
        {
            std::vector<int> tk = pend_tok;
            tk.push_back(a);
            mtp_step(tk.data(), m_hin, pend_n, pend_pos, true);
            d[0] = argmax_v(h_dlog);
        }
        // (NEMO_MTP_P: a guess the head gives less than this probability ends the guesses there, the round checking
        // only those before it, none at all for the first: each checked token picks experts of its own, which the CPU
        // computes and the SSD may have to read, so a guess likely to be thrown away costs more than it saves; 0 off)
        if (mtp_p > 0 && top_prob(h_dlog) < mtp_p) D = 0;
        for (int j = 1; j < D; ++j) {
            CK(cudaMemcpyAsync(m_hin, m_out + (size_t) (j == 1 ? pend_n - 1 : 0) * E, (size_t) E * 4,
                               cudaMemcpyDeviceToDevice, s));
            mtp_step(&d[j - 1], m_hin, 1, P - 1 + j, true);
            d[j] = argmax_v(h_dlog);
            if (mtp_p > 0 && top_prob(h_dlog) < mtp_p) {
                D = j;
                break;
            }
        }
        d.resize(D);
        if (D == 0) ++mtp_skipped;
        std::vector<int> vt(1, a);
        vt.insert(vt.end(), d.begin(), d.end());
        step_batch(vt.data(), D + 1, P, true, true);
        std::vector<int> out;
        int k = 0, b = -1;
        for (; k <= D; ++k) {
            const int t = pick(h_logits_all.data() + (size_t) k * n_vocab);
            if (k < D && t == d[k]) { out.push_back(t); continue; }
            b = t;
            break;
        }
        out.push_back(b);
        ++mtp_rounds;
        mtp_drafted += D;
        mtp_accepted += k;
        // (NEMO_MTP_PAUSE_AFTER steps in a row that gave one token: the head rests NEMO_MTP_PAUSE steps. Even a step
        // without a guess runs the head, a layer with experts of its own on the CPU: on prose, where it is right a
        // third of the time, MTP at P = 0.85 was 6% slower than none)
        if (k == 0) {
            if (mtp_pause_after > 0 && ++mtp_low >= mtp_pause_after) mtp_rest = mtp_pause, mtp_low = 0;
        } else {
            mtp_low = 0;
        }
        if (k < D) mtp_rewind(k);
        pos = P + k + 1;
        // (the outputs at P .. P + k: pending, with the tokens after them)
        CK(cudaMemcpyAsync(m_hin, hid_b, (size_t) (k + 1) * E * 4, cudaMemcpyDeviceToDevice, s));
        pend_pos = P;
        pend_n = k + 1;
        pend_tok.assign(d.begin(), d.begin() + k);
        return out;
    }
    static int argmax_v(const std::vector<float>& v) { return (int) (std::max_element(v.begin(), v.end()) - v.begin()); }
    // the softmax's largest probability over logits v
    static float top_prob(const std::vector<float>& v) {
        const float m = *std::max_element(v.begin(), v.end());
        double z = 0;
        for (float x : v) z += std::exp((double) x - m);
        return (float) (1.0 / z);
    }

    // back to the recurrence after token k of the last check (k < its length - 1)
    void mtp_rewind(int k) {
        for (int i = 0; i < n_layer; ++i) {
            Layer& l = L[i];
            if (l.mixer != Mixer::Gdp) continue;
            CK(cudaMemcpyAsync(l.state, l.snap_state[k], (size_t) H * DK * DV * 4, cudaMemcpyDeviceToDevice, s));
            CK(cudaMemcpyAsync(l.conv_state, l.snap_conv[k], (size_t) 3 * C * 4, cudaMemcpyDeviceToDevice, s));
        }
    }

    // one token at position p: the logits in h_logits when want_logits
    void step(int tok, int p, bool want_logits) { step_batch(&tok, 1, p, want_logits); }

    // a prompt's tokens from position p, in passes of PMAX: the last one's logits in h_logits
    void prefill(const int* toks, int n, int p) {
        for (int i = 0; i < n; i += PMAX) {
            const int T = std::min(PMAX, n - i);
            more_batches = i + T < n;
            read(toks + i, T, p + i, i + T == n);
        }
        prompt_done(n);
    }

    // Checkpoints of the recurrence: the DeltaProduct states and convolutions after position pos, in pinned host
    // memory, so a prompt that leaves the conversation a little way back (Mantissa's loop guard dropping repeats, an
    // edited last message) starts from the nearest one at or before where they part instead of position 0.  The KV
    // caches need nothing: they are written over from there.  NEMO_CKPT=0 turns them off, NEMO_CKPT_EVERY the gap in
    // generated tokens (default 128).
    // Beside them, prefix checkpoints: the state where a request parted from the one before it after a long shared
    // start (a new chat after another: the same system prompt and tools, then another question), or where its last
    // user message starts.  They outlive reset() and keep their tokens: good for a request that starts with them
    // while the conversation the caches hold has them too.  Also where the tools start: Mistral's prompt has them just
    // before the last user message, so the next turn parts there.  NEMO_CKPT_PREFIX: how many (default 4, 0 off).
    // With --mtp a checkpoint also keeps the head's pending rows (m_hin: the trunk's outputs it has not read yet, and
    // the tokens after them); the head's own KV cache before them is the conversation's, as the trunk's is
    struct Ckpt {
        int pos = -1; float* buf = nullptr; bool prefix = false; std::vector<int> toks;
        int pend_pos = -1, pend_n = 0; std::vector<int> pend_tok; std::vector<float> hin;
    };
    std::vector<Ckpt> ckpts;
    static constexpr int kPrefixLeast = 512;   // (a shared start this much past where the request starts: worth one)
    int user_token = -1;                       // (the role token of a user message: Mistral's [INST])
    int tools_token = -1;                      // ([AVAILABLE_TOOLS]: the tools go before the first user message)
    // --vision: the request's picture rows, by position (nullptr: the token's own embedding).  A picture's [IMG]
    // positions read the rows mantissa-vision wrote in place of the token's row, in the trunk and the MTP head alike
    std::vector<const float*> pos_row;
    const float* row_at(int p) const { return p >= 0 && (size_t) p < pos_row.size() ? pos_row[p] : nullptr; }
    size_t ckpt_floats = 0;
    int ckpt_every = 128;
    void ckpt_init() {
        const char* v = std::getenv("NEMO_CKPT");
        const int n = v != nullptr ? std::max(0, std::atoi(v)) : 8;
        if (const char* g = std::getenv("NEMO_CKPT_EVERY")) ckpt_every = std::max(16, std::atoi(g));
        for (int i = 0; i < n_layer; ++i)
            if (L[i].mixer == Mixer::Gdp) ckpt_floats += (size_t) H * DK * DV + (size_t) 3 * C;
        const char* pv = std::getenv("NEMO_CKPT_PREFIX");
        const int np = pv != nullptr ? std::max(0, std::atoi(pv)) : 4;
        if (n + np == 0 || ckpt_floats == 0) return;
        ckpts.resize(n + np);
        for (int i = n; i < n + np; ++i) ckpts[i].prefix = true;
        for (Ckpt& c : ckpts) CK(cudaMallocHost(&c.buf, ckpt_floats * 4));
    }
    size_t ckpt_layer_floats() const { return (size_t) H * DK * DV + (size_t) 3 * C; }
    // layer l's states as they are at this point of s, at float `at` of the checkpoint
    void ckpt_layer(Ckpt* c, const Layer& l, size_t at) {
        const size_t ns = (size_t) H * DK * DV;
        CK(cudaMemcpyAsync(c->buf + at, l.state, ns * 4, cudaMemcpyDeviceToHost, s));
        CK(cudaMemcpyAsync(c->buf + at + ns, l.conv_state, (size_t) 3 * C * 4, cudaMemcpyDeviceToHost, s));
    }
    void ckpt_write(Ckpt* c) {
        size_t at = 0;
        for (int i = 0; i < n_layer; ++i) {
            if (L[i].mixer != Mixer::Gdp) continue;
            ckpt_layer(c, L[i], at);
            at += ckpt_layer_floats();
        }
        ckpt_pend(c);
        CK(cudaStreamSynchronize(s));
    }
    // the MTP head's pending rows
    void ckpt_pend(Ckpt* c) {
        c->pend_n = mtp && pend_n > 0 ? pend_n : 0;
        if (c->pend_n > 0) {
            c->hin.resize((size_t) pend_n * E);
            CK(cudaMemcpyAsync(c->hin.data(), m_hin, c->hin.size() * 4, cudaMemcpyDeviceToHost, s));
            c->pend_pos = pend_pos;
            c->pend_tok = pend_tok;
        }
    }
    // the checkpoint the recurrence after p tokens goes into: the oldest of its kind that `taken` has no mark on, or
    // nullptr where one has it already.  prefix: with the tokens, toks[0 .. p)
    Ckpt* ckpt_pick(bool prefix, int p, const int* toks, const std::vector<Mark>& taken = {}) {
        if (p <= 0) return nullptr;
        Ckpt* c = nullptr;
        for (Ckpt& k : ckpts) {
            if (k.prefix != prefix) continue;
            if (std::any_of(taken.begin(), taken.end(), [&](const Mark& m) { return m.c == &k; })) continue;
            if (k.pos == p && (!prefix || std::equal(k.toks.begin(), k.toks.end(), toks))) return nullptr;
            if (c == nullptr || k.pos < c->pos) c = &k;
        }
        return c;
    }
    // the recurrence as it is now, after the p tokens toks[0 .. p), as a prefix checkpoint (replacing the oldest one)
    void ckpt_save_prefix(const int* toks, int p) {
        if (Ckpt* c = ckpt_pick(true, p, toks)) {
            ckpt_write(c);
            c->pos = p;
            c->toks.assign(toks, toks + p);
        }
    }
    // the recurrence as it is now, after pos tokens (replacing the oldest checkpoint)
    void ckpt_save(int p) {
        if (Ckpt* c = ckpt_pick(false, p, nullptr)) {
            ckpt_write(c);
            c->pos = p;
        }
    }
    // the checkpoints a pass of T tokens from p leaves on its way: a prefix one at each of the splits inside it (toks: the
    // request's tokens from position 0), an ordinary one every ckpt_step tokens
    int ckpt_step = 2048;
    std::vector<Mark> ckpt_marks(int p, int T, const std::vector<size_t>& splits, const int* toks) {
        std::vector<Mark> m;
        for (size_t q : splits)
            if ((int) q > p && (int) q < p + T)
                if (Ckpt* c = ckpt_pick(true, (int) q, toks, m)) m.push_back({(int) q, c, toks});
        for (int q = p + ckpt_step; q < p + T; q += ckpt_step)
            if (std::none_of(m.begin(), m.end(), [&](const Mark& x) { return x.pos == q; }))
                if (Ckpt* c = ckpt_pick(false, q, nullptr, m)) m.push_back({q, c, nullptr});
        for (Mark& x : m) x.c->pos = -1;   // (not one until the pass is through)
        std::sort(m.begin(), m.end(), [](const Mark& a, const Mark& b) { return a.pos < b.pos; });
        return m;
    }
    // back to the latest checkpoint at or before position limit: its position, or 0 (nothing to go back to: reset).
    // toks: the request's tokens, for the prefix checkpoints (theirs must start it; the caches hold the conversation
    // up to limit, which the request agrees with)
    int ckpt_restore(int limit, const int* toks = nullptr, size_t n_toks = 0) {
        Ckpt* best = nullptr;
        for (Ckpt& k : ckpts) {
            if (k.pos <= 0 || k.pos > limit || (best != nullptr && k.pos <= best->pos)) continue;
            if (k.prefix && (toks == nullptr || (size_t) k.pos > n_toks || !std::equal(k.toks.begin(), k.toks.end(), toks)))
                continue;
            best = &k;
        }
        if (best == nullptr) return 0;
        const float* o = best->buf;
        for (int i = 0; i < n_layer; ++i) {
            Layer& l = L[i];
            if (l.mixer != Mixer::Gdp) continue;
            CK(cudaMemcpyAsync(l.state, o, (size_t) H * DK * DV * 4, cudaMemcpyHostToDevice, s));
            o += (size_t) H * DK * DV;
            CK(cudaMemcpyAsync(l.conv_state, o, (size_t) 3 * C * 4, cudaMemcpyHostToDevice, s));
            o += (size_t) 3 * C;
        }
        if (mtp) {   // (the head's pending rows as they were; none kept: it starts again from the next prompt token)
            mtp_rest = mtp_low = 0;
            if (best->pend_n > 0 && best->pend_pos + best->pend_n == best->pos) {
                CK(cudaMemcpyAsync(m_hin, best->hin.data(), best->hin.size() * 4, cudaMemcpyHostToDevice, s));
                pend_pos = best->pend_pos, pend_n = best->pend_n, pend_tok = best->pend_tok;
            } else {
                pend_pos = -1, pend_n = 0;
                pend_tok.clear();
            }
        }
        CK(cudaStreamSynchronize(s));
        for (Ckpt& k : ckpts) if (!k.prefix && k.pos > best->pos) k.pos = -1;   // (another continuation's)
        pos = best->pos;
        return best->pos;
    }

    // a new conversation: the recurrent states and the convolutions' history back to zero (the KV caches are written
    // over from position 0)
    void reset() {
        for (Ckpt& k : ckpts) if (!k.prefix) k.pos = -1;   // (the prefix ones keep their tokens: still good if they match)
        for (Layer& l : L) {
            if (l.mixer != Mixer::Gdp) continue;
            CK(cudaMemsetAsync(l.conv_state, 0, (size_t) 3 * C * 4, s));
            CK(cudaMemsetAsync(l.state, 0, (size_t) H * DK * DV * 4, s));
        }
        CK(cudaStreamSynchronize(s));
        pos = 0;
        pend_pos = -1, pend_n = 0;
        mtp_rest = mtp_low = 0;
        pend_tok.clear();
    }
};

static int argmax(const std::vector<float>& v) { return (int) (std::max_element(v.begin(), v.end()) - v.begin()); }

int main(int argc, char** argv) {
    strata::platform::no_power_throttling();
    // The CPU lane's experts come cold from RAM: their rows prefetched 2 KB ahead by default (MANTISSA_ROW_PREFETCH=0
    // turns it off); on one Sapphire Rapids core an IQ2_XS up 0.31 -> 0.21 ms, an IQ3_S down 0.91 -> 0.26 ms with the
    // new rows.  The kernels read it once, so before anything runs.
    if (std::getenv("MANTISSA_ROW_PREFETCH") == nullptr) {
#if defined(_WIN32)
        _putenv_s("MANTISSA_ROW_PREFETCH", "1");
#else
        setenv("MANTISSA_ROW_PREFETCH", "1", 0);
#endif
    }
#if defined(_WIN32)
    // NEMO_WS_GB=G: a working-set minimum of G GB (soft).  Windows trims the mapped file's pages from the working set
    // to the standby list, and every one the CPU lane touches again is a page fault: about 4,300 a generated token on
    // the laptop, the same with 1, 4 or 8 threads.  A higher minimum keeps more of them mapped.
    if (const char* v = std::getenv("NEMO_WS_GB"); v != nullptr && std::atof(v) > 0) {
        const SIZE_T mn = (SIZE_T) (std::atof(v) * (1ull << 30)), mx = mn + ((SIZE_T) 1 << 30);
        const BOOL ok = SetProcessWorkingSetSizeEx(GetCurrentProcess(), mn, mx,
                                                   QUOTA_LIMITS_HARDWS_MIN_DISABLE | QUOTA_LIMITS_HARDWS_MAX_DISABLE);
        std::fprintf(stderr, "nemochonk: working-set minimum %.1f GB: %s (%lu)\n", std::atof(v), ok ? "set" : "refused",
                     ok ? 0ul : (unsigned long) GetLastError());
    }
#endif
    std::string model, tokens_s, dump;
    int n_gen = 0;
    double cache_gb = -1;
    int max_ctx = 8192;
    bool serve = false, cpu_lane = true, check_batch = false, check_attn = false, vision = false;
    int score_from = -1, score_tail = 64, check_ckpt = 0;
    std::string mtp_file;
    std::vector<int> eos;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) die(a + " needs a value");
            return argv[++i];
        };
        if (a == "--model") model = next();
        else if (a == "--tokens") tokens_s = next();
        else if (a == "--gen") n_gen = std::atoi(next().c_str());
        else if (a == "--dump") dump = next();
        else if (a == "--cache-gb") cache_gb = std::atof(next().c_str());
        else if (a == "--max-context") max_ctx = std::atoi(next().c_str());
        else if (a == "--serve") serve = true;
        else if (a == "--eos") eos = parse_ids(next());
        else if (a == "--no-cpu-lane") cpu_lane = false;
        else if (a == "--check-batch") check_batch = true;
        else if (a == "--mtp") mtp_file = next();
        else if (a == "--vision") vision = true;
        else if (a == "--score-from") score_from = std::atoi(next().c_str());
        else if (a == "--tail") score_tail = std::max(0, std::atoi(next().c_str()));
        else if (a == "--check-attn") check_attn = true;
        else if (a == "--check-ckpt") check_ckpt = std::max(1, std::atoi(next().c_str()));
        else {
            std::fprintf(stderr,
                         "nemochonk: unknown argument %s\n"
                         "usage: mantissa-nemochonk --model M.gguf (--tokens IDS|@FILE [--gen N] [--dump DIR] | --serve)\n"
                         "                          [--cache-gb G] [--max-context N] [--eos ID,..] [--no-cpu-lane]\n"
                         "                          [--score-from K [--tail N] [--check-attn]] [--check-ckpt D]\n"
                         "                          [--mtp HEAD.gguf] [--vision (--serve takes pictures: GENI requests, "
                         "embeddings from mantissa-vision)]\n",
                         a.c_str());
            return 2;
        }
    }
    if (model.empty() || (tokens_s.empty() && !serve)) die("--model and --tokens or --serve");
    Engine e;
    e.max_ctx = std::max(16, max_ctx);
    e.cpu_lane = cpu_lane;
    e.mtp_path = mtp_file;
    e.load(model, cache_gb);
    if (const char* v = std::getenv("NEMO_DISK_BENCH"); v != nullptr && v[0] == '1') {
        e.disk_bench();
        return 0;
    }
    e.ckpt_init();
    {   // (the prefix checkpoints' marks, by name: Mistral's [INST] and [AVAILABLE_TOOLS])
        strata::MetaValue tv;
        if (e.g->get_full("tokenizer.ggml.tokens", tv))
            for (size_t i = 0; i < tv.items.size() && i < 4096; ++i) {
                if (tv.items[i].s == "[INST]") e.user_token = (int) i;
                if (tv.items[i].s == "[AVAILABLE_TOOLS]") e.tools_token = (int) i;
            }
    }
    if (eos.empty()) {
        if (const strata::MetaValue* v = e.g->get("tokenizer.ggml.eos_token_id")) eos.push_back((int) v->num());
    }
    auto is_eos = [&](int t) { return std::find(eos.begin(), eos.end(), t) != eos.end(); };

    if (!serve) {
        std::vector<int> toks = parse_ids(tokens_s);
        if (toks.empty()) die("no tokens");
        std::vector<float> all;
        const bool keep_all = !dump.empty();
        const double t0 = now_s();
        if (score_from >= 0 || check_ckpt > 0) {
            if (e.mtp) die("--score-from and --check-ckpt without --mtp");
            const int n = (int) toks.size();
            // the log-probability of target under a row of logits, and the row's top token
            auto nll_of = [&](const float* lg, int target, int* top) {
                double mx = lg[0];
                int am = 0;
                for (int i = 1; i < e.n_vocab; ++i) if (lg[i] > mx) { mx = lg[i]; am = i; }
                double se = 0;
                for (int i = 0; i < e.n_vocab; ++i) se += std::exp((double) lg[i] - mx);
                *top = am;
                return mx + std::log(se) - (double) lg[target];
            };
            auto diff = [&](const float* a, const float* b, double* worst, double* sum) {
                for (int i = 0; i < e.n_vocab; ++i) {
                    const double d = std::fabs((double) a[i] - (double) b[i]);
                    *worst = std::max(*worst, d);
                    *sum += d;
                }
            };
            if (check_ckpt > 0) {
                // a conversation that parts D tokens before the end (an edited message, the loop guard): the prompt
                // read with checkpoints after every batch as --serve does, then a different ending, then back to the
                // nearest checkpoint and the real ending.  Its last logits and 32 greedy tokens against a fresh read
                const int m = std::max(1, n - check_ckpt);
                auto greedy = [&](int p0) {
                    std::vector<int> g;
                    for (int i = 0; i < 32 && p0 + i < e.max_ctx; ++i) {
                        const int t = argmax(e.h_logits);
                        g.push_back(t);
                        e.step(t, p0 + i, true);
                    }
                    return g;
                };
                e.reset();
                e.prefill(toks.data(), n, 0);
                const std::vector<float> la = e.h_logits;
                const std::vector<int> ga = greedy(n);
                e.reset();
                std::vector<int> alt(toks.begin(), toks.begin() + m);
                for (int i = n - 1; i >= m; --i) alt.push_back(toks[i]);   // (the same ending, backwards)
                e.ckpt_step = 512;
                for (int p = 0; p < n;) {
                    const int T = std::min(e.PMAX, n - p);
                    e.read(alt.data() + p, T, p, p + T == n, e.ckpt_marks(p, T, {}, alt.data()));
                    p += T;
                    e.ckpt_save(p);
                }
                const int from = e.ckpt_restore(m);
                if (from == 0) e.reset();
                const double tr = now_s();
                e.prefill(toks.data() + from, n - from, from);
                const double tr1 = now_s();
                const std::vector<float> lb = e.h_logits;
                const std::vector<int> gb = greedy(n);
                double worst = 0, sum = 0;
                diff(la.data(), lb.data(), &worst, &sum);
                int same = 0;
                while (same < (int) ga.size() && ga[same] == gb[same]) ++same;
                std::printf("check-ckpt: %d tokens, parted at %d, resumed from the checkpoint at %d (%d tokens read "
                            "again in %.2f s): max |logit difference| %.3g, mean %.3g, top token %d / %d, %d of %zu "
                            "greedy tokens the same\n",
                            n, m, from, n - from, tr1 - tr, worst, sum / e.n_vocab, argmax(la), argmax(lb), same,
                            ga.size());
                return 0;
            }
            // perplexity of the positions from score_from on: the prompt but its last tail tokens in batches (every
            // row's logits), the tail token at a time (a generated token's path).  --check-attn: three passes, the
            // indexer's top k only, every position, the top k again; the logits of every 64th scored position and
            // of the tail kept from the first and compared
            const int tail = std::min(score_tail, std::max(0, n - 1 - score_from));
            const int npf = n - tail;   // (read in batches)
            e.score_init();
            struct Pass { double nll_pf = 0, nll_tl = 0; long n_pf = 0, n_tl = 0; std::vector<int> top; std::vector<float> keep; double secs = 0; };
            auto run = [&](bool keep) {
                Pass r;
                const double ta = now_s();
                e.reset();
                e.score_row = [&](int q, const float* lg) {
                    if (q < score_from || q + 1 >= n) return;
                    int top;
                    r.nll_pf += nll_of(lg, toks[q + 1], &top);
                    ++r.n_pf;
                    r.top.push_back(top);
                    if (keep && (q - score_from) % 64 == 0) r.keep.insert(r.keep.end(), lg, lg + e.n_vocab);
                };
                for (int p = 0; p < npf; p += e.PMAX)
                    if (!e.prompt_chunked || !e.pass(toks.data() + p, std::min(e.PMAX, npf - p), p, true))
                        die("--score-from needs NEMO_BATCH over 16");
                e.score_row = nullptr;
                for (int q = npf; q + 1 < n; ++q) {   // (h_logits: position q - 1's, the batch's last row)
                    e.step(toks[q], q, true);
                    int top;
                    r.nll_tl += nll_of(e.h_logits.data(), toks[q + 1], &top);
                    ++r.n_tl;
                    r.top.push_back(top);
                    if (keep) r.keep.insert(r.keep.end(), e.h_logits.begin(), e.h_logits.end());
                }
                r.secs = now_s() - ta;
                return r;
            };
            auto show = [&](const char* name, const Pass& r) {
                std::printf("score %s: %ld positions in batches nll %.5f ppl %.4f, %ld token at a time nll %.5f ppl "
                            "%.4f, all %.5f / %.4f (%.0f s)\n",
                            name, r.n_pf, r.nll_pf / std::max(1L, r.n_pf), std::exp(r.nll_pf / std::max(1L, r.n_pf)),
                            r.n_tl, r.nll_tl / std::max(1L, r.n_tl), std::exp(r.nll_tl / std::max(1L, r.n_tl)),
                            (r.nll_pf + r.nll_tl) / std::max(1L, r.n_pf + r.n_tl),
                            std::exp((r.nll_pf + r.nll_tl) / std::max(1L, r.n_pf + r.n_tl)), r.secs);
                std::fflush(stdout);
            };
            auto cmp = [&](const char* name, const Pass& a, const Pass& b) {
                double worst = 0, sum = 0;
                const size_t rows = std::min(a.keep.size(), b.keep.size()) / e.n_vocab;
                const size_t pf_rows = rows - (size_t) std::min<long>((long) rows, a.n_tl);
                double worst_pf = 0, sum_pf = 0;
                for (size_t r = 0; r < rows; ++r) {
                    double w = 0, sm = 0;
                    diff(a.keep.data() + r * e.n_vocab, b.keep.data() + r * e.n_vocab, &w, &sm);
                    if (r < pf_rows) { worst_pf = std::max(worst_pf, w); sum_pf += sm; }
                    else { worst = std::max(worst, w); sum += sm; }
                }
                size_t agree = 0;
                for (size_t i = 0; i < std::min(a.top.size(), b.top.size()); ++i) agree += a.top[i] == b.top[i];
                std::printf("compare %s: in batches max |logit difference| %.3g mean %.3g over %zu rows; token at a "
                            "time max %.3g mean %.3g over %zu rows; top token the same at %zu of %zu positions\n",
                            name, worst_pf, sum_pf / std::max<size_t>(1, pf_rows * e.n_vocab), pf_rows, worst,
                            sum / std::max<size_t>(1, (rows - pf_rows) * e.n_vocab), rows - pf_rows, agree,
                            std::min(a.top.size(), b.top.size()));
                std::fflush(stdout);
            };
            std::printf("score: %d tokens, positions %d .. %d scored, the last %d token at a time, batches of %d%s\n", n,
                        score_from, n - 2, tail, e.PMAX, cpu_lane ? "" : ", no CPU lane");
            if (!check_attn) {
                show(e.attn_idx ? "top k" : "every position", run(false));
                return 0;
            }
            e.attn_idx = true;
            const Pass a = run(true);
            show("top k", a);
            e.attn_idx = false;
            const Pass b = run(true);
            show("every position", b);
            e.attn_idx = true;
            const Pass c = run(true);
            show("top k again", c);
            cmp("top k vs every position", a, b);
            cmp("top k vs top k again (the noise)", a, c);
            return 0;
        }
        if (check_batch) {
            // the prompt token at a time, then in batches: the last logits must agree (to the bit without the CPU lane,
            // where every expert runs on the GPU the same way; with it, a cached expert may run on the other side)
            for (size_t i = 0; i < toks.size(); ++i) e.step(toks[i], (int) i, i + 1 == toks.size());
            const std::vector<float> a1 = e.h_logits;
            e.reset();
            const double tb = now_s();
            e.prefill(toks.data(), (int) toks.size(), 0);
            const double tb1 = now_s();
            double worst = 0;
            for (size_t i = 0; i < a1.size(); ++i) worst = std::max(worst, (double) std::fabs(a1[i] - e.h_logits[i]));
            std::printf("check-batch: %zu tokens in batches of %d (%.2f s), max |logit difference| %.3g, top token %d / %d\n",
                        toks.size(), e.PMAX, tb1 - tb, worst, argmax(a1), argmax(e.h_logits));
            e.report();
            return worst == 0 || cpu_lane ? 0 : 1;
        }
        if (keep_all) {   // (every position's logits: token at a time)
            for (size_t i = 0; i < toks.size(); ++i) {
                e.step(toks[i], (int) i, true);
                all.insert(all.end(), e.h_logits.begin(), e.h_logits.end());
            }
        } else {
            e.prefill(toks.data(), (int) toks.size(), 0);
        }
        const double t1 = now_s();
        if (e.prof && toks.size() > 64) {
            std::fprintf(stderr, "nemochonk: the prompt's profile (%zu tokens, %.1f tok/s):\n", toks.size(), toks.size() / (t1 - t0));
            e.report();
        }
        e.t_ready = e.t_gpu_moe = e.t_moe_wall = e.t_step = e.t_head = e.t_split_join = 0;
        e.split_experts = 0;
        e.fill_ns = 0; e.fillwait_ns = 0; e.g_bytes = 0;
        e.t_wait = e.t_lane = e.t_copy = e.t_route = 0;   // (the profile: the generated tokens only)
        e.prof_tokens = 0;
        e.lane_calls = 0;
        std::fill(e.lane_ph, e.lane_ph + 5, 0.0);
        std::vector<int> gen;
        if (e.mtp && !keep_all && n_gen > 0) {
            int a = argmax(e.h_logits), P = (int) toks.size();
            gen.push_back(a);
            while ((int) gen.size() < n_gen && !is_eos(a) && P + e.mtp_draft + 1 <= e.max_ctx) {
                const std::vector<int> out = e.mtp_round(a, P, [&](const float* lg) {
                    return (int) (std::max_element(lg, lg + e.n_vocab) - lg);
                });
                P += (int) out.size();
                bool end = false;
                for (int t : out) {
                    gen.push_back(t);
                    if (is_eos(t) || (int) gen.size() >= n_gen) { end = true; break; }
                }
                if (end) break;
                a = out.back();
            }
            n_gen = 0;   // (done: the loop below has nothing left)
        }
        for (int s2 = 0; s2 < n_gen; ++s2) {
            const int t = argmax(e.h_logits);
            gen.push_back(t);
            if (is_eos(t)) break;
            e.step(t, (int) (toks.size() + gen.size() - 1), true);
            if (keep_all) all.insert(all.end(), e.h_logits.begin(), e.h_logits.end());
        }
        const double t2 = now_s();
        std::fprintf(stderr, "nemochonk: prompt %zu tokens in %.2f s (%.2f tok/s), %zu generated at %.2f tok/s\n",
                     toks.size(), t1 - t0, toks.size() / std::max(1e-9, t1 - t0), gen.size(),
                     gen.size() / std::max(1e-9, t2 - t1));
        e.report();
        if (e.mtp)
            std::fprintf(stderr, "nemochonk: MTP %ld steps, %ld of %ld guesses kept (%.1f%%), %.2f tokens a step, %ld steps "
                         "without a guess, %ld with the head at rest\n",
                         e.mtp_rounds, e.mtp_accepted, e.mtp_drafted, 100.0 * e.mtp_accepted / std::max(1L, e.mtp_drafted),
                         (double) (e.mtp_accepted + e.mtp_rounds) / std::max(1L, e.mtp_rounds), e.mtp_skipped, e.mtp_rested);
        std::printf("generated:");
        for (int t : gen) std::printf(" %d", t);
        std::printf("\n");
        if (!dump.empty()) {
            std::ofstream lf(dump + "/logits.f32", std::ios::binary);
            lf.write((const char*) all.data(), (std::streamsize) (all.size() * 4));
            std::ofstream tf(dump + "/tokens.txt");
            for (size_t i = 0; i < toks.size(); ++i) tf << toks[i] << (i + 1 < toks.size() ? " " : "\n");
            for (size_t i = 0; i < gen.size(); ++i) tf << gen[i] << (i + 1 < gen.size() ? " " : "\n");
            if (!lf || !tf) die("cannot write " + dump);
        }
        return 0;
    }

    // ---- --serve
    std::string mname = "NemoChonk";
    if (const strata::MetaValue* v = e.g->get("general.name")) mname = v->s;
    for (char& ch : mname) if (ch == ' ') ch = '-';
    // --vision: pictures come as GENI <max_new> [keys] <embeddings file> <ids>, the file one or more mantissa-vision
    // records (int32 'SVE1', n, nx, ny, n_embd, then n x n_embd floats) in prompt order, each picture's rows going to
    // its run of [IMG] tokens (the server writes [IMG] x n [IMG_END]: the Pixtral encoder's rows hold its own
    // [IMG_BREAK]s).  The encoder runs on the CPU, or on the GPU beside the model ("resident"): vision_lend=0
    int img_pad = -1;
    if (vision) {
        strata::MetaValue tv;
        if (e.g->get_full("tokenizer.ggml.tokens", tv))
            for (size_t i = 0; i < tv.items.size() && i < 4096; ++i)
                if (tv.items[i].s == "[IMG]") img_pad = (int) i;
        if (img_pad < 0) die("--vision: the vocabulary has no [IMG] token");
    }
    std::printf("INFO engine=nemochonk engine_kind=nemochonk model=%s ctx=%d experts_cached=%d cpu_lane=0 mtp=%d "
                "lookup=0 arch=nemochonk arch_checked=1%s\n",
                mname.c_str(), e.max_ctx, e.n_slots, e.mtp ? 1 : 0, vision ? " vision=on vision_lend=0" : "");
    std::printf("READY %d stop\n", e.max_ctx);
    std::fflush(stdout);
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
            std::lock_guard<std::mutex> lk(qm);
            lines.push_back(l);
            qcv.notify_one();
        }
        std::lock_guard<std::mutex> lk(qm);
        eof = true;
        qcv.notify_one();
    });
    reader.detach();
    // what the caches hold, position by position.  The DeltaProduct's state cannot go back: a prompt that is not this
    // plus more tokens starts over from position 0.
    std::vector<int> ctx_ids;
    std::mt19937_64 rng(12345);
    for (;;) {
        std::string line;
        {
            std::unique_lock<std::mutex> lk(qm);
            qcv.wait(lk, [&] { return eof || !lines.empty(); });
            if (lines.empty()) break;
            line = lines.front();
            lines.pop_front();
        }
        std::stringstream ss(line);
        std::string cmd;
        ss >> cmd;
        if (cmd == "QUIT") break;
        if (cmd == "WRAP") continue;   // (the server stopping: one request at a time, it ends on its own)
        if (cmd == "VLEND") { std::printf("VLENT 0\n"); std::fflush(stdout); continue; }
        if (cmd == "VRECLAIM") { std::printf("VRECLAIMED\n"); std::fflush(stdout); continue; }
        if (cmd == "PPL") {
            long skip = 0;
            std::string ids_s;
            ss >> skip >> ids_s;
            const std::vector<int> ids = parse_ids(ids_s);
            if (ids.size() < 2 || (int) ids.size() > e.max_ctx || skip < 0 || skip >= (long) ids.size() - 1) {
                std::printf("ERR PPL needs SKIP and at least SKIP + 2 ids, the engine holding %d\n", e.max_ctx);
                std::fflush(stdout);
                continue;
            }
            e.reset();
            ctx_ids.clear();
            double nll = 0;
            long hits = 0, scored = 0;
            for (size_t p = 0; p + 1 < ids.size(); ++p) {
                const bool score = (long) p >= skip;
                e.step(ids[p], (int) p, score);
                if (!score) continue;
                const std::vector<float>& lr = e.h_logits;
                const float mx = *std::max_element(lr.begin(), lr.end());
                double z = 0;
                for (float v : lr) z += std::exp((double) v - mx);
                nll += std::log(z) - ((double) lr[ids[p + 1]] - mx);
                hits += argmax(lr) == ids[p + 1];
                ++scored;
            }
            e.reset();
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
        long think_budget = 0, think_end = -1;
        for (size_t i = 0; i + 1 < rest.size(); ++i) {
            const size_t eq = rest[i].find('=');
            if (eq == std::string::npos) continue;
            const std::string kk = rest[i].substr(0, eq), v = rest[i].substr(eq + 1);
            if (kk == "temperature") temp = std::strtof(v.c_str(), nullptr);
            else if (kk == "top_p") top_p = std::strtof(v.c_str(), nullptr);
            else if (kk == "top_k") top_k = std::atoi(v.c_str());
            else if (kk == "min_p") min_p = std::strtof(v.c_str(), nullptr);
            else if (kk == "seed") rng.seed((uint64_t) std::strtoull(v.c_str(), nullptr, 10));
            else if (kk == "penalty_repeat") pen_rep = std::strtof(v.c_str(), nullptr);
            else if (kk == "penalty_freq") pen_freq = std::strtof(v.c_str(), nullptr);
            else if (kk == "penalty_present") pen_pres = std::strtof(v.c_str(), nullptr);
            else if (kk == "penalty_last_n") pen_n = std::atoi(v.c_str());
            else if (kk == "think_budget") think_budget = std::max(0L, std::atol(v.c_str()));
            else if (kk == "think_end") think_end = std::atol(v.c_str());
        }
        long think_left = think_budget > 0 && think_end >= 0 ? think_budget : 0;
        bool force_end = false;
        std::vector<int> ids = parse_ids(rest.back());
        if (ids.empty() || (int) ids.size() + max_new > e.max_ctx) {
            std::printf("ERR context: %zu + %d tokens, the engine holds %d\n", ids.size(), max_new, e.max_ctx);
            std::fflush(stdout);
            continue;
        }
        // the pictures: each record's rows to its run of [IMG] tokens.  keys: the ids, a picture's positions as a tag
        // of their own (a hash of its rows and the index in it, negative), so a context, a checkpoint or a prefix with
        // another picture of the same size isn't taken for this one
        std::vector<float> img_rows;
        std::vector<int> keys = ids;
        e.pos_row.clear();
        if (geni) {
            std::string err;
            std::vector<std::pair<size_t, int>> recs;   // (offset in img_rows, rows)
            if (rest.size() < 2) err = "GENI without an embeddings file";
            if (err.empty()) {
                std::ifstream f(rest[rest.size() - 2], std::ios::binary);
                if (!f) err = "cannot read " + rest[rest.size() - 2];
                int32_t hdr[5];
                while (err.empty() && f.read((char*) hdr, sizeof hdr)) {
                    if (hdr[0] != 0x31455653 || hdr[1] <= 0 || hdr[4] != e.E) {
                        err = "not a picture's embeddings for this model (width " + std::to_string(hdr[4]) + ")";
                        break;
                    }
                    const size_t off = img_rows.size();
                    img_rows.resize(off + (size_t) hdr[1] * e.E);
                    if (!f.read((char*) (img_rows.data() + off), (std::streamsize) ((size_t) hdr[1] * e.E * 4)))
                        err = "a short embeddings file";
                    recs.push_back({off, hdr[1]});
                }
            }
            size_t k = 0;
            if (err.empty()) e.pos_row.assign(ids.size(), nullptr);
            for (size_t i = 0; err.empty() && i < ids.size(); ++i) {
                if (ids[i] != img_pad || (i > 0 && ids[i - 1] == img_pad)) continue;
                size_t j = i;
                while (j + 1 < ids.size() && ids[j + 1] == img_pad) ++j;
                if (k >= recs.size()) { err = "more pictures in the prompt than in the embeddings file"; break; }
                if ((int) (j - i + 1) != recs[k].second) {
                    err = "picture " + std::to_string(k + 1) + ": " + std::to_string(j - i + 1) + " [IMG] tokens for " +
                          std::to_string(recs[k].second) + " rows";
                    break;
                }
                uint64_t hsh = 1469598103934665603ull;   // (FNV-1a over the picture's rows)
                const uint8_t* b = (const uint8_t*) (img_rows.data() + recs[k].first);
                for (size_t x = 0; x < (size_t) recs[k].second * e.E * 4; ++x) hsh = (hsh ^ b[x]) * 1099511628211ull;
                for (size_t x = i; x <= j; ++x) {
                    e.pos_row[x] = img_rows.data() + recs[k].first + (x - i) * e.E;
                    keys[x] = -1 - (int) ((hsh ^ (x - i + 1) * 0x9e3779b97f4a7c15ull) & 0x3fffffff);
                }
                ++k;
            }
            if (err.empty() && k != recs.size()) err = "fewer pictures in the prompt than in the embeddings file";
            if (!err.empty()) {
                e.pos_row.clear();
                std::printf("ERR %s\n", err.c_str());
                std::fflush(stdout);
                continue;
            }
        }
        // the conversation so far, when the prompt goes on from it; else from the start
        size_t from = 0, same = 0;
        while (same < ctx_ids.size() && same < keys.size() && ctx_ids[same] == keys[same]) ++same;
        if (!ctx_ids.empty() && ctx_ids.size() < ids.size() && same == ctx_ids.size())
            from = ctx_ids.size();
        if (from == 0 && !ctx_ids.empty()) {   // (it parts from the conversation: back to a checkpoint before that)
            from = (size_t) e.ckpt_restore((int) std::min(same, ids.size() - 1), keys.data(), keys.size());
            ctx_ids.resize(from);
        }
        // where this request parts from the last one after a long shared start, or else where its last user message
        // starts: a prefix checkpoint there, so the next chat with the same system prompt and tools goes on from it
        std::vector<size_t> splits;
        if (same >= from + (size_t) Engine::kPrefixLeast && same < ids.size()) splits.push_back(same);
        else if (e.user_token >= 0)
            for (size_t q = ids.size(); q-- > from + (size_t) Engine::kPrefixLeast;)
                if (ids[q] == e.user_token) { splits.push_back(q); break; }
        if (e.tools_token >= 0)   // (the next turn's prompt parts where this one's tools start)
            for (size_t q = ids.size(); q-- > from + (size_t) Engine::kPrefixLeast;)
                if (ids[q] == e.tools_token) { splits.push_back(q); break; }
        std::sort(splits.begin(), splits.end());
        splits.erase(std::unique(splits.begin(), splits.end()), splits.end());
        size_t si = 0;
        if (from == 0) {
            e.reset();
            ctx_ids.clear();
        }
        const double t0 = now_s();
        bool cancelled = false;
        const auto progress = [&](size_t p) {
            const double ms = (now_s() - t0) * 1e3;
            std::printf("PP %zu %zu %.0f %.1f %zu\n", p, ids.size(), ms, (p - from) / (ms / 1e3), from);
            std::fflush(stdout);
        };
        double t_said = t0;
        e.stop = &stop_flag;
        e.on_pass = [&](int p) {   // (a pass is seconds long)
            if (now_s() - t_said < 0.25) return;
            t_said = now_s();
            progress((size_t) p);
        };
        for (size_t p = from; p < ids.size();) {   // (in passes: read)
            if (stop_flag) { cancelled = true; break; }
            size_t T = std::min<size_t>((size_t) e.PMAX, ids.size() - p);
            while (si < splits.size() && splits[si] <= p) ++si;
            std::vector<Engine::Mark> marks;
            if (e.prompt_chunked && T > (size_t) Engine::GROUP_FROM)
                marks = e.ckpt_marks((int) p, (int) T, splits, keys.data());
            else if (si < splits.size() && splits[si] < p + T) T = splits[si] - p;   // (a batch ends at a split)
            e.more_batches = p + T < ids.size();
            if (!e.read(ids.data() + p, (int) T, (int) p, p + T == ids.size(), marks)) { cancelled = true; break; }
            ctx_ids.insert(ctx_ids.end(), keys.begin() + p, keys.begin() + p + T);
            p += T;
            if (si < splits.size() && p == splits[si]) e.ckpt_save_prefix(keys.data(), (int) p);
            e.ckpt_save((int) p);
            progress(p);
        }
        e.pos_row.clear();   // (img_rows ends with the request; generated positions are text)
        e.prompt_done((int) (ctx_ids.size() - from));
        const double t1 = now_s();
        if (cancelled) {
            ctx_ids.clear();
            e.reset();
            std::printf("DONE 0 %zu %.1f 0 cancel 0 0 0\n", ids.size(), (t1 - t0) * 1e3);
            std::fflush(stdout);
            continue;
        }
        int n_out = 0;
        const char* reason = "length";
        std::vector<int> recent(ids.end() - std::min<size_t>(ids.size(), (size_t) std::max(pen_n, 0)), ids.end());
        std::vector<float> lg(e.n_vocab);
        // the next token from a position's logits: penalties, temperature, top-k / min-p / top-p, the thinking budget
        auto sample = [&](const float* logits_in) {
            int t;
            const bool pens = pen_n != 0 && (pen_rep != 1.0f || pen_freq != 0.0f || pen_pres != 0.0f);
            if (temp <= 0.0f && !pens) {
                t = (int) (std::max_element(logits_in, logits_in + e.n_vocab) - logits_in);
            } else {
                lg.assign(logits_in, logits_in + e.n_vocab);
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
                    t = argmax(lg);
                } else {
                    const int K = 64;
                    std::vector<int> all(e.n_vocab);
                    for (int i = 0; i < e.n_vocab; ++i) all[i] = i;
                    std::partial_sort(all.begin(), all.begin() + K, all.end(), [&](int a, int b) { return lg[a] > lg[b]; });
                    const int kk = (top_k > 0 && top_k < K) ? top_k : K;
                    std::vector<double> pr(kk);
                    double z = 0;
                    for (int i = 0; i < kk; ++i) z += (pr[i] = std::exp(((double) lg[all[i]] - lg[all[0]]) / temp));
                    int keepn = kk;
                    if (min_p > 0)
                        for (int i = 0; i < kk; ++i)
                            if (pr[i] < min_p * pr[0]) { keepn = std::max(1, i); break; }
                    if (top_p < 1.0f) {
                        double c = 0;
                        for (int i = 0; i < keepn; ++i) {
                            c += pr[i] / z;
                            if (c >= top_p) { keepn = i + 1; break; }
                        }
                    }
                    double zk = 0;
                    for (int i = 0; i < keepn; ++i) zk += pr[i];
                    double r = std::uniform_real_distribution<double>(0.0, zk)(rng);
                    t = all[keepn - 1];
                    for (int i = 0; i < keepn; ++i)
                        if ((r -= pr[i]) <= 0) { t = all[i]; break; }
                }
            }
            if (force_end) {
                t = (int) think_end;
                force_end = false;
            } else if (think_left > 0) {
                if (t == (int) think_end) think_left = 0;
                else if (--think_left == 0) force_end = true;
            }
            if (pen_n != 0) {
                recent.push_back(t);
                if (pen_n > 0 && (int) recent.size() > pen_n) recent.erase(recent.begin());
            }
            return t;
        };
        auto emit = [&](int t) {
            std::printf("T %d\n", t);
            std::fflush(stdout);
            ++n_out;
        };
        const long acc0 = e.mtp_accepted, off0 = e.mtp_drafted;
        if (e.mtp && max_new > 0) {
            // (with the MTP head: each step emits the guesses the sampler agrees with and one token more)
            int a = sample(e.h_logits.data());
            emit(a);
            bool fed_extra = false;   // (the trunk ran tokens not emitted: the conversation can't go on from it)
            while (true) {
                if (is_eos(a)) { reason = "stop"; break; }
                if (n_out >= max_new) break;
                if (stop_flag) { reason = "cancel"; break; }
                const int P = (int) ctx_ids.size();
                if (P + e.mtp_draft + 1 > e.max_ctx) { reason = "length"; break; }
                const std::vector<int> out = e.mtp_round(a, P, sample);
                ctx_ids.push_back(a);
                ctx_ids.insert(ctx_ids.end(), out.begin(), out.end() - 1);
                bool end = false;
                for (size_t i = 0; i < out.size(); ++i) {
                    emit(out[i]);
                    if (is_eos(out[i])) { reason = "stop"; end = true; }
                    else if (n_out >= max_new) end = true;
                    if (end) { fed_extra = i + 1 < out.size() - 1; break; }   // (out's last was never run)
                }
                if (end) {
                    if (fed_extra) { ctx_ids.clear(); e.reset(); }
                    break;
                }
                a = out.back();
            }
        } else {
            for (; n_out < max_new;) {
                if (stop_flag) { reason = "cancel"; break; }
                const int t = sample(e.h_logits.data());
                emit(t);
                if (is_eos(t)) { reason = "stop"; break; }
                if (n_out < max_new) {
                    if ((int) ctx_ids.size() >= e.max_ctx) { reason = "length"; break; }
                    e.step(t, (int) ctx_ids.size(), true);
                    ctx_ids.push_back(t);
                    if (ctx_ids.size() % (size_t) e.ckpt_every == 0) e.ckpt_save((int) ctx_ids.size());
                }
            }
        }
        const double t2 = now_s();
        e.report();
        std::printf("DONE %d %zu %.1f %.1f %s %ld %ld 0\n", n_out, ids.size(), (t1 - t0) * 1e3, (t2 - t1) * 1e3, reason,
                    e.mtp_accepted - acc0, e.mtp_drafted - off0);
        std::fflush(stdout);
    }
    std::fflush(stdout);
    std::_Exit(0);
}
