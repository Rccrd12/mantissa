// src/blocks/mamba2.cu - the Mamba-2 mixer as a building block (include/strata/blocks/mamba2.hpp).
#include "strata/blocks/mamba2.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>

namespace strata::blocks {

namespace {

constexpr int kWarps = 8;           // a block of the scan: this many of a head's values, a warp each
constexpr int kMaxState = 256;      // the widest d_state

// a layer's widths, as the kernels need them
struct Dims {
    int inner, state, heads, groups, conv;
    int head() const { return inner / heads; }
    __host__ __device__ int mixed() const { return inner + 2 * groups * state; }   // x | B | C, what the convolution takes
    __host__ __device__ int row() const { return mixed() + heads; }                // ... | dt: a history row
    __host__ __device__ int proj() const { return inner + row(); }                 // z | ... : the projection's
    __host__ __device__ int step() const { return mixed() + 2 * heads; }           // the scan's row: ... | dt | decay
};

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float silu(float v) { return v / (1.0f + expf(-v)); }

// The pass's tokens after the history's: value c of row i, of which the first `old` are the history's.
__device__ __forceinline__ float input(const float* hist, const float* proj, const Dims& d, int old, int i, int c) {
    return i < old ? hist[(size_t) i * d.row() + c] : proj[(size_t) (i - old) * d.proj() + d.inner + c];
}

// y = x * rsqrt(mean(x^2) + eps) * w, a row a block
__global__ void k_norm(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y, int n, float eps) {
    __shared__ float sums[8];
    const float* xr = x + (size_t) blockIdx.x * n;
    float s = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += xr[i] * xr[i];
    s = warp_sum(s);
    if ((threadIdx.x & 31) == 0) sums[threadIdx.x >> 5] = s;
    __syncthreads();
    s = 0.0f;
    for (int i = 0; i < (int) (blockDim.x >> 5); ++i) s += sums[i];
    const float r = rsqrtf(s / n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) y[(size_t) blockIdx.x * n + i] = xr[i] * r * w[i];
}

// The scan's rows, the replayed tokens' and the pass's (blockIdx.y): x, B, C convolved and through silu; dt through
// softplus, and the state's decay over it.
__global__ void k_inputs(const float* __restrict__ hist, const float* __restrict__ proj, Dims d, const float* __restrict__ conv,
                         const float* __restrict__ conv_b, const float* __restrict__ dt_b, const float* __restrict__ a,
                         float* __restrict__ rows, int T, int replay, const int* d_replay) {
    const int rep = d_replay ? *d_replay : replay, r = blockIdx.y, old = d.conv - 1 + rep;
    if (r >= rep + T) return;
    float* out = rows + (size_t) r * d.step();
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < d.row(); c += gridDim.x * blockDim.x) {
        if (c < d.mixed()) {
            float v = conv_b[c];
            for (int k = 0; k < d.conv; ++k) v += conv[(size_t) c * d.conv + k] * input(hist, proj, d, old, r + k, c);
            out[c] = silu(v);
        } else {
            const int h = c - d.mixed();
            const float v = input(hist, proj, d, old, r + d.conv - 1, c) + dt_b[h];
            const float dt = v > 20.0f ? v : log1pf(expf(v));
            out[c] = dt;
            out[c + d.heads] = expf(dt * a[h]);
        }
    }
}

// The state over the replayed tokens and the pass's: a warp one value j of head blockIdx.y, its d_state states spread
// over the lanes.  y [T][d_inner] for the pass's tokens; the state stored as it is kMambaKeep tokens before the end (with
// fewer than those since the state, it stays).
__global__ void k_scan(const float* __restrict__ rows, Dims d, const float* __restrict__ dv, float* __restrict__ ssm,
                       float* __restrict__ y, int T, int replay, const int* d_replay) {
    const int rep = d_replay ? *d_replay : replay, lane = threadIdx.x & 31, h = blockIdx.y;
    const int head = d.inner / d.heads, j = blockIdx.x * kWarps + (threadIdx.x >> 5), per = d.state / 32;
    if (j >= head) return;
    const int at = h * head + j, g = h / (d.heads / d.groups);
    float* mem = ssm + (size_t) at * d.state + lane;
    float st[kMaxState / 32];
    for (int i = 0; i < per; ++i) st[i] = mem[32 * i];
    const int n = rep + T, stop = n - kMambaKeep;
    for (int r = 0; r < n; ++r) {
        const float* row = rows + (size_t) r * d.step();
        const float *b = row + d.inner + g * d.state + lane, *c = b + d.groups * d.state;
        const float x = row[at], dt = row[d.mixed() + h], decay = row[d.mixed() + d.heads + h], xdt = x * dt;
        float sum = 0.0f;
        for (int i = 0; i < per; ++i) {
            st[i] = st[i] * decay + b[32 * i] * xdt;
            sum += st[i] * c[32 * i];
        }
        if (r + 1 == stop)
            for (int i = 0; i < per; ++i) mem[32 * i] = st[i];
        if (r < rep) continue;
        sum = warp_sum(sum);
        if (lane == 0) y[(size_t) (r - rep) * d.inner + at] = sum + dv[h] * x;
    }
}

// y = rms(y * silu(z)) * w over each group of a token's values, a block a group
__global__ void k_gate_norm(const float* __restrict__ proj, Dims d, const float* __restrict__ w, float* y, float eps) {
    __shared__ float sums[8];
    const int n = d.inner / d.groups;
    const size_t o = (size_t) blockIdx.x * n;
    const float* z = proj + (size_t) blockIdx.y * d.proj() + o;
    float* yr = y + (size_t) blockIdx.y * d.inner + o;
    float s = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = yr[i] * silu(z[i]);
        yr[i] = v;
        s += v * v;
    }
    s = warp_sum(s);
    if ((threadIdx.x & 31) == 0) sums[threadIdx.x >> 5] = s;
    __syncthreads();
    s = 0.0f;
    for (int i = 0; i < (int) (blockDim.x >> 5); ++i) s += sums[i];
    const float r = rsqrtf(s / n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) yr[i] *= r * w[o + i];
}

// The history after the pass: its last d_conv - 1 + mamba2_kept() rows.  A thread a column, from the oldest: a row moved
// down is read before it is written over.
__global__ void k_history(float* hist, const float* __restrict__ proj, Dims d, int T, int replay, const int* d_replay) {
    const int rep = d_replay ? *d_replay : replay, old = d.conv - 1 + rep, from = max(0, rep + T - kMambaKeep);
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < d.row(); c += gridDim.x * blockDim.x)
        for (int i = 0; from + i < old + T; ++i) hist[(size_t) i * d.row() + c] = input(hist, proj, d, old, from + i, c);
}

size_t align(size_t b) { return (b + 255) & ~(size_t) 255; }

bool fail(const char* what) {
    std::fprintf(stderr, "mamba2: %s\n", what);
    return false;
}

Dims dims_of(const core::AttnSpec& a) { return {a.d_inner, a.d_state, a.n_head, a.n_group, a.d_conv}; }

}  // namespace

std::size_t mamba2_ssm_bytes(const core::AttnSpec& a) { return (size_t) a.d_inner * a.d_state * 4; }
std::size_t mamba2_hist_bytes(const core::AttnSpec& a) {
    return (size_t) (a.d_conv - 1 + kMambaKeep) * dims_of(a).row() * 4;
}

std::size_t mamba2_scratch_bytes(const core::AttnSpec& a, int n_embd, int max_t) {
    const Dims d = dims_of(a);
    const size_t T = (size_t) max_t;
    return align(T * n_embd * 4) + align(T * d.proj() * 4) + align((T + kMambaKeep) * d.step() * 4) +
           align(T * d.inner * 4) + align(strata::kernels::native_q8_1_bytes(std::max(n_embd, d.inner), std::min(max_t, 8)));
}

bool mamba2_forward(const core::AttnSpec& a, int n_embd, float eps, const Mamba2Weights& w, Mamba2State& st,
                    const float* x, float* out, int T, int replay, void* scratch, Stream s,
                    const int* d_replay, const Product& product) {
    if (a.kind != core::AttnKind::Mamba2) return fail("not a Mamba-2 layer");
    const Dims d = dims_of(a);
    if (d.heads <= 0 || d.groups <= 0 || d.conv < 1 || d.inner % d.heads || d.heads % d.groups || d.inner % d.groups ||
        d.state <= 0 || d.state % 32 || d.state > kMaxState)
        return fail("heads, groups or widths out of range");
    if (w.in.n_in != n_embd || w.in.n_out != d.proj() || w.out.n_in != d.inner || w.out.n_out != n_embd)
        return fail("the projections do not match the layer's widths");
    if (T < 1 || replay < 0 || replay > kMambaKeep) return fail("a pass out of range");
    uint8_t* p = (uint8_t*) scratch;
    auto take = [&](size_t bytes) { uint8_t* r = p; p += align(bytes); return (float*) r; };
    float* h = take((size_t) T * n_embd * 4);
    float* proj = take((size_t) T * d.proj() * 4);
    float* rows = take((size_t) (T + kMambaKeep) * d.step() * 4);
    float* y = take((size_t) T * d.inner * 4);
    void* q8 = p;
    auto mul = [&](const Linear& l, const float* in, float* to) {
        return (product && product(l, in, to, T)) || linear(l, in, to, T, q8, s);
    };
    const int most = d_replay ? kMambaKeep : replay;   // (a graph's launches: for any count it may read)
    const unsigned cols = (unsigned) (d.row() + 255) / 256;
    k_norm<<<T, 256, 0, s>>>(x, w.attn_norm, h, n_embd, eps);
    if (!mul(w.in, h, proj)) return false;
    k_inputs<<<dim3(cols, most + T), 256, 0, s>>>(st.hist, proj, d, w.conv, w.conv_b, w.dt_b, w.a, rows, T, replay, d_replay);
    k_scan<<<dim3((d.head() + kWarps - 1) / kWarps, d.heads), 32 * kWarps, 0, s>>>(rows, d, w.d, st.ssm, y, T, replay,
                                                                                 d_replay);
    k_history<<<cols, 256, 0, s>>>(st.hist, proj, d, T, replay, d_replay);
    k_gate_norm<<<dim3(d.groups, T), 256, 0, s>>>(proj, d, w.norm, y, eps);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) return fail(cudaGetErrorString(e));
    return mul(w.out, y, out);
}

}  // namespace strata::blocks
