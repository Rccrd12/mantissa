// src/blocks/attn_blocks.cu - GQA and MLA attention layers as building blocks (include/strata/blocks/attn_blocks.hpp).
//
// Written for clarity first: a warp a projection row, a block a (head, token) for the attention with an online
// softmax per warp merged at the end, FP32 sums, FP16 caches.  The engines' own fused kernels (src/gemma4, src/core)
// are faster for their one model; these run any layer a ModelSpec describes and are the reference an optimised kernel
// for a new model is checked against.
#include "strata/blocks/attn_blocks.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/kernels/q8_1.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

#include "head_products.cuh"

namespace strata::blocks {

namespace {

constexpr int kMaxHead = 576;        // the widest key a block takes (MLA: 512 latent + 64 rope)
constexpr int kAttnWarps = 8;      // (as the engines' own attention: with 4, Gemma 4's attention took 0.5 ms a token more)

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float load_w(const void* w, int type, size_t i) {
    return type == 1    ? __half2float(((const __half*) w)[i])
           : type == 30 ? __bfloat162float(((const __nv_bfloat16*) w)[i])
                        : ((const float*) w)[i];
}

// rsqrt(mean(x^2) + eps) of a row of n, every thread of the block gets it
__device__ __forceinline__ float row_rms(const float* __restrict__ xr, int n, float eps) {
    __shared__ float red[32];
    float s = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += xr[i] * xr[i];
    s = warp_sum(s);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x < 32) {
        float t = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.0f;
        t = warp_sum(t);
        if (threadIdx.x == 0) red[0] = t;
    }
    __syncthreads();
    return rsqrtf(red[0] / n + eps);
}

// y = x * rsqrt(mean(x^2) + eps) * w (w nullptr: 1), a row a block; in place allowed
__global__ void k_rms(const float* __restrict__ x, const float* __restrict__ w, float* y, int n, size_t x_stride,
                      size_t y_stride, float eps) { STRATA_PDL_ENTRY();
    const float* xr = x + blockIdx.x * x_stride;
    float* yr = y + blockIdx.x * y_stride;
    const float r = row_rms(xr, n, eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) yr[i] = xr[i] * r * (w ? w[i] : 1.0f);
}

// y[t][o] = W[o] . x[t]: a warp a row (8 a block), blockIdx.y the token
__global__ void k_linear(const void* __restrict__ W, int type, const float* __restrict__ x, float* __restrict__ y,
                         int n_in, int n_out) {
    const int o = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (o >= n_out) return;
    const float* xr = x + (size_t) blockIdx.y * n_in;
    float s = 0.0f;
    for (int i = lane; i < n_in; i += 32) s += load_w(W, type, (size_t) o * n_in + i) * xr[i];
    s = warp_sum(s);
    if (lane == 0) y[(size_t) blockIdx.y * n_out + o] = s;
}

// rope over dims [off, off + n_rot) of each of H heads of `head` floats, token blockIdx.y at pos0 + y; rows `stride`
// apart.  NEOX: pairs (i, i + n_rot/2); else (2i, 2i + 1).  theta_i = pos * base^(-2i / n_rot) / factor_i.
__global__ void k_rope(float* x, size_t stride, int H, int head, int off, int n_rot, int pos0, const int* dpos,
                       double base, const float* __restrict__ factors, int neox) { STRATA_PDL_ENTRY();
    float* xh = x + (size_t) blockIdx.y * stride + (size_t) blockIdx.x * head + off;
    const int pos = (dpos ? *dpos : pos0) + (int) blockIdx.y, half = n_rot / 2;
    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        double inv = pow(base, -2.0 * i / n_rot);
        if (factors) inv /= (double) factors[i];
        double sn, cs;
        sincos((double) pos * inv, &sn, &cs);
        const int a = neox ? i : 2 * i, b = neox ? i + half : 2 * i + 1;
        const float x0 = xh[a], x1 = xh[b];
        xh[a] = (float) (x0 * cs - x1 * sn);
        xh[b] = (float) (x0 * sn + x1 * cs);
    }
}

// rows [T][n] (stride src_stride) -> cache rows [slots][n] FP16 at slot (pos0 + t) % slots
__global__ void k_store(const float* __restrict__ src, size_t src_stride, __half* __restrict__ dst, int n, int pos0,
                        const int* dpos, int slots) { STRATA_PDL_ENTRY();
    const int t = blockIdx.y;
    const size_t slot = (size_t) (((dpos ? *dpos : pos0) + t) % slots);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        dst[slot * n + i] = __float2half(src[(size_t) t * src_stride + i]);
}

// Attention for query (head blockIdx.x, token blockIdx.y) at position pos0 + y over the cached positions
// [max(0, pos - window + 1) (window > 0), pos]: score = scale * (q . K[p][kh]) (+ q2 . K2[p] when K2: MLA's rope key,
// shared by the heads), soft-capped at `cap` when > 0; out = softmax-weighted sum of V[p][kh] (dv wide).  A sink
// logit per head (sinks) joins the softmax's denominator.  K [slots][Hk][dk], V [slots][Hk][dv] FP16.
__global__ void k_attn(const float* __restrict__ q, size_t q_stride, int H, int Hk, int dk,
                       const __half* __restrict__ K, const __half* __restrict__ V, int dv,
                       const float* __restrict__ q2, size_t q2_stride, int q2_head, const __half* __restrict__ K2, int dk2,
                       float* __restrict__ out, size_t out_stride, int pos0, const int* dpos, int window, int slots,
                       float scale, float cap, const float* __restrict__ sinks) { STRATA_PDL_ENTRY();
    extern __shared__ float sm[];
    float* qs = sm;                       // [dk + dk2]
    float* wm = qs + dk + dk2;            // [warps] max, [warps] sum
    float* wacc = wm + 2 * kAttnWarps;    // [warps][dv]
    const int h = blockIdx.x, t = blockIdx.y, kh = h / (H / Hk);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float* qr = q + (size_t) t * q_stride + (size_t) h * dk;
    for (int i = threadIdx.x; i < dk; i += blockDim.x) qs[i] = qr[i];
    if (q2) {
        const float* q2r = q2 + (size_t) t * q2_stride + (size_t) h * q2_head;   // (MLA: the head's rope part)
        for (int i = threadIdx.x; i < dk2; i += blockDim.x) qs[dk + i] = q2r[i];
    }
    __syncthreads();
    const int pos = (dpos ? *dpos : pos0) + t, lo = window > 0 ? max(0, pos - window + 1) : 0;
    constexpr int kAcc = (kMaxHead + 31) / 32;
    float acc[kAcc];
#pragma unroll
    for (int j = 0; j < kAcc; ++j) acc[j] = 0.0f;
    float m = -INFINITY, l = 0.0f;
    for (int p = lo + warp; p <= pos; p += kAttnWarps) {
        const size_t slot = (size_t) (p % slots);
        const __half* kr = K + (slot * Hk + kh) * dk;
        float s = 0.0f;
        for (int i = lane; i < dk; i += 32) s += qs[i] * __half2float(kr[i]);
        if (K2) {
            const __half* k2r = K2 + slot * dk2;
            for (int i = lane; i < dk2; i += 32) s += qs[dk + i] * __half2float(k2r[i]);
        }
        s = warp_sum(s) * scale;
        if (cap > 0.0f) s = cap * tanhf(s / cap);
        const float mn = fmaxf(m, s), c = __expf(m - mn), e = __expf(s - mn);
        l = l * c + e;
        const __half* vr = V + (slot * Hk + kh) * dv;
#pragma unroll
        for (int j = 0; j < kAcc; ++j) {
            const int i = lane + 32 * j;
            if (i < dv) acc[j] = acc[j] * c + e * __half2float(vr[i]);
        }
        m = mn;
    }
    if (lane == 0) { wm[warp] = m; wm[kAttnWarps + warp] = l; }
#pragma unroll
    for (int j = 0; j < kAcc; ++j) {
        const int i = lane + 32 * j;
        if (i < dv) wacc[warp * dv + i] = acc[j];
    }
    __syncthreads();
    float M = sinks ? sinks[h] : -INFINITY;
    for (int w = 0; w < kAttnWarps; ++w) M = fmaxf(M, wm[w]);
    float L = sinks ? __expf(sinks[h] - M) : 0.0f;
    for (int w = 0; w < kAttnWarps; ++w) L += wm[kAttnWarps + w] * (wm[w] == -INFINITY ? 0.0f : __expf(wm[w] - M));
    float* o = out + (size_t) t * out_stride + (size_t) h * dv;
    for (int i = threadIdx.x; i < dv; i += blockDim.x) {
        float v = 0.0f;
        for (int w = 0; w < kAttnWarps; ++w)
            if (wm[w] != -INFINITY) v += wacc[w * dv + i] * __expf(wm[w] - M);
        o[i] = L > 0.0f ? v / L : 0.0f;
    }
}

// k_rope's angles for T tokens, once for a pass's layers: tab[t * n_rot / 2 + i] = (cos, sin), the same doubles
__global__ void k_angles(double2* __restrict__ tab, int n_rot, int pos0, const int* dpos, double base,
                         const float* __restrict__ factors) { STRATA_PDL_ENTRY();
    const int half = n_rot / 2, t = blockIdx.x, pos = (dpos ? *dpos : pos0) + t;
    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        double inv = pow(base, -2.0 * i / n_rot);
        if (factors) inv /= (double) factors[i];
        double sn, cs;
        sincos((double) pos * inv, &sn, &cs);
        tab[(size_t) t * half + i] = make_double2(cs, sn);
    }
}

// An MLA layer after its first products, in one launch where there were five; the same expressions, the same bits.
// Block (0, t): the query's low rank normed in place (k_rms).  Block (1, t): the KV row's latent part normed and its rope
// key turned (k_rms, k_rope with k_angles' table), both into the cache (k_store).  nq 0: only the KV row.  qa8: null, or the
// query's Q8_1 copy (q8_1.cuh), for W_qb
__global__ void k_mla_rows(float* __restrict__ qa, const float* __restrict__ w_qa, int nq, const float* __restrict__ kva,
                           const float* __restrict__ w_kva, int R, int rope, float eps, const double2* __restrict__ tab, int neox,
                           __half* __restrict__ latent, __half* __restrict__ key, int pos0, const int* dpos, int slots,
                           kernels::Q8_1Row* __restrict__ qa8) {
    STRATA_PDL_ENTRY();
    const int t = blockIdx.y;
    if (nq > 0 && blockIdx.x == 0) {
        float* x = qa + (size_t) t * nq;
        const float r = row_rms(x, nq, eps);
        for (int i = threadIdx.x; i < nq; i += blockDim.x) {
            const float v = x[i] * r * (w_qa ? w_qa[i] : 1.0f);
            x[i] = v;
            if (qa8) kernels::q8_1_put(v, qa8 + ((size_t) t * nq + i) / 32);
        }
        return;
    }
    const float* x = kva + (size_t) t * (R + rope);
    const float r = row_rms(x, R, eps);
    const size_t slot = (size_t) (((dpos ? *dpos : pos0) + t) % slots);
    for (int i = threadIdx.x; i < R; i += blockDim.x) latent[slot * R + i] = __float2half(x[i] * r * (w_kva ? w_kva[i] : 1.0f));
    const float* xk = x + R;
    const int half = rope / 2;
    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        const double cs = tab[(size_t) t * half + i].x, sn = tab[(size_t) t * half + i].y;
        const int a = neox ? i : 2 * i, b = neox ? i + half : 2 * i + 1;
        const float x0 = xk[a], x1 = xk[b];
        key[slot * rope + a] = __float2half((float) (x0 * cs - x1 * sn));
        key[slot * rope + b] = __float2half((float) (x0 * sn + x1 * cs));
    }
}

// MLA's absorbed query: qlat[t][h][r] = sum_i Wkb[h][r][i] * q[t][h][i] (i < nope), a warp a row r.  With tab
// (k_angles) the last z block turns the head's rope part in place, q[t][h][nope ..], as k_rope does
__global__ void k_absorb(float* q, size_t q_stride, int head_k, const void* __restrict__ kb,
                         int kb_type, int R, int nope, float* __restrict__ qlat, int H, const double2* __restrict__ tab,
                         int neox) { STRATA_PDL_ENTRY();
    const int h = blockIdx.x, t = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nz = gridDim.z - (tab ? 1 : 0);
    if ((int) blockIdx.z == nz) {
        float* xh = q + (size_t) t * q_stride + (size_t) h * head_k + nope;
        const int half = (head_k - nope) / 2;
        for (int i = threadIdx.x; i < half; i += blockDim.x) {
            const double cs = tab[(size_t) t * half + i].x, sn = tab[(size_t) t * half + i].y;
            const int a = neox ? i : 2 * i, b = neox ? i + half : 2 * i + 1;
            const float x0 = xh[a], x1 = xh[b];
            xh[a] = (float) (x0 * cs - x1 * sn);
            xh[b] = (float) (x0 * sn + x1 * cs);
        }
        return;
    }
    const float* qh = q + (size_t) t * q_stride + (size_t) h * head_k;
    float* o = qlat + ((size_t) t * H + h) * R;
    for (int r = blockIdx.z * 8 + warp; r < R; r += nz * 8) {
        float s = 0.0f;
        for (int i = lane; i < nope; i += 32) s += load_w(kb, kb_type, ((size_t) h * R + r) * nope + i) * qh[i];
        s = warp_sum(s);
        if (lane == 0) o[r] = s;
    }
}

// MLA's value: att[t][h][j] = sum_r Wvb[h][j][r] * olat[t][h][r], a warp a row j
__global__ void k_unabsorb(const float* __restrict__ olat, const void* __restrict__ vb, int vb_type, int R, int dv,
                           float* __restrict__ att, int H) { STRATA_PDL_ENTRY();
    const int h = blockIdx.x, t = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float* ol = olat + ((size_t) t * H + h) * R;
    for (int j = blockIdx.z * 8 + warp; j < dv; j += gridDim.z * 8) {
        float s = 0.0f;
        for (int r = lane; r < R; r += 32) s += load_w(vb, vb_type, ((size_t) h * dv + j) * R + r) * ol[r];
        s = warp_sum(s);
        if (lane == 0) att[((size_t) t * H + h) * dv + j] = s;
    }
}

size_t align(size_t b) { return (b + 255) & ~(size_t) 255; }

bool fail(const char* what) {
    std::fprintf(stderr, "attn_blocks: %s\n", what);
    return false;
}

bool launched(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) return true;
    std::fprintf(stderr, "attn_blocks %s: %s\n", what, cudaGetErrorString(e));
    return false;
}

void attn_launch(const float* q, size_t q_stride, int H, int Hk, int dk, const __half* K, const __half* V, int dv,
                 const float* q2, size_t q2_stride, int q2_head, const __half* K2, int dk2, float* out, size_t out_stride, int T,
                 int pos0, const int* dpos, int window, int slots, float scale, float cap, const float* sinks,
                 cudaStream_t s) {
    const size_t sm = (size_t) (dk + dk2 + 2 * kAttnWarps + kAttnWarps * dv) * sizeof(float);
    strata::kernels::pdl::launch(k_attn, dim3(H, T), dim3(32 * kAttnWarps), sm, s, q, q_stride, H, Hk, dk, K, V, dv, q2, q2_stride, q2_head, K2, dk2, out,
                                                   out_stride, pos0, dpos, window, slots, scale, cap, sinks);
}

// y [T][H][rows] = W [H][rows][cols] x [T][H][cols] on packed Q8_0 (head_products.cuh); turn: x's rope part, turned with tab
struct ByHead {
    const float* x;
    size_t x_tok, x_head;
    const void* w;
    int rows, cols;
    float* y;
    float* turn = nullptr;
    int rope = 0;
    const double2* tab = nullptr;
    bool neox = false;
};
template <int NT, int PW>
void by_head_as(const ByHead& b, int H, int T, Stream s) {
    const dim3 grid(H * ((b.rows + heads::kRows - 1) / heads::kRows) + (b.turn ? H : 0), (T + NT - 1) / NT);
    strata::kernels::pdl::launch(heads::k_by_head<NT, PW>, grid, dim3(256), 0, s, b.x, b.x_tok, b.x_head, static_cast<const uint8_t*>(b.w),
                                 b.rows, b.cols, b.y, (size_t) H * b.rows, (size_t) b.rows, H, T, b.turn, b.rope, b.tab, b.neox ? 1 : 0);
}
template <int NT>
void by_head_of(const ByHead& b, int H, int T, Stream s) {
    if (b.cols <= 128) by_head_as<NT, 8>(b, H, T, s);
    else if (b.cols <= 256) by_head_as<NT, 16>(b, H, T, s);
    else by_head_as<NT, 32>(b, H, T, s);
}
void by_head(const ByHead& b, int H, int T, Stream s) {
    switch (std::min(T, heads::kTokens)) {
    case 1: return by_head_of<1>(b, H, T, s);
    case 2: return by_head_of<2>(b, H, T, s);
    case 3: return by_head_of<3>(b, H, T, s);
    default: return by_head_of<heads::kTokens>(b, H, T, s);
    }
}

}  // namespace

bool head_q8_ok(int cols) { return heads::packs(cols); }
std::size_t head_q8_bytes(std::size_t n) { return heads::packed_bytes(n); }
void head_q8_pack(const std::uint8_t* q8_0, std::size_t n, std::uint8_t* out) { heads::pack(q8_0, n, out); }
void head_q8_f16(const void* packed, std::size_t n, void* f16, Stream s) {
    heads::k_unpack<<<(unsigned) std::clamp<std::size_t>((n / 16 + 255) / 256, 1, 512), 256, 0, s>>>(static_cast<const uint8_t*>(packed), n,
                                                                                                    static_cast<__half*>(f16));
}

void mla_angles(const core::AttnSpec& a, void* angles, int T, int pos0, const int* d_pos, Stream s) {
    strata::kernels::pdl::launch(k_angles, dim3(T), dim3(64), 0, s, static_cast<double2*>(angles), a.head_rope, pos0, d_pos, a.rope.base,
                                 (const float*) nullptr);
}

// given: q8 is x's Q8_1 copy already
static bool linear_of(const Linear& l, const float* x, float* y, int T, void* q8, Stream s, bool given) {
    if (!l.w || l.n_in <= 0 || l.n_out <= 0) return fail("a linear layer without weights");
    if (l.type == 0 || l.type == 1 || l.type == 30) {
        k_linear<<<dim3((l.n_out + 7) / 8, T), 256, 0, s>>>(l.w, l.type, x, y, l.n_in, l.n_out);
        return launched("linear");
    }
    if (!strata::kernels::native_mmvq_supported(l.type)) return fail("a weight type native_mmvq has no kernel for");
    if (l.n_in % 32) return fail("a quantized linear layer's width is not a multiple of 32");
    for (int t0 = 0; t0 < T; t0 += 8) {   // (native_mmvq takes up to 8 columns a call)
        const int n = std::min(8, T - t0);
        if (!given) strata::kernels::native_quantize_q8_1(x + (size_t) t0 * l.n_in, q8, l.n_in, n, s);
        strata::kernels::native_mmvq(l.type, l.w, q8, y + (size_t) t0 * l.n_out, l.n_in, l.n_out, n, s);
    }
    return launched("linear (native_mmvq)");
}
bool linear(const Linear& l, const float* x, float* y, int T, void* q8, Stream s) { return linear_of(l, x, y, T, q8, s, false); }

// linear() for up to three layers on the same x: its int8 copy made once (x8: it is made), and those of one type in one launch
struct LinearOut { const Linear* l; float* y; };
static bool linears(std::initializer_list<LinearOut> to, const float* x, int T, void* q8, Stream s, const void* x8 = nullptr) {
    const LinearOut* o = to.begin();
    const int n = (int) to.size();
    bool same = T <= 8 && n <= 3;
    for (int i = 0; i < n; ++i)
        same = same && o[i].l->w && o[i].l->type == o[0].l->type && o[i].l->n_in == o[0].l->n_in;
    if (same && strata::kernels::native_mmvq_joins(o[0].l->type, o[0].l->n_in)) {
        strata::kernels::MmvqPart part[3];
        for (int i = 0; i < n; ++i) part[i] = {o[i].l->w, o[i].y, o[i].l->n_out};
        if (!x8) strata::kernels::native_quantize_q8_1(x, q8, o[0].l->n_in, T, s);
        return strata::kernels::native_mmvq_join(o[0].l->type, part, n, x8 ? x8 : q8, o[0].l->n_in, T, s) &&
               launched("linears (native_mmvq_join)");
    }
    for (int i = 0; i < n; ++i)
        if (!linear_of(*o[i].l, x, o[i].y, T, x8 ? const_cast<void*>(x8) : q8, s, x8 != nullptr)) return false;
    return true;
}

std::size_t gqa_scratch_bytes(const core::AttnSpec& a, int n_embd, int max_t) {
    const size_t T = (size_t) max_t, qd = (size_t) a.n_head * a.head_k, kd = (size_t) a.n_head_kv * a.head_k,
                 vd = (size_t) a.n_head_kv * a.head_v, od = (size_t) a.n_head * a.head_v;
    const int widest = std::max<int>({n_embd, (int) od});
    return align(T * n_embd * 4) + align(T * qd * 4) + align(T * kd * 4) + align(T * vd * 4) + align(T * od * 4) +
           align(strata::kernels::native_q8_1_bytes(((widest + 255) / 256) * 256, std::min(max_t, 8)));
}

bool gqa_forward(const core::AttnSpec& a, int n_embd, float eps, float attn_softcap, const GqaWeights& w, GqaCache& c,
                 const float* x, float* out, int T, int pos0, void* scratch, Stream s, const int* d_pos) {
    if (a.kind != core::AttnKind::Full && a.kind != core::AttnKind::Sliding) return fail("gqa_forward: not a GQA layer");
    const int H = a.n_head, Hk = a.n_head_kv, D = a.head_k, Dv = a.v_is_k ? a.head_k : a.head_v;
    if (H <= 0 || Hk <= 0 || H % Hk || D <= 0 || D > kMaxHead || Dv > kMaxHead || a.rope.n_rot > D || a.rope.n_rot % 2)
        return fail("gqa_forward: heads or widths out of range");
    const int window = a.kind == core::AttnKind::Sliding ? a.window : 0;
    // every position a query of this pass sees must still be in the ring when it runs (the pass writes its T first):
    // a ring that never wraps (pos0 + T slots: a context no longer than the window) or one window + T - 1 long
    if (c.slots < pos0 + T && (window <= 0 || c.slots < window + T - 1)) return fail("gqa_forward: the cache is too short");
    uint8_t* p = (uint8_t*) scratch;
    auto take = [&](size_t bytes) { uint8_t* r = p; p += align(bytes); return r; };
    float* h = (float*) take((size_t) T * n_embd * 4);
    float* q = (float*) take((size_t) T * H * D * 4);
    float* k = (float*) take((size_t) T * Hk * D * 4);
    float* v = (float*) take((size_t) T * Hk * Dv * 4);
    float* att = (float*) take((size_t) T * H * Dv * 4);
    void* q8 = p;
    if (w.attn_norm) strata::kernels::pdl::launch(k_rms, dim3(T), dim3(256), 0, s, x, w.attn_norm, h, n_embd, n_embd, n_embd, eps);
    const float* hin = w.attn_norm ? h : x;
    if (!(a.v_is_k ? linears({{&w.q, q}, {&w.k, k}}, hin, T, q8, s) : linears({{&w.q, q}, {&w.k, k}, {&w.v, v}}, hin, T, q8, s))) return false;
    if (a.v_is_k) cudaMemcpyAsync(v, k, (size_t) T * Hk * D * 4, cudaMemcpyDeviceToDevice, s);   // (before K's norm)
    if (a.q_norm) strata::kernels::pdl::launch(k_rms, dim3(T * H), dim3(128), 0, s, q, w.q_norm, q, D, D, D, eps);
    if (a.k_norm) strata::kernels::pdl::launch(k_rms, dim3(T * Hk), dim3(128), 0, s, k, w.k_norm, k, D, D, D, eps);
    if (a.v_norm) strata::kernels::pdl::launch(k_rms, dim3(T * Hk), dim3(128), 0, s, v, nullptr, v, Dv, Dv, Dv, eps);
    if (a.rope.n_rot > 0) {
        const float* f = a.rope.freq_factors ? w.rope_freqs : nullptr;
        strata::kernels::pdl::launch(k_rope, dim3(H, T), dim3(128), 0, s, q, (size_t) H * D, H, D, 0, a.rope.n_rot, pos0, d_pos, a.rope.base, f, a.rope.neox);
        strata::kernels::pdl::launch(k_rope, dim3(Hk, T), dim3(128), 0, s, k, (size_t) Hk * D, Hk, D, 0, a.rope.n_rot, pos0, d_pos, a.rope.base, f, a.rope.neox);
    }
    strata::kernels::pdl::launch(k_store, dim3(std::max(1, (Hk * D + 255) / 256), T), dim3(256), 0, s, k, (size_t) Hk * D, (__half*) c.k, Hk * D, pos0, d_pos, c.slots);
    strata::kernels::pdl::launch(k_store, dim3(std::max(1, (Hk * Dv + 255) / 256), T), dim3(256), 0, s, v, (size_t) Hk * Dv, (__half*) c.v, Hk * Dv, pos0, d_pos, c.slots);
    const float scale = a.scale > 0 ? a.scale : 1.0f / std::sqrt((float) D);
    attn_launch(q, (size_t) H * D, H, Hk, D, (const __half*) c.k, (const __half*) c.v, Dv, nullptr, 0, 0, nullptr, 0, att,
                (size_t) H * Dv, T, pos0, d_pos, window, c.slots, scale, attn_softcap, a.sinks ? w.sinks : nullptr, s);
    if (!launched("gqa attention")) return false;
    return linear(w.o, att, out, T, q8, s);
}

std::size_t mla_scratch_bytes(const core::AttnSpec& a, int n_embd, int max_t) {
    const size_t T = (size_t) max_t, H = (size_t) a.n_head, R = (size_t) a.kv_lora_rank;
    const size_t qd = H * a.head_k, od = H * a.head_v;
    const int widest = std::max<int>({n_embd, (int) od, a.q_lora_rank});
    return align(T * n_embd * 4) + align(T * std::max(1, a.q_lora_rank) * 4) + align(T * qd * 4) +
           align(T * (R + a.head_rope) * 4) + 2 * align(T * H * R * 4) + align(T * od * 4) +
           align(strata::kernels::native_q8_1_bytes(((widest + 255) / 256) * 256, std::min(max_t, 8)));
}

bool mla_forward(const core::AttnSpec& a, int n_embd, float eps, const MlaWeights& w, MlaCache& c, const float* x,
                 float* out, int T, int pos0, void* scratch, Stream s, const int* d_pos, const MlaGiven* given,
                 const MlaAttention& attn, const MlaPass* pass) {
    if (a.kind != core::AttnKind::Mla) return fail("mla_forward: not an MLA layer");
    const int H = a.n_head, R = a.kv_lora_rank, rope = a.head_rope, Dk = a.head_k, Dv = a.head_v, nope = Dk - rope;
    if (H <= 0 || R <= 0 || rope <= 0 || rope % 2 || nope <= 0 || R + rope > kMaxHead || R > kMaxHead || Dv <= 0)
        return fail("mla_forward: heads or widths out of range");
    if (c.slots < pos0 + T) return fail("mla_forward: the cache is too short");
    uint8_t* p = (uint8_t*) scratch;
    auto take = [&](size_t bytes) { uint8_t* r = p; p += align(bytes); return r; };
    float* h = (float*) take((size_t) T * n_embd * 4);
    float* qa = (float*) take((size_t) T * std::max(1, a.q_lora_rank) * 4);
    float* q = (float*) take((size_t) T * H * Dk * 4);
    float* kva = (float*) take((size_t) T * (R + rope) * 4);
    float* qlat = (float*) take((size_t) T * H * R * 4);
    float* olat = (float*) take((size_t) T * H * R * 4);
    float* att = (float*) take((size_t) T * H * Dv * 4);
    void* q8 = p;
    const float* normed = pass && !given ? pass->normed : nullptr;
    const double2* tab = pass && !given ? static_cast<const double2*>(pass->angles) : nullptr;
    const void* normed8 = normed && T <= 8 ? pass->normed8 : nullptr;
    const int qb = a.q_lora_rank > 0 ? w.q_b.type : 0;   // (W_qb reads its input in Q8_1: k_mla_rows makes the copy)
    const bool qa8 = normed8 && tab && qb != 0 && qb != 1 && qb != 30 && kernels::q8_1_fits(a.q_lora_rank);
    if (w.attn_norm && !given && !normed) strata::kernels::pdl::launch(k_rms, dim3(T), dim3(256), 0, s, x, w.attn_norm, h, n_embd, n_embd, n_embd, eps);
    const float* hin = normed ? normed : w.attn_norm ? h : x;
    // (with a pass's angles: the norms, the KV row's rope and the cache's rows in one launch, q's rope beside its absorption)
    auto rows = [&] {
        if (tab)
            strata::kernels::pdl::launch(k_mla_rows, dim3(a.q_lora_rank > 0 ? 2 : 1, T), dim3(256), 0, s, qa, w.q_a_norm, std::max(0, a.q_lora_rank),
                                         kva, w.kv_a_norm, R, rope, eps, tab, a.rope.neox ? 1 : 0, (__half*) c.latent, (__half*) c.k_rope,
                                         pos0, d_pos, c.slots, qa8 ? static_cast<kernels::Q8_1Row*>(q8) : nullptr);
        return tab != nullptr;
    };
    // the query: its low-rank pair with the norm between, or one projection
    if (given) {
        cudaMemcpyAsync(q, given->q, (size_t) T * H * Dk * 4, cudaMemcpyDeviceToDevice, s);
        cudaMemcpyAsync(kva, given->kva, (size_t) T * (R + rope) * 4, cudaMemcpyDeviceToDevice, s);
    } else if (a.q_lora_rank > 0) {
        if (!linears({{&w.q_a, qa}, {&w.kv_a, kva}}, hin, T, q8, s, normed8)) return false;
        if (!rows()) strata::kernels::pdl::launch(k_rms, dim3(T), dim3(256), 0, s, qa, w.q_a_norm, qa, a.q_lora_rank, a.q_lora_rank, a.q_lora_rank, eps);
        if (!linear_of(w.q_b, qa, q, T, q8, s, qa8)) return false;
    } else {
        if (!linears({{&w.q, q}, {&w.kv_a, kva}}, hin, T, q8, s, normed8)) return false;
        rows();
    }
    if (!tab) {   // the KV: the latent row (normed) and the rope key, into the cache
        strata::kernels::pdl::launch(k_rms, dim3(T), dim3(256), 0, s, kva, w.kv_a_norm, kva, R, (size_t) (R + rope), (size_t) (R + rope), eps);
        strata::kernels::pdl::launch(k_rope, dim3(H, T), dim3(64), 0, s, q, (size_t) H * Dk, H, Dk, nope, rope, pos0, d_pos, a.rope.base, nullptr, a.rope.neox);
        strata::kernels::pdl::launch(k_rope, dim3(1, T), dim3(64), 0, s, kva, (size_t) (R + rope), 1, R + rope, R, rope, pos0, d_pos, a.rope.base, nullptr, a.rope.neox);
        strata::kernels::pdl::launch(k_store, dim3(std::max(1, (R + 255) / 256), T), dim3(256), 0, s, kva, (size_t) (R + rope), (__half*) c.latent, R, pos0, d_pos, c.slots);
        strata::kernels::pdl::launch(k_store, dim3(1, T), dim3(256), 0, s, kva + R, (size_t) (R + rope), (__half*) c.k_rope, rope, pos0, d_pos, c.slots);
    }
    // attention in the latent space: q_nope through W_kb, the rope part as it is; the latent rows are the values
    if (w.kb_type == 8)
        by_head({q, (size_t) H * Dk, (size_t) Dk, w.k_b, R, nope, qlat, tab ? q + nope : nullptr, rope, tab, a.rope.neox}, H, T, s);
    else
        strata::kernels::pdl::launch(k_absorb, dim3(H, T, std::max(1, R / 64) + (tab ? 1 : 0)), dim3(256), 0, s, q, (size_t) H * Dk, Dk, w.k_b, w.kb_type, R, nope, qlat, H,
                                     tab, a.rope.neox ? 1 : 0);
    const float scale = a.scale > 0 ? a.scale : 1.0f / std::sqrt((float) Dk);
    if (!attn || !attn(qlat, q + nope, olat, scale))
        attn_launch(qlat, (size_t) H * R, H, 1, R, (const __half*) c.latent, (const __half*) c.latent, R, q + nope,
                    (size_t) H * Dk, Dk, (const __half*) c.k_rope, rope, olat, (size_t) H * R, T, pos0, d_pos, 0, c.slots, scale,
                    0.0f, nullptr, s);
    if (!launched("mla attention")) return false;
    float* values = given ? given->values : att;
    if (w.vb_type == 8) by_head({olat, (size_t) H * R, (size_t) R, w.v_b, Dv, R, values}, H, T, s);
    else strata::kernels::pdl::launch(k_unabsorb, dim3(H, T, std::max(1, Dv / 64)), dim3(256), 0, s, olat, w.v_b, w.vb_type, R, Dv, values, H);
    if (!launched("mla values")) return false;
    if (given) return true;
    return linear(w.o, att, out, T, q8, s);
}

}  // namespace strata::blocks
