// prompt_kernels.cuh - what a prompt's batch runs in place of a generated token's kernels (nemochonk_main.cu): the
// recurrence, the attention over the indexer's positions, the indexer's scores and the routers, for many tokens a launch.
//
// A generated token spreads one token's work over the whole GPU.  With hundreds of tokens at hand each can stay on a few
// threads, and what then costs is the loads: k_attn_out_idx read 10 bytes for every multiply, k_mv_f32 the whole router
// from the L2 for every token.  These keep the values used again in registers (the recurrence's state, the queries, the
// weights' sums) and read the rest once for as many of them as fit.  Nsight on a prompt of 8K tokens, RTX 5070 Laptop:
// 7 of its 12 seconds of kernels were in the ones they replace.
//
// Every k_ kernel here can run on a CPU too: tests/nemochonk_prompt_kernels_test.cpp emulates a block's threads and holds
// them to plain loops, and the recurrence to the bits of the kernel it replaces.
#pragma once

namespace nemo {

// ---- the recurrence ----

// where vector element i of the DK goes for k_gdp_seq: each of the 4 threads of a state's column reads its own i = part,
// part + 4, .. (the order k_gdp sums them in) as whole float4s
__device__ __forceinline__ int gdp_place(int i, int dk) { return (i & 3) * (dk >> 2) + (i >> 2); }

// For T tokens of k_conv_silu_seq's output (mst floats a token, [q: H DK | k: R H DK | v: R H DV]): each head's q and k
// L2-normed in place, laid out for k_gdp_seq, and in place too alpha[h] -> the decay, beta_lin[r][h] -> its sigmoid.
// Block (row, t), 128 threads: row / H is q (0) or k's update (1 ..), row % H the head.  The same bits as k_gdp's
template <int DK, int R>
__global__ void __launch_bounds__(DK) k_gdp_prep(float* mixed, float* alpha, float* beta_lin, const float* __restrict__ dt_b,
                                                 const float* __restrict__ a, float decay_min, int H, size_t mst, size_t ast,
                                                 size_t bst) {
    static_assert(DK == 128, "k_gdp's sums, warp by warp");
    __shared__ float red[4], x[DK];
    const int u = blockIdx.x / H, h = blockIdx.x % H, tid = threadIdx.x, lane = tid & 31;
    const size_t t = blockIdx.y;
    float* row = mixed + t * mst + (size_t) blockIdx.x * DK;
    const float v = row[tid];
    float s = v * v;
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (lane == 0) red[tid >> 5] = s;
    x[tid] = v;
    __syncthreads();
    // (block_sum's order over a block of 256 threads, the last four warps' sums zeros)
    const float n = rsqrtf((red[0] + red[2]) + (red[1] + red[3]) + 1e-6f);
    row[gdp_place(tid, DK)] = x[tid] * n;
    if (tid != 0) return;
    if (u == 0) {
        float* al = alpha + t * ast + h;
        const float y = *al + dt_b[h];
        const float sp = y > 20.0f ? y : log1pf(expf(y));
        float g = sp * a[h];
        if (decay_min < 0.0f) g = fminf(fmaxf(g, decay_min), 0.0f);
        *al = expf(g);
    } else {
        float* b = beta_lin + t * bst + (size_t) (u - 1) * H + h;
        *b = 1.0f / (1.0f + expf(-*b));
    }
}

// k_gdp for T tokens in order, after k_gdp_prep: a block of 4 CB threads for every CB of a head's DV columns (block
// c H + h: head h's c-th), a thread holding DK / 4 values of one of the state's columns in registers from the first token to
// the last.  No barrier: a column's four threads trade their parts of a sum by shuffles, and no column reads another's.  The
// same bits as k_gdp's
//
// A token's steps read its rows one after another, each waiting for the one before: seven trips to the L2 or past it for
// every token.  So the threads read the rows of the token AHEAD after this one too, a sector each, and find them in the L1
template <int DK, int DV, int R, int CB>
__global__ void __launch_bounds__(4 * CB) k_gdp_seq(const float* __restrict__ mixed, const float* __restrict__ decay,
                                                    const float* __restrict__ beta, float* __restrict__ state,
                                                    float* __restrict__ out, int H, int T, size_t mst, size_t ast, size_t bst,
                                                    size_t ost) {
    constexpr int M = DK / 4;   // (a thread's part of a column)
    constexpr int AHEAD = 2, S8 = 8, KS = (1 + R) * DK / S8, SECTORS = KS + R * DV / S8 + 1 + R;   // (a sector: S8 floats)
    constexpr int PER = (SECTORS + 4 * CB - 1) / (4 * CB);   // (those a thread reads)
    const int h = blockIdx.x % H, tid = threadIdx.x, j = blockIdx.x / H * CB + (tid >> 2), part = tid & 3;
    const float* next[PER];
    size_t hop[PER];
#pragma unroll
    for (int p = 0; p < PER; ++p) {
        const int i = tid + p * 4 * CB;
        if (i < KS) next[p] = mixed + (size_t) (i / (DK / S8)) * H * DK + (size_t) h * DK + i % (DK / S8) * S8, hop[p] = mst;
        else if (const int v = i - KS; v < R * DV / S8)
            next[p] = mixed + (size_t) H * DK * (1 + R) + (size_t) (v / (DV / S8)) * H * DV + (size_t) h * DV + v % (DV / S8) * S8, hop[p] = mst;
        else if (const int b = i - KS - R * DV / S8; b < R) next[p] = beta + (size_t) b * H + h, hop[p] = bst;
        else next[p] = decay + h, hop[p] = ast;
        next[p] += AHEAD * hop[p];
    }
    float came[PER], seen = 0.0f;   // (what the token before asked for: by now it is here)
#pragma unroll
    for (int p = 0; p < PER; ++p) came[p] = 0.0f;
    float* sg = state + (size_t) h * DK * DV + (size_t) part * DV + j;
    float S[M];
#pragma unroll
    for (int m = 0; m < M; ++m) S[m] = sg[(size_t) m * 4 * DV];
    const float root = rsqrtf((float) DK);
    for (int t = 0; t < T; ++t, mixed += mst, decay += ast, beta += bst, out += ost) {
#pragma unroll
        for (int p = 0; p < PER; ++p) {
            seen += came[p];
            if (t + AHEAD < T) came[p] = *next[p];
            next[p] += hop[p];
        }
        const float dc = decay[h];
#pragma unroll
        for (int m = 0; m < M; ++m) S[m] *= dc;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float4* kp = (const float4*) (mixed + (size_t) (1 + r) * H * DK + (size_t) h * DK + part * M);
            float kr[M];
#pragma unroll
            for (int m = 0; m < M; m += 4) {
                const float4 f = kp[m >> 2];
                kr[m] = f.x; kr[m + 1] = f.y; kr[m + 2] = f.z; kr[m + 3] = f.w;
            }
            float d = 0.0f;
#pragma unroll
            for (int m = 0; m < M; ++m) d += S[m] * kr[m];
            d += __shfl_xor_sync(0xffffffffu, d, 1);
            d += __shfl_xor_sync(0xffffffffu, d, 2);
            const float delta = (mixed[(size_t) H * DK * (1 + R) + (size_t) r * H * DV + (size_t) h * DV + j] - d) *
                                beta[(size_t) r * H + h];
#pragma unroll
            for (int m = 0; m < M; ++m) S[m] += kr[m] * delta;
        }
        const float4* qp = (const float4*) (mixed + (size_t) h * DK + part * M);
        float o = 0.0f;
#pragma unroll
        for (int m = 0; m < M; m += 4) {
            const float4 f = qp[m >> 2];
            o += S[m] * f.x;
            o += S[m + 1] * f.y;
            o += S[m + 2] * f.z;
            o += S[m + 3] * f.w;
        }
        o += __shfl_xor_sync(0xffffffffu, o, 1);
        o += __shfl_xor_sync(0xffffffffu, o, 2);
        if (part == 0) out[(size_t) h * DV + j] = o * root;
    }
#pragma unroll
    for (int m = 0; m < M; ++m) sg[(size_t) m * 4 * DV] = S[m];
    if (H < 0) sg[0] = seen;   // (never: without a use the compiler drops the reads)
}

// ---- the routers ----

// a router's weight, and four of them: F32, or BF16 where the file's values fit it
__device__ __forceinline__ float router_w(const float* w, size_t i) { return w[i]; }
__device__ __forceinline__ float router_w(const uint16_t* w, size_t i) { return __uint_as_float((uint32_t) w[i] << 16); }
__device__ __forceinline__ float4 router_w4(const float* w) { return *(const float4*) w; }
__device__ __forceinline__ float4 router_w4(const uint16_t* w) {
    const uint2 u = *(const uint2*) w;
    return {__uint_as_float(u.x << 16), __uint_as_float(u.x & 0xffff0000u), __uint_as_float(u.y << 16), __uint_as_float(u.y & 0xffff0000u)};
}

// y [T][n_out] = x [T][N] W^T: block (r, t) has 64 rows of W from 64 r on and 64 tokens from 64 t on, side by side in the
// block's memory 64 columns at a time, and a thread the sums of four of the tokens with four of the rows.  The next
// columns are on their way while it adds these
template <int N, class V>
__global__ void __launch_bounds__(256) k_router_batch(const V* __restrict__ W, const float* __restrict__ x, float* __restrict__ y,
                                                      int n_out, int T) {
    constexpr int SIDE = 64, KC = 64;
    static_assert(N % KC == 0);
    __shared__ float4 xs[KC][SIDE / 4], ws[KC][SIDE / 4];
    const int tid = threadIdx.x, t0 = blockIdx.y * SIDE, r0 = blockIdx.x * SIDE, tg = tid & 15, rg = tid >> 4;
    float4 px[4], pw[4];
    const auto load = [&](int c) {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int i = tid + 256 * q, at = i >> 4, k = c + (i & 15) * 4;
            px[q] = t0 + at < T ? *(const float4*) (x + (size_t) (t0 + at) * N + k) : float4{0.0f, 0.0f, 0.0f, 0.0f};
            pw[q] = r0 + at < n_out ? router_w4(W + (size_t) (r0 + at) * N + k) : float4{0.0f, 0.0f, 0.0f, 0.0f};
        }
    };
    float4 acc[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[i] = float4{0.0f, 0.0f, 0.0f, 0.0f};
    load(0);
#pragma unroll 1
    for (int c = 0; c < N; c += KC) {
        __syncthreads();
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int i = tid + 256 * q, at = i >> 4, k = (i & 15) * 4;
            float *a = (float*) xs + (size_t) k * SIDE + at, *b = (float*) ws + (size_t) k * SIDE + at;
            a[0] = px[q].x; a[SIDE] = px[q].y; a[2 * SIDE] = px[q].z; a[3 * SIDE] = px[q].w;
            b[0] = pw[q].x; b[SIDE] = pw[q].y; b[2 * SIDE] = pw[q].z; b[3 * SIDE] = pw[q].w;
        }
        if (c + KC < N) load(c + KC);
        __syncthreads();
#pragma unroll 4
        for (int k = 0; k < KC; ++k) {
            const float4 a = xs[k][tg], w = ws[k][rg];
            const float t[4] = {a.x, a.y, a.z, a.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                acc[i].x += t[i] * w.x;
                acc[i].y += t[i] * w.y;
                acc[i].z += t[i] * w.z;
                acc[i].w += t[i] * w.w;
            }
        }
    }
    const int t = t0 + tg * 4, r = r0 + rg * 4;
#pragma unroll
    for (int i = 0; i < 4; ++i)
        if (t + i < T && r < n_out) *(float4*) (y + (size_t) (t + i) * n_out + r) = acc[i];
}

// ---- the attention ----

// One step of adding N sums over a warp's lanes: each lane gives its pair at distance o half of the sums and keeps the
// other half, its own and the pair's added.  From 16 sums, steps of 16, 8, 4 and 2 leave lane l the one of index l / 2,
// added over half of the lanes: 15 shuffles where a sum at a time took 80
template <int N>
__device__ __forceinline__ void fold(float* a, int lane, int o) {
    const bool up = (lane & o) != 0;
#pragma unroll
    for (int i = 0; i < N / 2; ++i) {
        const float keep = up ? a[N / 2 + i] : a[i], send = up ? a[i] : a[N / 2 + i];
        a[i] = keep + __shfl_xor_sync(0xffffffffu, send, o);
    }
}
template <int N>
__device__ __forceinline__ void fold_max(float* a, int lane, int o) {
    const bool up = (lane & o) != 0;
#pragma unroll
    for (int i = 0; i < N / 2; ++i) {
        const float keep = up ? a[N / 2 + i] : a[i], send = up ? a[i] : a[N / 2 + i];
        a[i] = fmaxf(keep, __shfl_xor_sync(0xffffffffu, send, o));
    }
}

// a key's 8 half floats from p on, as floats
__device__ __forceinline__ void load8(const __half* p, float* k) {
    const uint4 u = *(const uint4*) p;
    const float2 a = __half22float2(*(const __half2*) &u.x), b = __half22float2(*(const __half2*) &u.y),
                 c = __half22float2(*(const __half2*) &u.z), d = __half22float2(*(const __half2*) &u.w);
    k[0] = a.x; k[1] = a.y; k[2] = b.x; k[3] = b.y; k[4] = c.x; k[5] = c.y; k[6] = d.x; k[7] = d.y;
}

// k_attn_scores_idx for 16 heads of 256 and many tokens: block (x, y) is token y (at n_pos + y positions), a warp takes
// `per` of its positions with the 16 queries in registers.  sc's rows are a position's here: sc[j][h]
__global__ void __launch_bounds__(256) k_attn_scores_16(const float* __restrict__ q, const __half* __restrict__ K,
                                                        const int* __restrict__ idx, float* __restrict__ sc, int n_pos,
                                                        int k, int per, float scale, size_t qst, size_t ist, size_t sst) {
    const int cnt = min(n_pos + (int) blockIdx.y, k), lane = threadIdx.x & 31;
    const int j0 = (blockIdx.x * 8 + (threadIdx.x >> 5)) * per, j1 = min(cnt, j0 + per);
    if (j0 >= cnt) return;
    q += blockIdx.y * qst;
    idx += blockIdx.y * ist;
    sc += blockIdx.y * sst;
    float qr[16][8];
#pragma unroll
    for (int h = 0; h < 16; ++h) {
        const float4* p = (const float4*) (q + h * 256 + lane * 8);
        const float4 a = p[0], b = p[1];
        qr[h][0] = a.x; qr[h][1] = a.y; qr[h][2] = a.z; qr[h][3] = a.w;
        qr[h][4] = b.x; qr[h][5] = b.y; qr[h][6] = b.z; qr[h][7] = b.w;
    }
    for (int j = j0; j < j1; ++j) {
        float kr[8], s[16];
        load8(K + (size_t) idx[j] * 256 + lane * 8, kr);
#pragma unroll
        for (int h = 0; h < 16; ++h) {
            float v = 0.0f;
#pragma unroll
            for (int d = 0; d < 8; ++d) v += qr[h][d] * kr[d];
            s[h] = v;
        }
        fold<16>(s, lane, 16);
        fold<8>(s, lane, 8);
        fold<4>(s, lane, 4);
        fold<2>(s, lane, 2);
        const float v = s[0] + __shfl_xor_sync(0xffffffffu, s[0], 1);
        // (the lanes' bits 16, 8, 4, 2 chose the upper half of 16, 8, 4, 2 heads)
        if ((lane & 1) == 0) sc[(size_t) j * 16 + (lane >> 1)] = v * scale;
    }
}

// k_attn_out_idx for the same 16 heads of 256, a block a token: the softmax of sc[.][h] over the token's positions, then
// out[h] = sum_j e[j][h] V[idx j] / sum_j e[j][h].  A thread sums 4 of the 256 columns for every head over a quarter of
// the positions
__global__ void __launch_bounds__(256) k_attn_out_16(float* sc, const __half* __restrict__ V, const int* __restrict__ idx,
                                                     float* __restrict__ out, int n_pos, int k, size_t sst, size_t ist,
                                                     size_t ost) {
    __shared__ float red[8][16], top[16], sum[16];
    const int cnt = min(n_pos + (int) blockIdx.x, k), tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    idx += blockIdx.x * ist;
    out += blockIdx.x * ost;
    float4* s4 = (float4*) (sc + blockIdx.x * sst);   // (a position's 16 weights: four of them)
    float a[16];
#pragma unroll
    for (int h = 0; h < 16; ++h) a[h] = -INFINITY;
    for (int j = tid; j < cnt; j += 256) {
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const float4 v = s4[j * 4 + g];
            a[g * 4] = fmaxf(a[g * 4], v.x);
            a[g * 4 + 1] = fmaxf(a[g * 4 + 1], v.y);
            a[g * 4 + 2] = fmaxf(a[g * 4 + 2], v.z);
            a[g * 4 + 3] = fmaxf(a[g * 4 + 3], v.w);
        }
    }
    fold_max<16>(a, lane, 16);
    fold_max<8>(a, lane, 8);
    fold_max<4>(a, lane, 4);
    fold_max<2>(a, lane, 2);
    a[0] = fmaxf(a[0], __shfl_xor_sync(0xffffffffu, a[0], 1));
    if ((lane & 1) == 0) red[warp][lane >> 1] = a[0];
    __syncthreads();
    if (tid < 16) {
        float m = red[0][tid];
#pragma unroll
        for (int w = 1; w < 8; ++w) m = fmaxf(m, red[w][tid]);
        top[tid] = m;
    }
    __syncthreads();
    float m[16];
#pragma unroll
    for (int h = 0; h < 16; ++h) { m[h] = top[h]; a[h] = 0.0f; }
    for (int j = tid; j < cnt; j += 256) {
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            float4 v = s4[j * 4 + g];
            v.x = expf(v.x - m[g * 4]);
            v.y = expf(v.y - m[g * 4 + 1]);
            v.z = expf(v.z - m[g * 4 + 2]);
            v.w = expf(v.w - m[g * 4 + 3]);
            s4[j * 4 + g] = v;
            a[g * 4] += v.x;
            a[g * 4 + 1] += v.y;
            a[g * 4 + 2] += v.z;
            a[g * 4 + 3] += v.w;
        }
    }
    fold<16>(a, lane, 16);
    fold<8>(a, lane, 8);
    fold<4>(a, lane, 4);
    fold<2>(a, lane, 2);
    a[0] += __shfl_xor_sync(0xffffffffu, a[0], 1);
    __syncthreads();   // (red's readers above are done)
    if ((lane & 1) == 0) red[warp][lane >> 1] = a[0];
    __syncthreads();
    if (tid < 16) {
        float z = red[0][tid];
#pragma unroll
        for (int w = 1; w < 8; ++w) z += red[w][tid];
        sum[tid] = z;
    }
    __syncthreads();   // (and the weights written above are every thread's to read)
    // lanes 4 c + p of a warp: columns 32 warp + 4 c .. + 3, positions p, p + 4, ..
    const int p = lane & 3, col = warp * 32 + (lane & 28);
    float acc[16][4];
#pragma unroll
    for (int h = 0; h < 16; ++h) acc[h][0] = acc[h][1] = acc[h][2] = acc[h][3] = 0.0f;
    for (int j = p; j < cnt; j += 4) {
        const uint2 u = *(const uint2*) (V + (size_t) idx[j] * 256 + col);
        const float2 va = __half22float2(*(const __half2*) &u.x), vb = __half22float2(*(const __half2*) &u.y);
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const float4 e = s4[j * 4 + g];
            const float ew[4] = {e.x, e.y, e.z, e.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float* r = acc[g * 4 + i];
                r[0] += ew[i] * va.x;
                r[1] += ew[i] * va.y;
                r[2] += ew[i] * vb.x;
                r[3] += ew[i] * vb.y;
            }
        }
    }
#pragma unroll
    for (int h = 0; h < 16; ++h) {
        float r[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            r[i] = acc[h][i];
            r[i] += __shfl_xor_sync(0xffffffffu, r[i], 1);
            r[i] += __shfl_xor_sync(0xffffffffu, r[i], 2);
        }
        if (p == 0) {
            const float z = sum[h];
            float4 o;
            o.x = r[0] / z; o.y = r[1] / z; o.z = r[2] / z; o.w = r[3] / z;
            *(float4*) (out + h * 256 + col) = o;
        }
    }
}

// k_idx_scores for 4 heads of 128 and many tokens: block (x, y) is token y (at n_pos + y positions), a warp takes `per`
// of its positions with the queries in registers
__global__ void __launch_bounds__(256) k_idx_scores_4(const float* __restrict__ q, const __half* __restrict__ K,
                                                      const float* __restrict__ w, float* __restrict__ sc, int n_pos,
                                                      int per, size_t qst, size_t wst, size_t sst) {
    n_pos += blockIdx.y;
    const int lane = threadIdx.x & 31, p0 = (blockIdx.x * 8 + (threadIdx.x >> 5)) * per, p1 = min(n_pos, p0 + per);
    if (p0 >= n_pos) return;
    q += blockIdx.y * qst;
    w += blockIdx.y * wst;
    sc += blockIdx.y * sst;
    float4 qr[4];
#pragma unroll
    for (int h = 0; h < 4; ++h) qr[h] = *(const float4*) (q + h * 128 + lane * 4);
    const float wh = w[lane >> 3];   // (after the folds a lane holds head lane / 8)
    for (int p = p0; p < p1; ++p) {
        const uint2 u = *(const uint2*) (K + (size_t) p * 128 + lane * 4);
        const float2 a = __half22float2(*(const __half2*) &u.x), b = __half22float2(*(const __half2*) &u.y);
        float s[4];
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            float v = qr[h].x * a.x;
            v += qr[h].y * a.y;
            v += qr[h].z * b.x;
            v += qr[h].w * b.y;
            s[h] = v;
        }
        fold<4>(s, lane, 16);
        fold<2>(s, lane, 8);
        float v = s[0];
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        v = fmaxf(v, 0.0f) * wh;
        v += __shfl_xor_sync(0xffffffffu, v, 16);
        v += __shfl_xor_sync(0xffffffffu, v, 8);
        if (lane == 0) sc[p] = v;
    }
}

// The same scores as a product of matrices: block (x, y) has the 64 positions from 64 x on and the 16 tokens from 16 y on,
// both side by side in its memory 64 dimensions at a time, and a thread a token's four heads at four of the positions.  A
// key is read once for 16 tokens: k_idx_scores_4 read them all for every token, 0.5 TB in 8,192 tokens at position 30,000.
// Every token gets the scores of all P positions, those past its own too (sst >= P rounded up to 4)
__global__ void __launch_bounds__(256) k_idx_scores_64(const float* __restrict__ q, const __half* __restrict__ K,
                                                       const float* __restrict__ w, float* __restrict__ sc, int P, int T,
                                                       size_t qst, size_t wst, size_t sst) {
    constexpr int SIDE = 64, KC = 64, D = 128;
    __shared__ float4 xs[KC][SIDE / 4], ks[KC][SIDE / 4];   // (four heads of a token, four positions)
    const int tid = threadIdx.x, t0 = blockIdx.y * (SIDE / 4), p0 = blockIdx.x * SIDE, tg = tid & 15, pg = tid >> 4;
    float4 px[4];
    uint2 pk[4];
    const auto load = [&](int c) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int j = tid + 256 * i, at = j >> 4, d = c + (j & 15) * 4, t = t0 + (at >> 2);
            px[i] = t < T ? *(const float4*) (q + (size_t) t * qst + (size_t) ((at & 3) * D + d)) : float4{0.0f, 0.0f, 0.0f, 0.0f};
            pk[i] = p0 + at < P ? *(const uint2*) (K + (size_t) (p0 + at) * D + d) : uint2{0u, 0u};
        }
    };
    float4 acc[4];   // (a head's, the positions')
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[i] = float4{0.0f, 0.0f, 0.0f, 0.0f};
    load(0);
#pragma unroll 1
    for (int c = 0; c < D; c += KC) {
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int j = tid + 256 * i, at = j >> 4, d = (j & 15) * 4;
            float *a = (float*) xs + (size_t) d * SIDE + at, *b = (float*) ks + (size_t) d * SIDE + at;
            const float2 lo = __half22float2(*(const __half2*) &pk[i].x), hi = __half22float2(*(const __half2*) &pk[i].y);
            a[0] = px[i].x; a[SIDE] = px[i].y; a[2 * SIDE] = px[i].z; a[3 * SIDE] = px[i].w;
            b[0] = lo.x; b[SIDE] = lo.y; b[2 * SIDE] = hi.x; b[3 * SIDE] = hi.y;
        }
        if (c + KC < D) load(c + KC);
        __syncthreads();
#pragma unroll 4
        for (int d = 0; d < KC; ++d) {
            const float4 a = xs[d][tg], k = ks[d][pg];
            const float h[4] = {a.x, a.y, a.z, a.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                acc[i].x += h[i] * k.x;
                acc[i].y += h[i] * k.y;
                acc[i].z += h[i] * k.z;
                acc[i].w += h[i] * k.w;
            }
        }
    }
    const int t = t0 + tg, p = p0 + pg * 4;
    if (t >= T || p >= P) return;
    float4 o = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float wh = w[(size_t) t * wst + i];
        o.x += fmaxf(acc[i].x, 0.0f) * wh;
        o.y += fmaxf(acc[i].y, 0.0f) * wh;
        o.z += fmaxf(acc[i].z, 0.0f) * wh;
        o.w += fmaxf(acc[i].w, 0.0f) * wh;
    }
    *(float4*) (sc + (size_t) t * sst + p) = o;
}

}   // namespace nemo
