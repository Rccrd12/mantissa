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
// them to plain loops.
#pragma once

namespace nemo {

// ---- the recurrence ----

// k_conv_silu for T tokens in order, a thread a channel of the C (nq of q's, nk of k's, the rest v's), the state [3][C] in
// registers between them.  Eight tokens' inputs are asked for together: one at a time, each waited for the one before
__global__ void k_conv_silu_seq(const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
                                int nq, int nk, float* __restrict__ state, const float* __restrict__ w,
                                float* __restrict__ out, int C, int T) {
    constexpr int N = 8;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const float* in = c < nq ? q + c : c < nq + nk ? k + (c - nq) : v + (c - nq - nk);
    const size_t row = c < nq ? nq : c < nq + nk ? nk : C - nq - nk;
    float s0 = state[c], s1 = state[C + c], s2 = state[2 * C + c];
    const float4 wc = *(const float4*) (w + (size_t) c * 4);
    out += c;
    for (int t = 0; t < T; t += N, in += N * row, out += (size_t) N * C) {
        float x[N];
#pragma unroll
        for (int i = 0; i < N; ++i) x[i] = t + i < T ? in[i * row] : 0.0f;
#pragma unroll
        for (int i = 0; i < N; ++i) {
            if (t + i >= T) break;
            const float y = wc.x * s0 + wc.y * s1 + wc.z * s2 + wc.w * x[i];
            s0 = s1;
            s1 = s2;
            s2 = x[i];
            out[(size_t) i * C] = y / (1.0f + expf(-y));
        }
    }
    state[c] = s0;
    state[C + c] = s1;
    state[2 * C + c] = s2;
}

// what a token's step of a head needs beside its rows: the decay, the updates' sigmoids, and the products between the normed
// k's and with q
struct alignas(16) GdpPair { float decay, b0, b1, b2, k01, k02, k12, q0, q1, q2, pad[2]; };

// For T tokens of k_conv_silu_seq's output (mst floats a token, [q: H DK | k: R H DK | v: R H DV]): each head's q and k
// L2-normed in place, and pair [T][H].  Block (h, t), 128 threads, a warp a quarter of the DK
template <int DK, int R>
__global__ void __launch_bounds__(DK) k_gdp_prep(float* mixed, const float* __restrict__ alpha, const float* __restrict__ beta_lin,
                                                 GdpPair* pair, const float* __restrict__ dt_b, const float* __restrict__ a,
                                                 float decay_min, int H, size_t mst, size_t ast, size_t bst) {
    static_assert(DK == 128 && R == 3, "the rows a thread holds, and their pairs");
    constexpr int N = 10;   // (4 squares, 6 products)
    __shared__ float part[4][N + 2], len[4];
    const int h = blockIdx.x, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const size_t t = blockIdx.y;
    float* at = mixed + t * mst + (size_t) h * DK + tid;
    float x[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) x[u] = at[(size_t) u * H * DK];
    const float p[N] = {x[0] * x[0], x[1] * x[1], x[2] * x[2], x[3] * x[3], x[1] * x[2],
                        x[1] * x[3], x[2] * x[3], x[0] * x[1], x[0] * x[2], x[0] * x[3]};
    // (a warp's sums of ten values: halved with the lanes, so that a lane ends with one of them)
    float v[16], o[8];
#pragma unroll
    for (int i = 0; i < 16; ++i) v[i] = i < N ? p[i] : 0.0f;
    const bool b4 = lane & 16, b3 = lane & 8, b2 = lane & 4, b1 = lane & 2;
#pragma unroll
    for (int i = 0; i < 8; ++i) o[i] = (b4 ? v[8 + i] : v[i]) + __shfl_xor_sync(0xffffffffu, b4 ? v[i] : v[8 + i], 16);
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = (b3 ? o[4 + i] : o[i]) + __shfl_xor_sync(0xffffffffu, b3 ? o[i] : o[4 + i], 8);
#pragma unroll
    for (int i = 0; i < 2; ++i) o[i] = (b2 ? v[2 + i] : v[i]) + __shfl_xor_sync(0xffffffffu, b2 ? v[i] : v[2 + i], 4);
    float s = (b1 ? o[1] : o[0]) + __shfl_xor_sync(0xffffffffu, b1 ? o[0] : o[1], 2);
    s += __shfl_xor_sync(0xffffffffu, s, 1);
    const int which = (b4 ? 8 : 0) + (b3 ? 4 : 0) + (b2 ? 2 : 0) + (b1 ? 1 : 0);
    if ((lane & 1) == 0 && which < N) part[w][which] = s;
    __syncthreads();
    const auto all = [&](int i) { return (part[0][i] + part[1][i]) + (part[2][i] + part[3][i]); };
    if (tid < 4) len[tid] = rsqrtf(all(tid) + 1e-6f);
    __syncthreads();
#pragma unroll
    for (int u = 0; u < 4; ++u) at[(size_t) u * H * DK] = x[u] * len[u];
    if (tid != 0) return;
    const float y = alpha[t * ast + h] + dt_b[h];
    const float sp = y > 20.0f ? y : log1pf(expf(y));
    float g = sp * a[h];
    if (decay_min < 0.0f) g = fminf(fmaxf(g, decay_min), 0.0f);
    const float* b = beta_lin + t * bst + h;
    const auto sig = [](float z) { return 1.0f / (1.0f + expf(-z)); };
    pair[t * H + h] = {expf(g), sig(b[0]), sig(b[H]), sig(b[2 * H]), all(4) * len[1] * len[2], all(5) * len[1] * len[3],
                       all(6) * len[2] * len[3], all(7) * len[0] * len[1], all(8) * len[0] * len[2], all(9) * len[0] * len[3], {}};
}

// k_gdp for T tokens in order, after k_gdp_prep: a block of 4 CB threads for every CB of a head's DV columns (block
// c H + h: head h's c-th), a warp eight columns, a thread holding 16 of the DK values of two of them in registers from the
// first token to the last.  No column reads another's
//
// k_gdp takes the R updates one after another, each a sum over the state the one before left.  Here all of a token's sums
// are over the state it finds, S k_r and S q at once, and the products between the k's (pair) give what the updates
// before each one add: S_1 k_1 = S k_1 + (k_0 k_1) delta_0, .. .  One trip through the shuffles a token in place of four
//
// The tokens' rows come through the block's memory, N tokens at a time: a thread holds its part of the next N in registers
// while the block works on these, so the VRAM is waited for once in N tokens, not at each
template <int DK, int DV, int R, int CB>
__global__ void __launch_bounds__(4 * CB) k_gdp_seq(const float* __restrict__ mixed, const GdpPair* __restrict__ pair,
                                                    float* __restrict__ state, float* __restrict__ out, int H, int T, size_t mst,
                                                    size_t ost) {
    static_assert(DK == 128 && DV == 64 && R == 3 && CB == 16, "what a thread brings in");
    constexpr int PARTS = 8, Q = DK / PARTS / 4;   // (a column's threads; the float4s of a row a thread holds)
    constexpr int N = 8;
    __shared__ float4 xs[N][1 + R][DK / 4], vb[N * R * CB / 4], ps[N * 3];
    const int h = blockIdx.x % H, tid = threadIdx.x, p = tid & 7, j0 = blockIdx.x / H * CB, j = j0 + (tid >> 5) * 8 + (tid >> 3 & 3) * 2;
    const size_t row = (size_t) H * DK, vrow = (size_t) H * DV;
    // its part of N tokens: 32 float4s of two rows of each (q and k_1, or k_0 and k_2), and two pieces of the v's and the pairs
    const float* const x0 = mixed + (size_t) h * DK + (size_t) (tid >> 5) * row + (tid & 31) * 4;
    struct Piece { const float* from; size_t hop; float4* to; int token; };
    const auto piece = [&](int i) -> Piece {
        if (i < N * R * CB / 4)
            return {mixed + row * (1 + R) + (size_t) (i / 4 % R) * vrow + (size_t) h * DV + j0 + i % 4 * 4 + (size_t) (i / (4 * R)) * mst,
                    N * mst, vb + i, i / (4 * R)};
        i -= N * R * CB / 4;
        return {(const float*) (pair + (size_t) (i / 3) * H + h) + i % 3 * 4, (size_t) N * H * (sizeof(GdpPair) / 4), ps + i,
                i < N * 3 ? i / 3 : 1 << 30};
    };
    Piece e0 = piece(tid), e1 = piece(tid + 4 * CB);
    float4 nx[2 * N], n0 = {}, n1 = {};
    const auto ask = [&](int t) {
        const float* at = x0 + (size_t) t * mst;
#pragma unroll
        for (int n = 0; n < N; ++n)
            if (t + n < T) {
                nx[2 * n] = *(const float4*) (at + (size_t) n * mst);
                nx[2 * n + 1] = *(const float4*) (at + (size_t) n * mst + 2 * row);
            }
        if (t + e0.token < T) n0 = *(const float4*) e0.from;
        if (e1.token < T - t) n1 = *(const float4*) e1.from;
        e0.from += e0.hop;
        e1.from += e1.hop;
    };
#pragma unroll
    for (int n = 0; n < 2 * N; ++n) nx[n] = {};
    ask(0);
    // the thread's DK values: four at (m PARTS + p) 4 for each m, so that a warp's reads of a row are a cache line each
    float2* sg = (float2*) (state + (size_t) h * DK * DV + (size_t) p * 4 * DV + j);
    float S0[Q * 4], S1[Q * 4];
#pragma unroll
    for (int m = 0; m < Q * 4; ++m) {
        const float2 f = sg[(size_t) ((m >> 2) * PARTS * 4 + (m & 3)) * (DV / 2)];
        S0[m] = f.x; S1[m] = f.y;
    }
    const float root = rsqrtf((float) DK);
    out += (size_t) h * DV + j;
    for (int t = 0; t < T; ++t, out += ost) {
        const int n = t % N;
        if (n == 0) {
            __syncthreads();   // (the N before are read)
#pragma unroll
            for (int i = 0; i < N; ++i) {
                xs[i][tid >> 5][tid & 31] = nx[2 * i];
                xs[i][(tid >> 5) + 2][tid & 31] = nx[2 * i + 1];
            }
            *e0.to = n0;
            if (e1.token < N) *e1.to = n1;
            if (t + N < T) ask(t + N);
            __syncthreads();
        }
        float u[1 + R][Q * 4];   // q and the k's
#pragma unroll
        for (int r = 0; r < 1 + R; ++r)
#pragma unroll
            for (int m = 0; m < Q; ++m) {
                const float4 f = xs[n][r][m * PARTS + p];
                u[r][4 * m] = f.x; u[r][4 * m + 1] = f.y; u[r][4 * m + 2] = f.z; u[r][4 * m + 3] = f.w;
            }
        const float4 g0 = ps[n * 3], g1 = ps[n * 3 + 1], g2 = ps[n * 3 + 2];
        float2 v[R];
#pragma unroll
        for (int r = 0; r < R; ++r) v[r] = ((const float2*) (vb + (n * R + r) * (CB / 4)))[(j - j0) / 2];
        // (each sum in two halves: a thread's next one waits less for the one before)
        float d0[1 + R], d1[1 + R];
#pragma unroll
        for (int r = 0; r < 1 + R; ++r) {
            constexpr int M = Q * 2;
            float a0 = S0[0] * u[r][0], a1 = S1[0] * u[r][0], b0 = S0[M] * u[r][M], b1 = S1[M] * u[r][M];
#pragma unroll
            for (int m = 1; m < M; ++m) {
                a0 += S0[m] * u[r][m]; a1 += S1[m] * u[r][m];
                b0 += S0[M + m] * u[r][M + m]; b1 += S1[M + m] * u[r][M + m];
            }
            d0[r] = a0 + b0; d1[r] = a1 + b1;
        }
#pragma unroll
        for (int o = PARTS / 2; o > 0; o >>= 1)
#pragma unroll
            for (int r = 0; r < 1 + R; ++r) {
                d0[r] += __shfl_xor_sync(0xffffffffu, d0[r], o);
                d1[r] += __shfl_xor_sync(0xffffffffu, d1[r], o);
            }
        const float dc = g0.x;
        const auto step = [&](const float* d, float v0, float v1, float v2, float* S) {
            const float e0 = (v0 - d[1] * dc) * g0.y;
            const float e1 = (v1 - (d[2] * dc + g1.x * e0)) * g0.z;
            const float e2 = (v2 - (d[3] * dc + g1.y * e0 + g1.z * e1)) * g0.w;
#pragma unroll
            for (int m = 0; m < Q * 4; ++m) S[m] = S[m] * dc + u[1][m] * e0 + u[2][m] * e1 + u[3][m] * e2;
            return (d[0] * dc + g1.w * e0 + g2.x * e1 + g2.y * e2) * root;
        };
        const float o0 = step(d0, v[0].x, v[1].x, v[2].x, S0), o1 = step(d1, v[0].y, v[1].y, v[2].y, S1);
        if (p == 0) *(float2*) out = {o0, o1};
    }
#pragma unroll
    for (int m = 0; m < Q * 4; ++m) sg[(size_t) ((m >> 2) * PARTS * 4 + (m & 3)) * (DV / 2)] = {S0[m], S1[m]};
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

// y [T][n_out] = x [T][N] W^T: block (r, t), 64 threads, has 64 rows of W from 64 r on and 64 tokens from 64 t on, side by
// side in the block's memory KC columns at a time, and a thread the sums of eight of the tokens with eight of the rows: 64
// sums for the 16 values it reads (with four and four, 256 threads read as much for a quarter each, and that was the
// kernel's time).  The next columns are on their way while it adds these
template <int N, class V>
__global__ void __launch_bounds__(64) k_router_batch(const V* __restrict__ W, const float* __restrict__ x, float* __restrict__ y,
                                                     int n_out, int T) {
    constexpr int SIDE = 64, KC = 32, G = SIDE * KC / 4 / 64;   // (the float4s of either a thread brings in)
    static_assert(N % KC == 0);
    __shared__ float4 xs[KC][SIDE / 4], ws[KC][SIDE / 4];
    const int tid = threadIdx.x, t0 = blockIdx.y * SIDE, r0 = blockIdx.x * SIDE, tg = tid & 7, rg = tid >> 3;
    float4 px[G], pw[G];
    const auto load = [&](int c) {
#pragma unroll
        for (int q = 0; q < G; ++q) {
            const int i = tid + 64 * q, at = i / (KC / 4), k = c + i % (KC / 4) * 4;
            px[q] = t0 + at < T ? *(const float4*) (x + (size_t) (t0 + at) * N + k) : float4{0.0f, 0.0f, 0.0f, 0.0f};
            pw[q] = r0 + at < n_out ? router_w4(W + (size_t) (r0 + at) * N + k) : float4{0.0f, 0.0f, 0.0f, 0.0f};
        }
    };
    float acc[8][8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int r = 0; r < 8; ++r) acc[i][r] = 0.0f;
    load(0);
#pragma unroll 1
    for (int c = 0; c < N; c += KC) {
        __syncthreads();
#pragma unroll
        for (int q = 0; q < G; ++q) {
            const int i = tid + 64 * q, at = i / (KC / 4), k = i % (KC / 4) * 4;
            float *a = (float*) xs + (size_t) k * SIDE + at, *b = (float*) ws + (size_t) k * SIDE + at;
            a[0] = px[q].x; a[SIDE] = px[q].y; a[2 * SIDE] = px[q].z; a[3 * SIDE] = px[q].w;
            b[0] = pw[q].x; b[SIDE] = pw[q].y; b[2 * SIDE] = pw[q].z; b[3 * SIDE] = pw[q].w;
        }
        if (c + KC < N) load(c + KC);
        __syncthreads();
#pragma unroll 4
        for (int k = 0; k < KC; ++k) {
            const float4 a = xs[k][tg * 2], b = xs[k][tg * 2 + 1], u = ws[k][rg * 2], v = ws[k][rg * 2 + 1];
            const float t[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w}, w[8] = {u.x, u.y, u.z, u.w, v.x, v.y, v.z, v.w};
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int r = 0; r < 8; ++r) acc[i][r] += t[i] * w[r];
        }
    }
    const int t = t0 + tg * 8, r = r0 + rg * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int h = 0; h < 8; h += 4)
            if (t + i < T && r + h < n_out)
                *(float4*) (y + (size_t) (t + i) * n_out + r + h) = {acc[i][h], acc[i][h + 1], acc[i][h + 2], acc[i][h + 3]};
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

// 8 half floats, as floats
__device__ __forceinline__ void half8(const uint4& u, float* k) {
    const float2 a = __half22float2(*(const __half2*) &u.x), b = __half22float2(*(const __half2*) &u.y),
                 c = __half22float2(*(const __half2*) &u.z), d = __half22float2(*(const __half2*) &u.w);
    k[0] = a.x; k[1] = a.y; k[2] = b.x; k[3] = b.y; k[4] = c.x; k[5] = c.y; k[6] = d.x; k[7] = d.y;
}

// a key's 8 half floats from p on
__device__ __forceinline__ void load8(const __half* p, float* k) { half8(*(const uint4*) p, k); }

// k_attn_scores_idx for 16 heads of 256 and many tokens: block (x, y) is token y (at n_pos + y positions), a warp takes
// `per` of its positions (whole fours) with the 16 queries in registers.  sc's rows are a position's here: sc[j][h]
//
// The keys of the next four positions are on their way while a warp adds these: one at a time, each took a trip to the L2
// as long as its sums.  idx is read in whole fours, ks (its row) a multiple of them
__global__ void __launch_bounds__(256) k_attn_scores_16(const float* __restrict__ q, const __half* __restrict__ K,
                                                        const int* __restrict__ idx, float* __restrict__ sc, int n_pos,
                                                        int k, int per, float scale, size_t qst, size_t ist, size_t sst) {
    const int cnt = min(n_pos + (int) blockIdx.y, k), lane = threadIdx.x & 31, x = lane >> 1;
    const int j0 = (blockIdx.x * 8 + (threadIdx.x >> 5)) * per, j1 = min(cnt, j0 + per);
    if (j0 >= cnt) return;
    q += blockIdx.y * qst;
    idx += blockIdx.y * ist;
    sc += blockIdx.y * sst;
    // (lane l's i-th query is head i ^ l / 2's: at each step of the sums below a lane keeps its first half, and its pair's
    // second half is the same heads')
    float qr[16][8];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const float4* p = (const float4*) (q + (i ^ x) * 256 + lane * 8);
        const float4 a = p[0], b = p[1];
        qr[i][0] = a.x; qr[i][1] = a.y; qr[i][2] = a.z; qr[i][3] = a.w;
        qr[i][4] = b.x; qr[i][5] = b.y; qr[i][6] = b.z; qr[i][7] = b.w;
    }
    K += lane * 8;
    const auto keys = [&](int j, uint4* u) {   // (four positions', or the last's again)
        const int* p = idx + j;
#pragma unroll
        for (int i = 0; i < 4; ++i) u[i] = *(const uint4*) (K + (size_t) p[min(i, j1 - 1 - j)] * 256);
    };
    uint4 now[4], next[4];
    keys(j0, next);
    for (int j = j0; j < j1; j += 4) {
#pragma unroll
        for (int i = 0; i < 4; ++i) now[i] = next[i];
        if (j + 4 < j1) keys(j + 4, next);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float kr[8], s[16];
            half8(now[i], kr);
#pragma unroll
            for (int h = 0; h < 16; ++h) s[h] = qr[h][0] * kr[0];
#pragma unroll
            for (int d = 1; d < 8; ++d)
#pragma unroll
                for (int h = 0; h < 16; ++h) s[h] += qr[h][d] * kr[d];
#pragma unroll
            for (int o = 8; o > 0; o >>= 1)
#pragma unroll
                for (int h = 0; h < o; ++h) s[h] += __shfl_xor_sync(0xffffffffu, s[o + h], 2 * o);
            const float v = s[0] + __shfl_xor_sync(0xffffffffu, s[0], 1);
            if ((lane & 1) == 0 && j + i < j1) sc[(size_t) (j + i) * 16 + x] = v * scale;
        }
    }
}

// k_attn_out_idx for the same 16 heads of 256, a block a token: the softmax of sc[.][h] over the token's positions, then
// out[h] = sum_j e[j][h] V[idx j] / sum_j e[j][h]
__global__ void __launch_bounds__(256) k_attn_out_16(float* sc, const __half* __restrict__ V, const int* __restrict__ idx,
                                                     float* __restrict__ out, int n_pos, int k, size_t sst, size_t ist,
                                                     size_t ost) {
    __shared__ float red[8][16], top[16], sum[16];
    __shared__ float4 part[8][2][64];   // (a warp's sums of two heads)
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
    // a warp takes an eighth of the positions, a lane 8 of the 256 columns for every head: a position's weights are the same
    // for all of them.  While it adds four positions, its lanes read a sector each of the next four, to find them in the L1
    const int per = (cnt + 31) / 32 * 4, j0 = warp * per, j1 = min(cnt, j0 + per);
    float acc[16][8], came[3], seen = 0.0f;
#pragma unroll
    for (int h = 0; h < 16; ++h)
#pragma unroll
        for (int c = 0; c < 8; ++c) acc[h][c] = 0.0f;
    const auto ask = [&](int j) {   // (16 sectors a position's values, 2 its weights)
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            const int at = lane + 32 * i;
            came[i] = at < 64 ? *(const float*) (V + (size_t) idx[min(j + (at >> 4), cnt - 1)] * 256 + (at & 15) * 16)
                              : *(const float*) (s4 + min(j * 4 + (at & 7) * 2, cnt * 4 - 1));
        }
    };
    if (j0 < j1) ask(j0);
    for (int j = j0; j < j1; j += 4) {
#pragma unroll
        for (int i = 0; i < 3; ++i) seen += came[i];
        if (j + 4 < j1) ask(j + 4);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (j + i >= j1) break;
            float v[8];
            load8(V + (size_t) idx[j + i] * 256 + lane * 8, v);
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const float4 e = s4[(j + i) * 4 + g];
                const float w[4] = {e.x, e.y, e.z, e.w};
#pragma unroll
                for (int m = 0; m < 4; ++m)
#pragma unroll
                    for (int c = 0; c < 8; ++c) acc[g * 4 + m][c] += w[m] * v[c];
            }
        }
    }
    if (n_pos < 0) out[0] = seen;   // (never: without a use the compiler drops the reads)
    // the warps' sums, two heads at a time through the block's memory
    float z[16];
#pragma unroll
    for (int h = 0; h < 16; ++h) z[h] = sum[h];
#pragma unroll
    for (int h = 0; h < 16; h += 2) {   // (unrolled: acc by a register's number, not from the stack)
        __syncthreads();   // (the pair before is read)
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const float* r = acc[h + i];
            part[warp][i][lane * 2] = {r[0], r[1], r[2], r[3]};
            part[warp][i][lane * 2 + 1] = {r[4], r[5], r[6], r[7]};
        }
        __syncthreads();
        if (tid < 128) {
            float4 r = part[0][tid >> 6][tid & 63];
#pragma unroll
            for (int w = 1; w < 8; ++w) {
                const float4 f = part[w][tid >> 6][tid & 63];
                r.x += f.x; r.y += f.y; r.z += f.z; r.w += f.w;
            }
            const float d = tid >> 6 ? z[h + 1] : z[h];
            *(float4*) (out + (h + (tid >> 6)) * 256 + (tid & 63) * 4) = {r.x / d, r.y / d, r.z / d, r.w / d};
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

// ---- the wide residual ----

// a read of the four streams: y = rms(sum_s w[s] streams_s) * norm
struct HcRead { const float *w, *norm; float* y; };

// What a sublayer leaves and the next ones start from, in one trip over the streams: for the token of each block,
// streams_s = sum_k mix[s][k] streams_k + w[s] u, then READS reads of what they are now.  A launch for each went over the
// VRAM four times.  streams [T][4][n], u and the y's [T][n], n (at most 4096) a multiple of 4
template <int READS>
__global__ void __launch_bounds__(256) k_hc_turn(float* __restrict__ streams, int n, const float* __restrict__ mix,
                                                 const float* __restrict__ w, const float* __restrict__ u, HcRead r0, HcRead r1,
                                                 float eps) {
    constexpr int S = 4, M = 4;
    __shared__ float red[READS][8];
    const HcRead rd[2] = {r0, r1};
    const int tid = threadIdx.x, lane = tid & 31;
    const size_t at = (size_t) blockIdx.x * n;
    float4* const st = (float4*) (streams + at * S);
    const auto add = [](float4& y, float a, const float4& x) {
        y.x += a * x.x;
        y.y += a * x.y;
        y.z += a * x.z;
        y.w += a * x.w;
    };
    float4 x[M][S], y[M];
#pragma unroll
    for (int m = 0; m < M; ++m) {
        const int i = tid + 256 * m;
        const bool on = i * 4 < n;
#pragma unroll
        for (int s = 0; s < S; ++s) x[m][s] = on ? st[s * (n / 4) + i] : float4{0.0f, 0.0f, 0.0f, 0.0f};
        y[m] = on ? ((const float4*) (u + at))[i] : float4{0.0f, 0.0f, 0.0f, 0.0f};
    }
    float4 v[READS][M];
    float ss[READS];
#pragma unroll
    for (int r = 0; r < READS; ++r) ss[r] = 0.0f;
#pragma unroll
    for (int m = 0; m < M; ++m) {
        const int i = tid + 256 * m;
#pragma unroll
        for (int r = 0; r < READS; ++r) v[r][m] = float4{0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int s = 0; s < S; ++s) {
            float4 now = {w[s] * y[m].x, w[s] * y[m].y, w[s] * y[m].z, w[s] * y[m].w};
#pragma unroll
            for (int k = 0; k < S; ++k) add(now, mix[s * S + k], x[m][k]);
            if (i * 4 < n) st[s * (n / 4) + i] = now;
#pragma unroll
            for (int r = 0; r < READS; ++r) add(v[r][m], rd[r].w[s], now);
        }
#pragma unroll
        for (int r = 0; r < READS; ++r)
            ss[r] += v[r][m].x * v[r][m].x + v[r][m].y * v[r][m].y + v[r][m].z * v[r][m].z + v[r][m].w * v[r][m].w;
    }
#pragma unroll
    for (int r = 0; r < READS; ++r) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss[r] += __shfl_xor_sync(0xffffffffu, ss[r], o);
        if (lane == 0) red[r][tid >> 5] = ss[r];
    }
    __syncthreads();
#pragma unroll
    for (int r = 0; r < READS; ++r) {
        float q = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) q += red[r][i];
        q = rsqrtf(q / n + eps);
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const int i = tid + 256 * m;
            if (i * 4 >= n) break;
            const float4 g = ((const float4*) rd[r].norm)[i];
            ((float4*) (rd[r].y + at))[i] = {v[r][m].x * q * g.x, v[r][m].y * q * g.y, v[r][m].z * q * g.z, v[r][m].w * q * g.w};
        }
    }
}

}   // namespace nemo
