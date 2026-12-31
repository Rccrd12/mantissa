// token_kernels.cuh - the kernels that let a generated token of mantissa-nemochonk run as a fixed list of CUDA graphs
// (token_step.inc makes the graphs and runs them).
//
// A graph's kernels keep the arguments they were captured with, so whatever changes from a token to the next goes through
// memory: the position and the input rows (TokIn, written by the host), the expert cache's table (kept on the GPU, its
// changes sent with the next token), the picks (made here, published to the host with a flag) and where each picked
// expert's output is (written by the host before the graph that sums them).
//
// The design, k_tok_topk and k_tok_attn / k_tok_merge follow the C2-Lite fork of Strata
// (https://github.com/Makdok/strata-c2-lite, engine/src/nemochonk/ncx/ncx_c2_step.cu at 4501476, MIT, Copyright (c) 2026
// Niko1221 and the Strata contributors), with this engine's FP16 caches and F32 rows.
//
// Every kernel here can run on a CPU too: tests/nemochonk_token_kernels_test.cpp emulates a block's threads and holds them
// to the kernels or plain loops they replace.
#pragma once

namespace nemo {

constexpr int TOK_USED = 16;     // (the most experts a token picks)
constexpr int TOK_LAYERS = 128;  // (the most layers with experts)

struct TokIn {                   // host -> GPU, one, rewritten before each step
    int pos;                     // the first row's position in the caches
    unsigned seq;                // the step's number: its flags' value
    int n_delta;                 // the changes of the expert table, each entry at most once
    int share[TOK_LAYERS];       // by layer with experts: the GPU's part of the absent ones, of 256 (k_tok_pick)
};
struct TokRow { int pos, n; unsigned seq; };   // on the GPU, one a row: its position, pos + 1
struct alignas(128) TokPub {     // GPU -> host, one a layer with experts and row
    int ids[TOK_USED];           // the picks, best first
    volatile unsigned flag;      // seq once ids and the latent are the host's to read
    unsigned own;                // the absent picks the GPU takes itself, a bit each
    int pad[14];
    int guess[TOK_USED];         // the next layer's picks as its router guesses them from this layer's input
    volatile unsigned gflag;
    int gpad[15];
};
constexpr int TOK_OWN = 6;       // (the most of a row's experts the GPU brings in from the pinned RAM, expert_store.inc)
constexpr int TOK_ROWS = 4;      // (the most rows k_tok_pick_rows takes)
struct TokSnaps { float* p[3]; };   // (where the state after rows 0, 1, 2 goes, nullptr: nowhere)

// v summed over a block of 256 threads in nemochonk_main.cu's block_sum order; every thread gets it.  red: 8 floats of the
// block's shared memory, free again on return
__device__ __forceinline__ float tok_sum256(float v, float* red) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    const float s = ((red[0] + red[4]) + (red[2] + red[6])) + ((red[1] + red[5]) + (red[3] + red[7]));
    __syncthreads();
    return s;
}

// ---- the token's start ----

// the rows' positions, the input rows into every stream ([T][S][E]), the changes of the expert table (delta: entry, slot)
__global__ void k_tok_begin(const TokIn* __restrict__ in, const float* __restrict__ rows, const int2* __restrict__ delta,
                            TokRow* __restrict__ row, int* __restrict__ tab, int* __restrict__ share,
                            float* __restrict__ streams, int T, int S, int E) {
    const long i = (long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (long) T * E) {
        const int t = (int) (i / E), j = (int) (i % E);
        const float v = rows[i];
        for (int s = 0; s < S; ++s) streams[((size_t) t * S + s) * E + j] = v;
    }
    if (blockIdx.x != 0) return;
    const int n = in->n_delta, tid = threadIdx.x;
    for (int d = tid; d < n; d += blockDim.x) {
        const int2 c = delta[d];
        tab[c.x] = c.y;
    }
    if (tid < T) {
        row[tid].pos = in->pos + tid;
        row[tid].n = in->pos + tid + 1;
        row[tid].seq = in->seq;
    }
    for (int m = tid; m < TOK_LAYERS; m += blockDim.x) share[m] = in->share[m];
}

// ---- the experts: picked here, summed in the next graph ----

// k_mv_f32 with four weights a load: blocks (b, row), 8 of W's n_out rows each, n_in a multiple of 128
__device__ __forceinline__ float4 four_w(const float* w, int i) { return ((const float4*) w)[i]; }
__device__ __forceinline__ float4 four_w(const uint16_t* w, int i) {
    const uint2 b = ((const uint2*) w)[i];
    return {__uint_as_float(b.x << 16), __uint_as_float(b.x & 0xFFFF0000u), __uint_as_float(b.y << 16), __uint_as_float(b.y & 0xFFFF0000u)};
}
template <class V>
__global__ void __launch_bounds__(256) k_tok_router(const V* __restrict__ W, const float* __restrict__ x, float* __restrict__ y,
                                                    int n_in, int n_out) {
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31, r = blockIdx.y;
    if (row >= n_out) return;
    const V* w = W + (size_t) row * n_in;
    const float4* v = (const float4*) (x + (size_t) r * n_in);
    float s = 0.0f;
#pragma unroll 4
    for (int i = lane; i < n_in / 4; i += 32) {
        const float4 a = four_w(w, i), b = v[i];
        s = fmaf(a.w, b.w, fmaf(a.z, b.z, fmaf(a.y, b.y, fmaf(a.x, b.x, s))));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (lane == 0) y[(size_t) r * n_out + row] = s;
}

// The `used` best of a router's n (at most 1024) experts, best first, the lower number first among equals: probability or
// logit plus bias, as the host's moe_batch picks them.  256 threads, this one the tid-th of them (a block has as many a row
// of its own arrays, all in step); s_id, s_p: the picks and their probabilities
__device__ __forceinline__ void tok_best(const float* __restrict__ hr, const float* __restrict__ bias, int n, int used,
                                         int on_logits, int* s_id, float* s_p, float* s_b, int* s_i, int tid) {
    float sel[4], pr[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int e = tid + i * 256;
        sel[i] = -INFINITY;
        pr[i] = 0.0f;
        if (e >= n) continue;
        const float x = hr[e];
        pr[i] = 1.0f / (1.0f + expf(-x));
        sel[i] = (on_logits ? x : pr[i]) + bias[e];
    }
    for (int u = 0; u < used; ++u) {
        float b = -INFINITY;
        int at = n;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int e = tid + i * 256;
            if (e < n && (sel[i] > b || (sel[i] == b && e < at))) { b = sel[i]; at = e; }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ob = __shfl_xor_sync(0xffffffffu, b, o);
            const int oa = __shfl_xor_sync(0xffffffffu, at, o);
            if (ob > b || (ob == b && oa < at)) { b = ob; at = oa; }
        }
        if ((tid & 31) == 0) { s_b[tid >> 5] = b; s_i[tid >> 5] = at; }
        __syncthreads();
        b = s_b[0];
        at = s_i[0];
#pragma unroll
        for (int w = 1; w < 8; ++w)
            if (s_b[w] > b || (s_b[w] == b && s_i[w] < at)) { b = s_b[w]; at = s_i[w]; }
        if (at >= n) at = u;   // (a router of NaNs: any expert, but one that exists)
        if ((at & 255) == tid) {
            s_id[u] = at;
            s_p[u] = pr[at >> 8];
            sel[at >> 8] = -INFINITY;
        }
        __syncthreads();
    }
}

// A block a row (256 threads): the row's experts from its router's logits ([T][n]), their weights, and where the GPU has
// them (tab: the layer's slots, -1 none; at: nullptr for those; slots, ram: where each is); then the picks and the latent ([T][m], m a multiple of 4)
// to the host, and its flag last.
// room (or nullptr): room for TOK_OWN experts a row, slot_bytes each.  A tab of -2 - i is the i-th expert of the pinned RAM: the row's first
// ones, as many as the layer's share says, go there (from: where k_tok_fetch reads them, nullptr past the last), the host is told.
// later (or nullptr): those experts' places go there instead of into at
__global__ void __launch_bounds__(256) k_tok_pick(const float* __restrict__ logits, const float* __restrict__ bias,
                                                  const int* __restrict__ tab, const unsigned char* const* __restrict__ slots,
                                                  const unsigned char* const* __restrict__ ram, const int* __restrict__ share,
                                                  const unsigned char* room,
                                                  size_t slot_bytes, const unsigned char** __restrict__ from,
                                                  const unsigned char** __restrict__ at, const unsigned char** __restrict__ later,
                                                  float* __restrict__ wts, int n, int used, float scale, int norm, int on_logits,
                                                  const TokRow* __restrict__ row, const float* __restrict__ lat, int m,
                                                  float* __restrict__ h_lat, TokPub* __restrict__ pub) {
    __shared__ int s_id[TOK_USED], s_i[8], s_at[TOK_USED];
    __shared__ float s_p[TOK_USED], s_b[8], s_sum;
    const int r = blockIdx.x, tid = threadIdx.x;
    tok_best(logits + (size_t) r * n, bias, n, used, on_logits, s_id, s_p, s_b, s_i, tid);
    if (tid == 0) {
        float sum = 0.0f;
        for (int i = 0; i < used; ++i) sum += s_p[i];
        s_sum = fmaxf(sum, 6.103515625e-5f);
    }
    if (tid < used) s_at[tid] = tab[s_id[tid]];
    __syncthreads();
    pub += r;
    int absent = 0, here = 0, before = 0;   // (before: those in the pinned RAM ahead of this thread's pick)
    for (int i = 0; room && i < used; ++i) {
        absent += s_at[i] < 0;
        if (s_at[i] < -1) {
            before += i < tid;
            ++here;
        }
    }
    const int take = min(min(here, TOK_OWN), (absent * *share + 128) >> 8);
    if (tid < used) {
        const int sl = s_at[tid];
        const bool mine = sl < -1 && before < take;
        const size_t to = (size_t) r * TOK_OWN + before, i = (size_t) r * used + tid;
        const unsigned char* own = mine ? room + to * slot_bytes : nullptr;
        at[i] = sl >= 0 ? slots[sl] : later ? nullptr : own;
        if (later) later[i] = own;
        if (mine) from[to] = ram[-2 - sl];
        wts[(size_t) r * used + tid] = (norm ? s_p[tid] / s_sum : s_p[tid]) * scale;
        pub->ids[tid] = s_id[tid];
    }
    if (room && tid >= take && tid < TOK_OWN) from[(size_t) r * TOK_OWN + tid] = nullptr;
    if (tid == 0) {
        unsigned bits = 0;
        for (int i = 0, k = 0; k < take; ++i)
            if (s_at[i] < -1) {
                bits |= 1u << i;
                ++k;
            }
        pub->own = bits;
    }
    const float4* l = (const float4*) (lat + (size_t) r * m);
    float4* hl = (float4*) (h_lat + (size_t) r * m);
    for (int i = tid; i < m / 4; i += 256) hl[i] = l[i];
    __threadfence_system();   // (what the flag announces, before it)
    __syncthreads();
    if (tid == 0) pub->flag = row[r].seq;
}

// k_tok_pick for the rows of a step together, one block of 256 threads a row (2 to TOK_ROWS), with room: the same picks and
// weights, but the layer's share is of its absent experts, each counted once, and those brought in come once for every row
// that picked them, the ones picked by more rows first.  They go to the rows' rooms in turn, for k_tok_fetch.
// last (or nullptr, with later): the first half of them goes to the rooms of the first ahead rows and into later, the others
// to the other rows' and into last: two launches, one after the other
__global__ void __launch_bounds__(TOK_ROWS * 256) k_tok_pick_rows(const float* __restrict__ logits, const float* __restrict__ bias,
                                                  const int* __restrict__ tab, const unsigned char* const* __restrict__ slots,
                                                  const unsigned char* const* __restrict__ ram, const int* __restrict__ share,
                                                  const unsigned char* room,
                                                  size_t slot_bytes, const unsigned char** __restrict__ from,
                                                  const unsigned char** __restrict__ at, const unsigned char** __restrict__ later,
                                                  const unsigned char** __restrict__ last, int ahead,
                                                  float* __restrict__ wts, int n, int used, float scale, int norm, int on_logits,
                                                  const TokRow* __restrict__ row, const float* __restrict__ lat, int m,
                                                  float* __restrict__ h_lat, TokPub* __restrict__ pub) {
    constexpr int NONE = 1 << 30;
    __shared__ int s_id[TOK_ROWS * TOK_USED], s_at[TOK_ROWS * TOK_USED], s_key[TOK_ROWS * TOK_USED], s_i[TOK_ROWS * 8];
    __shared__ float s_p[TOK_ROWS * TOK_USED], s_b[TOK_ROWS * 8], s_sum[TOK_ROWS];
    __shared__ bool s_own[TOK_ROWS * TOK_USED];
    const int R = blockDim.x >> 8, r = threadIdx.x >> 8, tid = threadIdx.x & 255;
    // (the arrays: a row's picks at r * used)
    tok_best(logits + (size_t) r * n, bias, n, used, on_logits, s_id + r * used, s_p + r * used, s_b + r * 8, s_i + r * 8, tid);
    if (tid == 0) {
        float sum = 0.0f;
        for (int i = 0; i < used; ++i) sum += s_p[r * used + i];
        s_sum[r] = fmaxf(sum, 6.103515625e-5f);
    }
    if (tid < used) s_at[r * used + tid] = tab[s_id[r * used + tid]];
    __syncthreads();
    // a thread a pick.  An absent expert's first pick has its place in the order, those of more rows and then the best ranked
    // first; in the pinned RAM or not, it is one of the layer's
    const int p = threadIdx.x, np = R * used;
    int first = p;
    if (p < np) {
        const int e = s_id[p], a = s_at[p];
        int rows = 0;
        for (int q = np - 1; q >= 0; --q)
            if (s_id[q] == e) {
                first = q;
                ++rows;
            }
        s_key[p] = a >= 0 || first != p ? -1 : a == -1 ? NONE : ((R - rows) * used + p % used) * R + p / used;
    }
    __syncthreads();
    int absent = 0, here = 0, before = 0;
    if (p < np || p < R * TOK_OWN)
        for (int q = 0; q < np; ++q) {
            const int k = s_key[q];
            absent += k >= 0;
            here += k >= 0 && k < NONE;
            before += k >= 0 && p < np && k < s_key[first];
        }
    const int take = min(min(here, R * TOK_OWN), (absent * *share + 128) >> 8);
    const int A = last ? ahead : R, half = last ? max((take + 1) / 2, take - (R - A) * TOK_OWN) : take;
    if (p < np) {
        const int sl = s_at[p], pr = p / used, i = p % used;
        const bool mine = sl < -1 && before < take;
        const bool second = before >= half;
        const size_t to = second && last ? (size_t) (A + (before - half) % (R - A)) * TOK_OWN + (before - half) / (R - A)
                                         : (size_t) (before % A) * TOK_OWN + before / A;
        const unsigned char* own = mine ? room + to * slot_bytes : nullptr;
        at[p] = sl >= 0 ? slots[sl] : later ? nullptr : own;
        if (later) later[p] = second ? nullptr : own;
        if (last) last[p] = second ? own : nullptr;
        if (mine && first == p) from[to] = ram[-2 - sl];
        wts[p] = (norm ? s_p[p] / s_sum[pr] : s_p[p]) * scale;
        pub[pr].ids[i] = s_id[p];
        s_own[p] = mine;
    }
    if (p < R * TOK_OWN) {
        const int list = p / TOK_OWN, j = p % TOK_OWN;
        if (list < A ? j * A + list >= half : j * (R - A) + list - A >= take - half) from[p] = nullptr;
    }
    const float4* l = (const float4*) (lat + (size_t) r * m);
    float4* hl = (float4*) (h_lat + (size_t) r * m);
    for (int i = tid; i < m / 4; i += 256) hl[i] = l[i];
    __syncthreads();
    if (tid == 0) {
        unsigned bits = 0;
        for (int i = 0; i < used; ++i) bits |= (unsigned) s_own[r * used + i] << i;
        pub[r].own = bits;
    }
    __threadfence_system();   // (what the flags announce, before them)
    __syncthreads();
    if (tid == 0) pub[r].flag = row[r].seq;
}

// blocks (b, r) of 1024 threads: the experts row r reads from the pinned RAM, `bytes` each, to their places in the VRAM,
// a warp 512 bytes in a row at a time, a thread's next N reads on their way together (few blocks: the other
// multiprocessors are the mixer's meanwhile).
// done (or nullptr): the mixer's flag, written by k_tok_done; if it is there first, late says so to the host
template <int N>
__global__ void __launch_bounds__(1024) k_tok_fetch(const unsigned char* const* __restrict__ from, unsigned char* __restrict__ room, size_t slot_bytes,
                            size_t bytes, const TokRow* __restrict__ row, const unsigned* done, volatile unsigned* late) {
    const size_t i0 = (size_t) blockIdx.x * blockDim.x + threadIdx.x, step = (size_t) gridDim.x * blockDim.x;
    for (int j = 0; j < TOK_OWN; ++j) {
        const size_t p = (size_t) blockIdx.y * TOK_OWN + j;
        const uint4* f = (const uint4*) from[p];
        if (!f) break;
        uint4* to = (uint4*) (room + p * slot_bytes);
        for (size_t i = i0; i * 16 < bytes; i += N * step) {
            uint4 v[N];
#pragma unroll
            for (int k = 0; k < N; ++k)
                if ((i + k * step) * 16 < bytes) v[k] = f[i + k * step];
#pragma unroll
            for (int k = 0; k < N; ++k)
                if ((i + k * step) * 16 < bytes) to[i + k * step] = v[k];
        }
    }
    if (done && i0 == 0 && blockIdx.y == 0 && from[0] && __ldcv(done) == row[0].seq) *late = row[0].seq;
}
__global__ void k_tok_done(const TokRow* __restrict__ row, volatile unsigned* done) { *done = row[0].seq; }

// a block a row: its guess at the next layer's experts, for the host to read them ahead from the file
__global__ void __launch_bounds__(256) k_tok_guess(const float* __restrict__ logits, const float* __restrict__ bias, int n,
                                                   int used, int on_logits, const TokRow* __restrict__ row,
                                                   TokPub* __restrict__ pub) {
    __shared__ int s_id[TOK_USED], s_i[8];
    __shared__ float s_p[TOK_USED], s_b[8];
    const int r = blockIdx.x;
    tok_best(logits + (size_t) r * n, bias, n, used, on_logits, s_id, s_p, s_b, s_i, threadIdx.x);
    if (threadIdx.x < used) pub[r].guess[threadIdx.x] = s_id[threadIdx.x];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) pub[r].gflag = row[0].seq;
}

__device__ __forceinline__ void tok_nap() {
#if defined(NEMO_ON_CPU)
    std::this_thread::yield();
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    __nanosleep(100);
#endif
}

// A block a row (256 threads): out = rms(sum_k wts[k] y_k) * norm over the row's picks, best first.  src: where each one's
// m (at most 1024, a multiple of 4) outputs are, -1 on the GPU (y's row of the pick), else that row of the host's (yh).
// Its graph may be launched before the host has them: it waits until go is the step's number, and says so in held.  The
// host's memory is read past the caches (the layers share src and yh), each trip to it for as much as there is to ask
__global__ void __launch_bounds__(256) k_tok_sum(const TokRow* __restrict__ row, const volatile unsigned* go,
                                                 volatile unsigned* held, const volatile int* src,
                                                 const float* __restrict__ y, const float* yh,
                                                 const float* __restrict__ wts, const float* __restrict__ norm,
                                                 float* __restrict__ out, int used, int m, float eps) {
    __shared__ float red[8];
    __shared__ int s_src[TOK_USED];
    const int r = blockIdx.x, tid = threadIdx.x;
    if (tid == 0) {
        const unsigned want = row[r].seq;
        if (*go != want) {
            if (r == 0) *held = want;
            while (*go != want) tok_nap();
        }
        __threadfence_system();
    }
    __syncthreads();
    const size_t p0 = (size_t) r * used;
    if (tid < used) s_src[tid] = src[p0 + tid];
    __syncthreads();
    const bool on = tid * 4 < m;
    float4 v[TOK_USED];
#pragma unroll
    for (int k = 0; k < TOK_USED; ++k)
        if (on && k < used) {
            const int s = s_src[k];
            v[k] = __ldcv((const float4*) (s < 0 ? y + (p0 + k) * m : yh + (size_t) s * m) + tid);
        }
    float4 a = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int k = 0; k < TOK_USED; ++k)
        if (on && k < used) {
            const float w = wts[p0 + k];
            a.x = fmaf(w, v[k].x, a.x);
            a.y = fmaf(w, v[k].y, a.y);
            a.z = fmaf(w, v[k].z, a.z);
            a.w = fmaf(w, v[k].w, a.w);
        }
    const float q = rsqrtf(tok_sum256(a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w, red) / m + eps);
    if (!on) return;
    const float4 g = ((const float4*) norm)[tid];
    ((float4*) (out + (size_t) r * m))[tid] = {a.x * q * g.x, a.y * q * g.y, a.z * q * g.z, a.w * q * g.w};
}

// k_hc_read for the rows of a step, a block of 1024 threads a row: y = rms(sum_s w[s] streams[s]) * norm.  n (at most 4096)
// a multiple of 4
__global__ void __launch_bounds__(1024) k_tok_read(const float* __restrict__ streams, int S, int n, const float* __restrict__ w,
                                                   const float* __restrict__ norm, float* __restrict__ y, float eps) {
    __shared__ float red[32];
    const int r = blockIdx.x, tid = threadIdx.x, lane = tid & 31;
    const bool on = tid * 4 < n;
    float4 v = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int s = 0; on && s < S; ++s) {
        const float4 x = ((const float4*) (streams + ((size_t) r * S + s) * n))[tid];
        const float c = w[s];
        v.x = fmaf(c, x.x, v.x);
        v.y = fmaf(c, x.y, v.y);
        v.z = fmaf(c, x.z, v.z);
        v.w = fmaf(c, x.w, v.w);
    }
    float q = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
    if (lane == 0) red[tid >> 5] = q;
    __syncthreads();
    q = red[lane];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
    q = rsqrtf(q / n + eps);
    if (!on) return;
    const float4 g = ((const float4*) norm)[tid];
    ((float4*) (y + (size_t) r * n))[tid] = {v.x * q * g.x, v.y * q * g.y, v.z * q * g.z, v.w * q * g.w};
}

// k_hc_write of a + b
__global__ void k_tok_write(float* __restrict__ streams, int S, int n, const float* __restrict__ mix,
                            const float* __restrict__ w, const float* __restrict__ a, const float* __restrict__ b, size_t sst,
                            size_t ust) {
    streams += blockIdx.y * sst;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float u = a[blockIdx.y * ust + i] + b[blockIdx.y * ust + i];
    float old[4];
    for (int s = 0; s < S; ++s) old[s] = streams[(size_t) s * n + i];
    for (int s = 0; s < S; ++s) {
        float v = w[s] * u;
        for (int q = 0; q < S; ++q) v += mix[s * S + q] * old[q];
        streams[(size_t) s * n + i] = v;
    }
}

// n floats to the host's mapped memory, then the flag (a block alone writes it, after the others' last launch: `last`)
__global__ void k_tok_to_host(const float* __restrict__ from, float* __restrict__ to, long n) {
    const long i = ((long) blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i + 4 <= n) *(float4*) (to + i) = *(const float4*) (from + i);
    else
        for (long j = i; j < n; ++j) to[j] = from[j];
}
__global__ void k_tok_flag(const TokRow* __restrict__ row, volatile unsigned* flag) {
    __threadfence_system();
    *flag = row[0].seq;
}

// ---- the recurrence ----

// k_conv_silu for T rows in order, a thread a channel: row t's input is q, k, v's rows t (nq | nk | nv wide)
__global__ void k_tok_conv(const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v, int nq,
                           int nk, float* __restrict__ state, const float* __restrict__ w, float* __restrict__ out, int C,
                           int T, TokSnaps snap) {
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
        out[(size_t) t * C + c] = val / (1.0f + expf(-val));
        if (t < T - 1 && snap.p[t]) {
            float* p = snap.p[t];
            p[c] = s0;
            p[C + c] = s1;
            p[2 * C + c] = s2;
        }
    }
    state[c] = s0;
    state[C + c] = s1;
    state[2 * C + c] = s2;
}

// k_gdp for T rows in order, then its gate and its norm: a block of 256 threads a head, each holding a quarter of a column
// of the state in registers (k_gdp_seq, with k_gdp_prep's work in the same block).  mixed: k_tok_conv's rows
// ([q: H DK | k: R H DK | v: R H DV]).  The same bits as k_gdp, k_mul_silu, k_rms_rows and k_mul one after the other
template <int DK, int DV, int R>
__global__ void __launch_bounds__(4 * DV) k_tok_gdp(const float* __restrict__ mixed, const float* __restrict__ alpha,
                                                    const float* __restrict__ beta_lin, const float* __restrict__ gate,
                                                    const float* __restrict__ dt_b, const float* __restrict__ a,
                                                    const float* __restrict__ norm, float decay_min, float eps,
                                                    float* __restrict__ state, float* __restrict__ out, int H, int T,
                                                    size_t mst, TokSnaps snap) {
    static_assert(DK == 128 && DV == 64, "the sums, warp by warp");
    constexpr int M = DK / 4, NV = (1 + R) * DK;   // (a thread's part of a column; q and the k's)
    __shared__ float s_v[NV], s_red[(1 + R) * 4], s_scal[1 + R], s_o[DV], s_w[8];
    const int h = blockIdx.x, tid = threadIdx.x, lane = tid & 31, j = tid >> 2, part = tid & 3;
    const size_t at = (size_t) h * DK * DV + (size_t) part * DV + j;
    float S[M];
#pragma unroll
    for (int m = 0; m < M; ++m) S[m] = state[at + (size_t) m * 4 * DV];
    const float root = rsqrtf((float) DK);
    for (int t = 0; t < T; ++t, mixed += mst, alpha += H, beta_lin += R * H, gate += H * DV, out += H * DV) {
        // q and the k's, L2-normed
        constexpr int NP = NV / 256;
        float x[NP];
#pragma unroll
        for (int p = 0; p < NP; ++p) {
            const int i = p * 256 + tid;
            x[p] = mixed[(size_t) (i / DK) * H * DK + (size_t) h * DK + i % DK];
            float s = x[p] * x[p];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
            if (lane == 0) s_red[i >> 5] = s;
        }
        if (tid == 0) {
            const float y = alpha[h] + dt_b[h];
            const float sp = y > 20.0f ? y : log1pf(expf(y));
            float g = sp * a[h];
            if (decay_min < 0.0f) g = fminf(fmaxf(g, decay_min), 0.0f);
            s_scal[0] = expf(g);
            for (int r = 0; r < R; ++r) s_scal[1 + r] = 1.0f / (1.0f + expf(-beta_lin[r * H + h]));
        }
        __syncthreads();
#pragma unroll
        for (int p = 0; p < NP; ++p) {
            const int i = p * 256 + tid, u = i / DK, c = i % DK;
            const float* rd = s_red + u * 4;
            const float n = rsqrtf((rd[0] + rd[2]) + (rd[1] + rd[3]) + 1e-6f);
            s_v[u * DK + (c & 3) * M + (c >> 2)] = x[p] * n;
        }
        __syncthreads();
        const float decay = s_scal[0];
#pragma unroll
        for (int m = 0; m < M; ++m) S[m] *= decay;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float* kr = s_v + (1 + r) * DK + part * M;
            float d = 0.0f;
#pragma unroll
            for (int m = 0; m < M; ++m) d += S[m] * kr[m];
            d += __shfl_xor_sync(0xffffffffu, d, 1);
            d += __shfl_xor_sync(0xffffffffu, d, 2);
            const float delta = (mixed[(size_t) H * DK * (1 + R) + (size_t) r * H * DV + (size_t) h * DV + j] - d) * s_scal[1 + r];
#pragma unroll
            for (int m = 0; m < M; ++m) S[m] += kr[m] * delta;
        }
        float o = 0.0f;
        const float* qr = s_v + part * M;
#pragma unroll
        for (int m = 0; m < M; ++m) o += S[m] * qr[m];
        o += __shfl_xor_sync(0xffffffffu, o, 1);
        o += __shfl_xor_sync(0xffffffffu, o, 2);
        if (part == 0) {
            const float g = gate[(size_t) h * DV + j];
            s_o[j] = o * root * (g / (1.0f + expf(-g)));
        }
        __syncthreads();
        const float v = tid < DV ? s_o[tid] : 0.0f;
        const float q = rsqrtf(tok_sum256(v * v, s_w) / DV + eps);
        if (tid < DV) out[(size_t) h * DV + tid] = v * q * norm[(size_t) h * DV + tid];
        if (t < T - 1 && snap.p[t])
#pragma unroll
            for (int m = 0; m < M; ++m) snap.p[t][at + (size_t) m * 4 * DV] = S[m];
        // (tok_sum256's last barrier is past every read of the shared rows the next token writes over)
    }
#pragma unroll
    for (int m = 0; m < M; ++m) state[at + (size_t) m * 4 * DV] = S[m];
}

// ---- the attention, at the positions row[] holds: 16 heads of 256, an indexer of 4 heads of 128 ----

// a block a row (256 threads): the row's key, value and (layer-normed) indexer key into the caches
__global__ void __launch_bounds__(256) k_tok_keys(const float* __restrict__ k, const float* __restrict__ v,
                                                  const float* __restrict__ ik, const float* __restrict__ w,
                                                  const float* __restrict__ b, float ln_eps, __half* __restrict__ K,
                                                  __half* __restrict__ V, __half* __restrict__ IK,
                                                  const TokRow* __restrict__ row) {
    __shared__ float red[8];
    const int r = blockIdx.x, tid = threadIdx.x;
    const size_t p = (size_t) row[r].pos;
    K[p * 256 + tid] = __float2half(k[(size_t) r * 256 + tid]);
    V[p * 256 + tid] = __float2half(v[(size_t) r * 256 + tid]);
    // (k_layernorm's sums over 128 threads: the other warps add zeros)
    const float x = tid < 128 ? ik[(size_t) r * 128 + tid] : 0.0f;
    const float mu = tok_sum256(x, red) / 128;
    const float d = tid < 128 ? x - mu : 0.0f;
    const float q = rsqrtf(tok_sum256(d * d, red) / 128 + ln_eps);
    if (tid < 128) IK[p * 128 + tid] = __float2half(d * q * w[tid] + b[tid]);
}

// the indexer's score of every key up to a row's position, sc[r][p]: k_idx_scores_4 with the keys shared out among
// however many blocks (blockIdx.x) there are.  w: the heads' weights, not yet times `scale`
__global__ void __launch_bounds__(256) k_tok_scores(const float* __restrict__ q, const __half* __restrict__ K,
                                                    const float* __restrict__ w, float scale, float* __restrict__ sc,
                                                    size_t sst, const TokRow* __restrict__ row, int blocks) {
    const int r = blockIdx.y, n = row[r].n, lane = threadIdx.x & 31, i = blockIdx.x * 8 + (threadIdx.x >> 5), W = blocks * 8;
    const int p0 = (int) ((long long) n * i / W), p1 = (int) ((long long) n * (i + 1) / W);
    if (p0 >= p1) return;
    q += (size_t) r * 4 * 128;
    w += (size_t) r * 4;
    sc += (size_t) r * sst;
    float4 qr[4];
#pragma unroll
    for (int h = 0; h < 4; ++h) qr[h] = *(const float4*) (q + h * 128 + lane * 4);
    const float wh = scale * w[lane >> 3];   // (after the folds a lane holds head lane / 8)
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

// (a float's bits in an order an unsigned compare follows, -0 and +0 equal)
__device__ __forceinline__ unsigned tok_key(float f) {
    if (f == 0.0f) f = 0.0f;
    const unsigned u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
// the bin of a histogram of N (N / 256 bins a thread) that holds the need-th highest key, what is still needed in it
template <int N>
__device__ __forceinline__ void tok_bin(const unsigned* hist, unsigned* grp, unsigned need, unsigned* s_bin, unsigned* s_need) {
    constexpr int B = N / 256;
    const int tid = threadIdx.x;
    unsigned g = 0;
#pragma unroll
    for (int i = 0; i < B; ++i) g += hist[N - 1 - tid * B - i];
    grp[tid] = g;
    __syncthreads();
    if (tid == 0) {
        int b = N - 1, t = 0;
        while (t < 255 && grp[t] < need) need -= grp[t++];
        b -= t * B;
        while (b > 0 && hist[b] < need) need -= hist[b--];
        *s_bin = (unsigned) b;
        *s_need = need;
    }
    __syncthreads();
}
// A block a row (256 threads): the k positions with the highest of a row's scores, in order, the lower position first among
// equal scores (what k_topk_keep and k_keep_idx choose).  A row at k positions or fewer reads all of them, -1 after them.
// Without rows (a prompt's tokens, row nullptr) token r reads n0 + r positions
__global__ void __launch_bounds__(256) k_tok_topk(const float* __restrict__ sc, size_t sst, int* __restrict__ idx, int k,
                                                  const TokRow* __restrict__ row, int n0 = 0) {
    const int r = blockIdx.x, n = row ? row[r].n : n0 + r, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    sc += (size_t) r * sst;
    idx += (size_t) r * k;
    if (n <= k) {
        for (int i = tid; i < k; i += 256) idx[i] = i < n ? i : -1;
        return;
    }
    __shared__ unsigned hist[2048], grp[256], s_eq[8], s_on[8], s_bin, s_need, s_out, s_ties;
    // the k-th highest key: its 11 high bits, 11 middle ones, 10 low ones
    unsigned prefix = 0, need = (unsigned) k;
#pragma unroll
    for (int pass = 0; pass < 3; ++pass) {
        const int shift = pass == 0 ? 21 : pass == 1 ? 10 : 0;
        const unsigned mask = pass == 2 ? 1023u : 2047u, above = pass == 0 ? 0u : pass == 1 ? 0xffe00000u : 0xfffffc00u;
        for (int i = tid; i < 2048; i += 256) hist[i] = 0;
        __syncthreads();
        for (int i = tid * 4; i < n; i += 1024) {
            float v[4];
            if (i + 4 <= n) {
                const float4 f = *(const float4*) (sc + i);
                v[0] = f.x; v[1] = f.y; v[2] = f.z; v[3] = f.w;
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j) v[j] = i + j < n ? sc[i + j] : 0.0f;
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const unsigned key = tok_key(v[j]);
                if (i + j < n && (key & above) == prefix) atomicAdd(&hist[(key >> shift) & mask], 1u);
            }
        }
        __syncthreads();
        if (pass == 2) tok_bin<1024>(hist, grp, need, &s_bin, &s_need);
        else tok_bin<2048>(hist, grp, need, &s_bin, &s_need);
        prefix |= s_bin << shift;
        need = s_need;
    }
    // every key above it, and the first `need` of those equal to it
    if (tid == 0) s_out = s_ties = 0;
    __syncthreads();
    for (int c = 0; c < n; c += 1024) {
        const unsigned out0 = s_out, ties0 = s_ties;
        const int i = c + tid * 4;
        unsigned gt = 0, eq = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (i + j >= n) continue;
            const unsigned key = tok_key(sc[i + j]);
            gt |= (unsigned) (key > prefix) << j;
            eq |= (unsigned) (key == prefix) << j;
        }
        // how many equal ones come before this thread's, then how many chosen ones
        const auto before = [&](unsigned mine, unsigned* s_w) {
            unsigned v = mine;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const unsigned u = __shfl_up_sync(0xffffffffu, v, o);
                if (lane >= o) v += u;
            }
            if (lane == 31) s_w[warp] = v;
            __syncthreads();
            v -= mine;
#pragma unroll
            for (int w = 0; w < 8; ++w)
                if (w < warp) v += s_w[w];
            return v;
        };
        unsigned e = ties0 + before((unsigned) __popc(eq), s_eq), on = gt;
#pragma unroll
        for (int j = 0; j < 4; ++j)
            if (eq >> j & 1u) on |= (unsigned) (e++ < need) << j;
        unsigned o = out0 + before((unsigned) __popc(on), s_on);
#pragma unroll
        for (int j = 0; j < 4; ++j)
            if (on >> j & 1u) {
                if (o < (unsigned) k) idx[o] = i + j;
                ++o;
            }
        if (tid == 0) {
            unsigned a = 0, b = 0;
#pragma unroll
            for (int w = 0; w < 8; ++w) { a += s_eq[w]; b += s_on[w]; }
            s_ties = ties0 + a;
            s_out = out0 + b;
        }
        __syncthreads();
    }
}

// The attention of a row over the positions idx names (nullptr: all up to its own), in TOK_SPLITS parts, a block each (a
// warp a head): the softmax's running maximum, its sum so far and the values' weighted sum, k_tok_merge puts the parts
// together.  po: [T][16][TOK_SPLITS][256], pm: [T][16][TOK_SPLITS][2]
constexpr int TOK_SPLITS = 32;
__global__ void __launch_bounds__(512) k_tok_attn(const float* __restrict__ q, const __half* __restrict__ K,
                                                  const __half* __restrict__ V, const int* __restrict__ idx, int k,
                                                  float* __restrict__ po, float* __restrict__ pm,
                                                  const TokRow* __restrict__ row) {
    __shared__ uint4 s_k[8][32], s_v[8][32];
    const int sp = blockIdx.x, r = blockIdx.y, tid = threadIdx.x, h = tid >> 5, lane = tid & 31;
    const int n = idx ? min(k, row[r].n) : row[r].n;
    const int i0 = (int) ((long long) n * sp / TOK_SPLITS), i1 = (int) ((long long) n * (sp + 1) / TOK_SPLITS);
    if (idx) idx += (size_t) r * k;
    const float4* qp = (const float4*) (q + (size_t) r * 4096 + (size_t) h * 256 + lane * 8);
    const float4 qa = qp[0], qb = qp[1];
    float qr[8] = {qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w}, a[8];
#pragma unroll
    for (int d = 0; d < 8; ++d) { qr[d] *= 1.0f / 16.0f; a[d] = 0.0f; }   // (1 / sqrt(256))
    float top = -INFINITY, sum = 0.0f;
    const int of_v = tid >> 8, mine = (tid >> 5) & 7;
    for (int c = i0; c < i1; c += 8) {
        const int m = min(8, i1 - c);
        if (mine < m) {
            const size_t p = (size_t) (idx ? idx[c + mine] : c + mine) * 256 + lane * 8;
            if (of_v) s_v[mine][lane] = *(const uint4*) (V + p);
            else s_k[mine][lane] = *(const uint4*) (K + p);
        }
        __syncthreads();
        for (int j = 0; j < m; ++j) {
            float x[8];
            load8((const __half*) &s_k[j][lane], x);
            float s = 0.0f;
#pragma unroll
            for (int d = 0; d < 8; ++d) s += qr[d] * x[d];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
            const float now = fmaxf(top, s), keep = top == -INFINITY ? 0.0f : expf(top - now), e = expf(s - now);
            load8((const __half*) &s_v[j][lane], x);
#pragma unroll
            for (int d = 0; d < 8; ++d) a[d] = fmaf(a[d], keep, e * x[d]);
            sum = fmaf(sum, keep, e);
            top = now;
        }
        __syncthreads();
    }
    const size_t part = ((size_t) r * 16 + h) * TOK_SPLITS + sp;
    float4 lo, hi;
    lo.x = a[0]; lo.y = a[1]; lo.z = a[2]; lo.w = a[3];
    hi.x = a[4]; hi.y = a[5]; hi.z = a[6]; hi.w = a[7];
    ((float4*) (po + part * 256 + lane * 8))[0] = lo;
    ((float4*) (po + part * 256 + lane * 8))[1] = hi;
    if (lane == 0) { pm[part * 2] = top; pm[part * 2 + 1] = sum; }
}
// block (h, r), 256 threads: head h of row r, out [T][16][256]
__global__ void __launch_bounds__(256) k_tok_merge(const float* __restrict__ po, const float* __restrict__ pm,
                                                   float* __restrict__ out) {
    const size_t part = ((size_t) blockIdx.y * 16 + blockIdx.x) * TOK_SPLITS;
    float top = -INFINITY, sum = 0.0f, a = 0.0f;
    for (int sp = 0; sp < TOK_SPLITS; ++sp) top = fmaxf(top, pm[(part + sp) * 2]);
    for (int sp = 0; sp < TOK_SPLITS; ++sp) {
        const float z = pm[(part + sp) * 2 + 1];
        if (!(z > 0.0f)) continue;   // (a part without positions)
        const float e = expf(pm[(part + sp) * 2] - top);
        sum = fmaf(z, e, sum);
        a = fmaf(po[(part + sp) * 256 + threadIdx.x], e, a);
    }
    out[((size_t) blockIdx.y * 16 + blockIdx.x) * 256 + threadIdx.x] = sum > 0.0f ? a / sum : 0.0f;
}

}   // namespace nemo
