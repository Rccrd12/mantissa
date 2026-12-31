// src/gemma4/prompt_attn.cuh - a prompt pass's attention over the FP16 KV cache, on tensor cores.
//
// A block takes 32 query columns that share a KV head (its hb query heads x 32 / hb tokens) and a warp 64 of the
// head's dims.  A warp keeps its slice of the queries in registers and copies its slice of the keys and values
// itself (cp.async), 16 keys a step, always the next step's while it computes this one's: nothing waits for the memory
// but the first step.  One pass over the keys, with an online softmax: only the scores' partial sums (one a warp) and
// the weights cross warps.  Shared memory is 32 KB for a head of 256, three blocks an SM on the GeForce cards' 100 KB.
//
// The numbers are k_attn's (gemma4_main.cu): scale 1, a query as two FP16 halves (q = hi + lo: Gemma 4's scores reach
// the hundreds, where one FP16 query moves them by tenths); position p in slot p % ring, causal, and with a window only
// the last `window` positions.  What needs FP32 sums has them: hi's products and the values' sum over the steps.  With
// F16 the rest, lo's products (4,096 times smaller) and a step's 16 weighted values (FP16 weights already), are FP16
// sums, which a GeForce card's tensor cores do twice as fast.
//
// MLA's attention in its latent space (DeepSeek 2, GLM-4.7-Flash) is the same kernel with DR > 0: the values are the
// keys' latent rows, copied once, and DR rope dims that all the heads share join the scores (a few warps take 16 each).
//
// A decode pass (DEC) has a few queries and the whole conversation as keys: one block a KV head would leave most of the
// GPU idle, so its keys are split over blocks (grid z), each writing its partial sums for a merge.  What the queries
// share is still read once: a full layer's K and V go by in one pass of the memory, not one a head and token.
//
// The kernel is written over a few primitives (the tensor core product, the asynchronous copy) so that
// prompt_attn_test.cpp can run it without a GPU.  mma.sync m16n8k16 and cp.async need sm_80: an older build's kernel
// traps, and attn_prompt() never launches it there.
#pragma once
#include <cstdint>

#if defined(__CUDACC__)
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#endif

namespace g4pa {

constexpr int NQ = 32;   // query columns a block
constexpr int CH = 16;   // keys a step
constexpr int DW = 64;   // dims a warp
constexpr int NBUF = 3;  // a warp's K / V tiles: the step's two and the next one's, in turn

#if defined(__CUDACC__)
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
#define G4PA_SM80 1
#else
#define G4PA_SM80 0
#endif
// C[16][8] += A[16][16] B[16][8], FP16 in, FP32 sums.  With gid = lane / 4 and tig = lane % 4 a lane holds
// c = C[gid][2 tig, + 1], C[gid + 8][same]; a = A[gid][2 tig, + 1], A[gid + 8][same], A[gid][2 tig + 8, + 9],
// A[gid + 8][same]; b = B[2 tig, + 1][gid], B[2 tig + 8, + 9][gid]
__device__ __forceinline__ void mma(float* c, const uint32_t* a, const uint32_t* b) {
#if G4PA_SM80
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    __trap();
#endif
}
// C[16][8] = A[16][16] B[16][8] + C with FP16 sums, two a register as a's and b's: c = C[gid][2 tig, + 1], C[gid + 8][same].
// Twice as fast as FP32 sums on a GeForce card, whose tensor cores do those at half their rate
__device__ __forceinline__ void mma16(uint32_t* c, const uint32_t* a, const uint32_t* b) {
#if G4PA_SM80
    const uint32_t c0 = c[0], c1 = c[1];
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%8,%9};\n"
                 : "=r"(c[0]), "=r"(c[1])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(c0), "r"(c1));
#else
    __trap();
#endif
}
// 16 bytes from the GPU's memory to shared memory, not waited for; zeros when !valid
__device__ __forceinline__ void copy16(void* smem, const void* gmem, bool valid) {
#if G4PA_SM80
    const unsigned sa = (unsigned) __cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sa), "l"(gmem), "r"(valid ? 16 : 0));
#else
    __trap();
#endif
}
__device__ __forceinline__ void copy_commit() {   // the copies since the last commit are a group (maybe an empty one)
#if G4PA_SM80
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}
__device__ __forceinline__ void copy_wait2() {    // every group but the last two has landed
#if G4PA_SM80
    asm volatile("cp.async.wait_group 2;\n" ::);
#endif
}
__device__ __forceinline__ uint32_t h2_bits(float a, float b) {   // a in the low half
    const __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ float2 h2_floats(uint32_t u) { return __half22float2(*reinterpret_cast<const __half2*>(&u)); }
#endif

template <int W, int DR = 0>
struct Smem {
    uint16_t kv[NBUF][W][CH * DW];   // FP16 bits, the rows' 16-byte pieces swizzled (at())
    float part[W][NQ][CH];           // each warp's share of the scores; the weights then take the first one's place
    float alpha[NQ];                 // the factor the sums so far take in this step; at the end 1 / the weights' sum
    uint16_t rope[NBUF][DR > 0 ? DR / 16 : 1][DR > 0 ? CH * 16 : 1];   // the rope keys, 16 dims a warp
};

// rows of floats by token and head: p[token * tok + head * head_ + d]
struct RowsIn { const float* p; size_t tok, head; };
struct RowsOut { float* p; size_t tok, head; };

// a decode pass's keys over n blocks: split z's sums at part[((token * Hq + head) * n + z) * (D + 2)] - the values', then
// the largest score they are scaled to and the weights' sum (0: no key).  pos (null: 0) is added to pos0 on the device, as
// a graph replayed at other positions needs; keys past `last` are not read (the MTP drafter's queries are past the
// model's last position; below 0, it counts from *pos); scale multiplies the queries
struct Dec {
    float* part = nullptr;
    const int* pos = nullptr;
    int n = 1, last = 0x7fffffff;
    float scale = 1.0f;
};
constexpr float kStepScale = 1.0f / 16;   // the weights of an FP16 step: its 16 values' sum is then in FP16's range
constexpr int kSplitKeys = 64;   // keys a split at least
__device__ __forceinline__ int split_keys(int len, int n) {   // ... and how many: whole steps
    const int k = (len + n - 1) / n;
    return k <= kSplitKeys ? kSplitKeys : (k + CH - 1) / CH * CH;
}

// where (key, dim) of a tile is: the row's pieces of 8 values XORed by the key, so that a tensor core's 32 loads, by
// key (K) or by dim (V), never meet in a bank
__device__ __forceinline__ int at(int key, int dim) {
    return key * DW + (((dim >> 3) ^ (key & 7)) << 3) + (dim & 7);
}

// q, out: T tokens x Hq heads x D; K, V [ring][Hk][D]; grid: ceil(T / (32 / hb)) x Hq / hb, hb a power of two that
// divides Hq / Hk, x dec.n in a decode pass; blocks of D / 2 threads.  sinks: one more score a head, with no value (null: none).  DR > 0 (one KV
// head): V is not read, the values are K's rows; q2 (rows of DR) . K2 [ring][DR] joins the scores.
template <int D, int DR = 0, bool F16 = true, bool DEC = false>
__global__ void __launch_bounds__(D / 2, D == 256 ? 3 : 1)
    k_prompt_attn(RowsIn q, const uint16_t* __restrict__ K, const uint16_t* __restrict__ V, RowsOut out, int T, int Hq,
                  int Hk, int hb, int pos0, int window, int ring, const float* __restrict__ sinks, RowsIn q2,
                  const uint16_t* __restrict__ K2, Dec dec = Dec()) {
    STRATA_PDL_ENTRY();
    constexpr int W = D / DW, PER = CH / W;   // warps (and threads a row of the softmax); keys a thread of it
    static_assert(D % DW == 0 && (W == 1 || W == 2 || W == 4 || W == 8), "heads of 64, 128, 256 or 512");
    static_assert(!(F16 && DEC), "a decode pass's sums are FP32");
    static_assert(DR % 16 == 0 && DR / 16 <= W, "a warp takes at most 16 rope dims");
    extern __shared__ __align__(16) unsigned char smem[];
    Smem<W, DR>& S = *reinterpret_cast<Smem<W, DR>*>(smem);
    const int tb = NQ / hb, t0 = blockIdx.x * tb, nt = min(tb, T - t0), h0 = blockIdx.y * hb, kh = h0 / (Hq / Hk);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, gid = lane >> 2, tig = lane & 3, dim0 = warp * DW;
    if constexpr (DEC)
        if (dec.pos) {
            pos0 += *dec.pos;
            if (dec.last < 0) dec.last += *dec.pos;
        }
    int hi = pos0 + t0 + nt - 1, lo = window > 0 ? max(0, pos0 + t0 - window + 1) : 0;   // the keys' positions
    if constexpr (DEC) {
        hi = min(hi, dec.last);
        const int per = split_keys(hi - lo + 1, dec.n);
        lo += (int) blockIdx.z * per;
        hi = min(hi, lo + per - 1);
    }
    const int steps = hi >= lo ? (hi - lo) / CH + 1 : 0, slot0 = lo % ring;

    // this warp's dims of the queries: rows 16 m + gid and + 8, as the products' A.  All of them asked of the memory before
    // the first is waited for: one at a time they took a decode pass longer than its keys
    const bool rope_warp = DR > 0 && warp < DR / 16;
    float2 qx[2][4][4], rx[2][4];
    auto fetch = [&](const RowsIn& from, int m, int d0, auto&& each) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int r = 16 * m + gid + 8 * j, t = min(r / hb, nt - 1);   // (past the last token: zeros, below)
            const float* x = from.p + (size_t) (t0 + t) * from.tok + (size_t) (h0 + r % hb) * from.head + d0 + 2 * tig;
            each(x, j);
        }
    };
#pragma unroll
    for (int m = 0; m < 2; ++m) {
        fetch(q, m, dim0, [&](const float* x, int j) {
#pragma unroll
            for (int k = 0; k < 8; ++k) qx[m][k >> 1][j + 2 * (k & 1)] = *reinterpret_cast<const float2*>(x + 8 * k);
        });
        if constexpr (DR > 0)
            if (rope_warp)
                fetch(q2, m, 16 * warp, [&](const float* x, int j) {
#pragma unroll
                    for (int k = 0; k < 2; ++k) rx[m][j + 2 * k] = *reinterpret_cast<const float2*>(x + 8 * k);
                });
    }
    auto halves = [&](const float2* x, int m, uint32_t* fh, uint32_t* fl) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const bool ok = (16 * m + gid + 8 * (i & 1)) / hb < nt;
            const float sc = DEC ? dec.scale : 1.0f, a = ok ? x[i].x * sc : 0.0f, b = ok ? x[i].y * sc : 0.0f;
            const uint32_t h = h2_bits(a, b);
            const float2 f = h2_floats(h);
            fh[i] = h;
            fl[i] = h2_bits(a - f.x, b - f.y);
        }
    };
    uint32_t qh[2][4][4], ql[2][4][4], rh[2][4], rl[2][4];
#pragma unroll
    for (int m = 0; m < 2; ++m) {
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) halves(qx[m][kk], m, qh[m][kk], ql[m][kk]);
        if constexpr (DR > 0)
            if (rope_warp) halves(rx[m], m, rh[m], rl[m]);
    }
    float acc[2][8][4];
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[m][j][0] = acc[m][j][1] = acc[m][j][2] = acc[m][j][3] = 0.0f;

    // copy j into tile j % 3: step c's keys are copy 2 c and its values 2 c + 1, or both copy c (DR > 0).  Past the last
    // step an empty group
    auto copy = [&](const uint16_t* src, int j, int c) {
        if (c < steps) {
            uint16_t* dst = S.kv[j % NBUF][warp];
#pragma unroll
            for (int i = lane; i < CH * (DW / 8); i += 32) {
                const int key = i >> 3, d = (i & 7) * 8, o = c * CH + key;
                const bool ok = lo + o <= hi;
                int sl = ok ? slot0 + o : 0;
                if (sl >= ring) sl -= ring;   // (the keys of a block are at most ring: once round)
                copy16(dst + at(key, d), src + ((size_t) sl * Hk + kh) * D + dim0 + d, ok);
            }
            if constexpr (DR > 0) {
                if (rope_warp) {   // (16 keys x 2 pieces: one a lane)
                    const int key = lane >> 1, d = (lane & 1) * 8, o = c * CH + key;
                    const bool ok = lo + o <= hi;
                    int sl = ok ? slot0 + o : 0;
                    if (sl >= ring) sl -= ring;
                    copy16(&S.rope[j % NBUF][warp][key * 16 + d], K2 + (size_t) sl * DR + 16 * warp + d, ok);
                }
            }
        }
        copy_commit();
    };

    // the softmax's row of this thread, its largest score and sum so far
    const int row = tid / W, sub = tid % W, row_t = row / hb, qp = pos0 + t0 + row_t,
              klo = window > 0 ? qp - window + 1 : 0;
    float r_max = -INFINITY, r_sum = 0.0f;

    copy(K, 0, 0);
    copy(DR > 0 ? K : V, 1, DR > 0 ? 1 : 0);
    for (int c = 0; c < steps; ++c) {
        const int jk = DR > 0 ? c : 2 * c, jv = DR > 0 ? c : 2 * c + 1;   // this step's copies
        copy(K, jk + 2, DR > 0 ? c + 2 : c + 1);   // (into the tile of the last step's values)
        copy_wait2();                              // this step's keys are here
        __syncwarp();
        {
            const uint16_t* kt = S.kv[jk % NBUF][warp];
            float sc[2][2][4];
            uint32_t sl[2][2][2] = {};   // (F16: lo's part)
#pragma unroll
            for (int i = 0; i < 16; ++i) sc[i >> 3][(i >> 2) & 1][i & 3] = 0.0f;
            auto low = [&](int m, int n, const uint32_t* a, const uint32_t* b) {
                if constexpr (F16) mma16(sl[m][n], a, b);
                else mma(sc[m][n], a, b);
            };
#pragma unroll
            for (int kk = 0; kk < 4; ++kk)
#pragma unroll
                for (int n = 0; n < 2; ++n) {
                    uint32_t b[2];
                    b[0] = *reinterpret_cast<const uint32_t*>(kt + at(8 * n + gid, 16 * kk + 2 * tig));
                    b[1] = *reinterpret_cast<const uint32_t*>(kt + at(8 * n + gid, 16 * kk + 2 * tig + 8));
#pragma unroll
                    for (int m = 0; m < 2; ++m) {
                        mma(sc[m][n], qh[m][kk], b);
                        low(m, n, ql[m][kk], b);
                    }
                }
            if constexpr (DR > 0) {
                if (rope_warp) {
                    const uint16_t* rt = S.rope[jk % NBUF][warp];
#pragma unroll
                    for (int n = 0; n < 2; ++n) {
                        uint32_t b[2];
                        b[0] = *reinterpret_cast<const uint32_t*>(rt + (8 * n + gid) * 16 + 2 * tig);
                        b[1] = *reinterpret_cast<const uint32_t*>(rt + (8 * n + gid) * 16 + 2 * tig + 8);
#pragma unroll
                        for (int m = 0; m < 2; ++m) {
                            mma(sc[m][n], rh[m], b);
                            low(m, n, rl[m], b);
                        }
                    }
                }
            }
#pragma unroll
            for (int m = 0; m < 2; ++m)
#pragma unroll
                for (int n = 0; n < 2; ++n) {
                    float* p = &S.part[warp][16 * m + gid][8 * n + 2 * tig];
                    if constexpr (F16) {
                        const float2 l0 = h2_floats(sl[m][n][0]), l1 = h2_floats(sl[m][n][1]);
                        sc[m][n][0] += l0.x;
                        sc[m][n][1] += l0.y;
                        sc[m][n][2] += l1.x;
                        sc[m][n][3] += l1.y;
                    }
                    p[0] = sc[m][n][0];
                    p[1] = sc[m][n][1];
                    p[8 * CH] = sc[m][n][2];
                    p[8 * CH + 1] = sc[m][n][3];
                }
        }
        __syncthreads();
        if constexpr (DR == 0) copy(V, jv + 2, c + 1);   // (into the tile of this step's keys)
        {
            float x[PER], mx = r_max;
#pragma unroll
            for (int j = 0; j < PER; ++j) {
                const int cell = sub * PER + j, kp = lo + c * CH + cell;
                float s = 0.0f;
#pragma unroll
                for (int w = 0; w < W; ++w) s += S.part[w][row][cell];
                x[j] = row_t < nt && kp <= qp && kp >= klo && (!DEC || kp <= hi) ? s : -INFINITY;
                mx = fmaxf(mx, x[j]);
            }
#pragma unroll
            for (int o = 1; o < W; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < PER; ++j) {
                const float e = x[j] > -INFINITY ? expf(x[j] - mx) : 0.0f;
                S.part[0][row][sub * PER + j] = F16 ? e * kStepScale : e;
                sum += e;
            }
#pragma unroll
            for (int o = 1; o < W; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            const float a = r_max > -INFINITY ? expf(r_max - mx) : 0.0f;
            r_sum = r_sum * a + sum;
            r_max = mx;
            if (sub == 0) S.alpha[row] = a;
        }
        __syncthreads();
        uint32_t p[2][4];
        float al[2][2];
#pragma unroll
        for (int m = 0; m < 2; ++m) {
            const float* w = &S.part[0][16 * m + gid][2 * tig];
            p[m][0] = h2_bits(w[0], w[1]);
            p[m][1] = h2_bits(w[8 * CH], w[8 * CH + 1]);
            p[m][2] = h2_bits(w[8], w[9]);
            p[m][3] = h2_bits(w[8 * CH + 8], w[8 * CH + 9]);
            al[m][0] = S.alpha[16 * m + gid];
            al[m][1] = S.alpha[16 * m + gid + 8];
        }
        __syncthreads();   // (the weights are read: the next step's scores may go there)
        copy_wait2();      // this step's values are here
        __syncwarp();
        {
            const uint16_t* vt = S.kv[jv % NBUF][warp];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int d = 8 * j + gid;
                uint32_t b[2];
                b[0] = (uint32_t) vt[at(2 * tig, d)] | (uint32_t) vt[at(2 * tig + 1, d)] << 16;
                b[1] = (uint32_t) vt[at(2 * tig + 8, d)] | (uint32_t) vt[at(2 * tig + 9, d)] << 16;
#pragma unroll
                for (int m = 0; m < 2; ++m) {
                    float2 s0 = make_float2(0.0f, 0.0f), s1 = s0;   // (F16: the step's sums)
                    if constexpr (F16) {
                        uint32_t st[2] = {0, 0};
                        mma16(st, p[m], b);
                        s0 = h2_floats(st[0]);
                        s1 = h2_floats(st[1]);
                    }
                    acc[m][j][0] = acc[m][j][0] * al[m][0] + s0.x;
                    acc[m][j][1] = acc[m][j][1] * al[m][0] + s0.y;
                    acc[m][j][2] = acc[m][j][2] * al[m][1] + s1.x;
                    acc[m][j][3] = acc[m][j][3] * al[m][1] + s1.y;
                    if constexpr (!F16) mma(acc[m][j], p[m], b);
                }
            }
        }
        __syncwarp();   // (the values are read: the next copy goes there)
    }
    if constexpr (DEC) {
        if (dec.part) {
            auto to = [&](int r) {
                return dec.part + (((size_t) (t0 + r / hb) * Hq + h0 + r % hb) * dec.n + blockIdx.z) * (D + 2);
            };
            if (sub == 0 && row_t < nt) *reinterpret_cast<float2*>(to(row) + D) = make_float2(r_max, r_sum);
#pragma unroll
            for (int m = 0; m < 2; ++m)
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int r = 16 * m + gid + 8 * i;
                    if (r / hb >= nt) continue;
                    float* o = to(r) + dim0 + 2 * tig;
#pragma unroll
                    for (int j = 0; j < 8; ++j) *reinterpret_cast<float2*>(o + 8 * j) = make_float2(acc[m][j][2 * i], acc[m][j][2 * i + 1]);
                }
            return;
        }
    }
    if (sub == 0) {
        float f = r_sum > 0.0f ? 1.0f / r_sum : 0.0f;
        if (sinks && r_max > -INFINITY) {
            const float sk = sinks[h0 + row % hb], mn = fmaxf(r_max, sk), a = expf(r_max - mn);
            f = a / (r_sum * a + expf(sk - mn));
        }
        S.alpha[row] = F16 ? f * (1.0f / kStepScale) : f;
    }
    __syncthreads();
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int r = 16 * m + gid + 8 * i, t = r / hb;
            if (t >= nt) continue;
            const float f = S.alpha[r];
            float* o = out.p + (size_t) (t0 + t) * out.tok + (size_t) (h0 + r % hb) * out.head + dim0 + 2 * tig;
#pragma unroll
            for (int j = 0; j < 8; ++j)
                *reinterpret_cast<float2*>(o + 8 * j) = make_float2(acc[m][j][2 * i] * f, acc[m][j][2 * i + 1] * f);
        }
}

}  // namespace g4pa
