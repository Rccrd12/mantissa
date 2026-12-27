// prompt_tiles.cuh - a prompt's attention and routers on the tensor cores, in halves.
//
// The attention has 16 heads' queries over the one key and value (256) of each position a token reads.  k_attn_scores_16 and k_attn_out_16 (prompt_kernels.cuh) hand each other every score through the VRAM: 128 KB a token, written
// twice and read three times.  Here a block is a token and keeps them: a warp takes 32 positions, their scores a product of
// halves (the keys and values are stored as halves), and adds their values weighted as a second product.  The softmax's largest score
// isn't known before the last position, so the sums are of exp(score - the largest so far) and shrink when it grows.  Only
// the queries and the weights are rounded, to halves.
//
// The routers' weights are BF16 as they came; a token's values go in as two BF16 each, the second what the first leaves out.
//
// tests/nemochonk_prompt_kernels_test.cpp runs the kernels on the CPU.
#pragma once

namespace nemo {

// a [16][16] times b [16][8] of halves, added to c [16][8] in floats: the lane's part of each as mma.sync has them, a's rows
// lane / 4 (words 0, 2) and 8 more (1, 3), columns lane % 4 * 2 and the next (0, 1) and 8 more (2, 3); b's column lane / 4, rows
// as a's columns; c's rows as a's, columns lane % 4 * 2 and the next
#if defined(NEMO_ON_CPU)
__device__ __forceinline__ void mma_f16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    cpu_mma_16(c, a, b0, b1, [](uint32_t u) { return __half2float({(uint16_t) u}); });
}
__device__ __forceinline__ void mma_bf16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    cpu_mma_16(c, a, b0, b1, [](uint32_t u) { return __uint_as_float(u << 16); });
}
__device__ __forceinline__ int zero_again() { return 0; }
__device__ __forceinline__ uint32_t two_halves(float x, float y) {
    return (uint32_t) __half_as_ushort(__float2half(x)) | (uint32_t) __half_as_ushort(__float2half(y)) << 16;
}
#else
__device__ __forceinline__ void mma_f16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void) c; (void) a; (void) b0; (void) b1;   // (tensor_cores(): never launched there)
#endif
}
__device__ __forceinline__ void mma_bf16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void) c; (void) a; (void) b0; (void) b1;
#endif
}
// 0, which the compiler doesn't know: what is read at it is read again each turn, not kept in registers from before the loop
__device__ __forceinline__ int zero_again() {
    int v;
    asm volatile("mov.b32 %0, 0;" : "=r"(v));
    return v;
}
__device__ __forceinline__ uint32_t two_halves(float x, float y) {
    const __half2 h = __floats2half2_rn(x, y);
    return *reinterpret_cast<const uint32_t*>(&h);
}
#endif

// Block t: out [16][256] of the token at n_pos + t positions, which reads idx[0 .. min(n_pos + t, k)) of them:
// softmax over j of scale q[h] . K[idx j], times V[idx j].  qst, ist, ost: a token's step in q, idx and out
__global__ void __launch_bounds__(256) k_attn_tiles(const float* __restrict__ q, const __half* __restrict__ K,
                                                    const __half* __restrict__ V, const int* __restrict__ idx,
                                                    float* __restrict__ out, int n_pos, int k, float scale, size_t qst,
                                                    size_t ist, size_t ost) {
    constexpr int H = 16, D = 256, WARPS = 8, STEP = 32, SUMS = D / 8;
    __shared__ uint4 qs[H][D / 8];
    __shared__ float4 swap[WARPS][32][4];
    __shared__ float top[WARPS][H], total[WARPS][H];
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int cnt = min(n_pos + (int) blockIdx.x, k), steps = (cnt + STEP - 1) / STEP;
    q += blockIdx.x * qst;
    idx += blockIdx.x * ist;
    out += blockIdx.x * ost;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int at = tid + 256 * i;
        const float4 a = *(const float4*) (q + at * 8), b = *(const float4*) (q + at * 8 + 4);
        qs[at >> 5][at & 31] = {two_halves(a.x, a.y), two_halves(a.z, a.w), two_halves(b.x, b.y), two_halves(b.z, b.w)};
    }
    __syncthreads();

    // step s's rows as the lane reads them: a key of each eight positions, and two values of each
    const auto row = [&](int s, int j) { return idx[min(s * STEP + j, cnt - 1)]; };
    const auto find_keys = [&](int s, int (&r)[4]) {
#pragma unroll
        for (int i = 0; i < 4; ++i) r[i] = row(s, 8 * i + g);
    };
    const auto find_values = [&](int s, int (&r)[8]) {
#pragma unroll
        for (int i = 0; i < 8; ++i) r[i] = row(s, (i >> 1) * 8 + 2 * t + (i & 1));
    };
    const auto keys = [&](const int (&r)[4], int b, uint4 (&x)[4]) {   // (dims 32 b on)
#pragma unroll
        for (int i = 0; i < 4; ++i) x[i] = *(const uint4*) (K + (size_t) r[i] * D + b * 32 + t * 8);
    };
    const auto values = [&](const int (&r)[8], int b, uint4 (&x)[4]) {   // (16 positions from 16 (b / 4) on, dims 64 (b % 4) on)
#pragma unroll
        for (int i = 0; i < 4; ++i) x[i] = *(const uint4*) (V + (size_t) r[(b >> 2) * 4 + i] * D + (b & 3) * 64 + g * 8);
    };
    // sum[b * 8 + i]: heads g (0, 1) and g + 8 (2, 3), dims 64 b + 8 n + i of the columns n = 2 t and 2 t + 1
    float sum[SUMS][4], seen[2] = {0.0f, 0.0f}, best[2] = {-1e30f, -1e30f};
#pragma unroll
    for (int a = 0; a < SUMS; ++a)
#pragma unroll
        for (int l = 0; l < 4; ++l) sum[a][l] = 0.0f;
    int kr[4], vr[8];
    uint4 x[4], next[4];
    if (w < steps) {
        find_keys(w, kr);
        keys(kr, 0, next);
    }
#pragma unroll 1
    for (int s = w; s < steps; s += WARPS) {   // (what is read next is asked for before what has come is used)
        const bool more = s + WARPS < steps;
        const int q0 = t + zero_again();
        float c[4][4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int l = 0; l < 4; ++l) c[i][l] = 0.0f;
#pragma unroll
        for (int b = 0; b < 8; ++b) {
#pragma unroll
            for (int i = 0; i < 4; ++i) x[i] = next[i];
            if (b == 6) find_values(s, vr);
            if (b < 7) keys(kr, b + 1, next);
            else values(vr, 0, next);
            const uint4 lo = qs[g][b * 4 + q0], hi = qs[g + 8][b * 4 + q0];
            const uint32_t a0[4] = {lo.x, hi.x, lo.y, hi.y}, a1[4] = {lo.z, hi.z, lo.w, hi.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) mma_f16(c[i], a0, x[i].x, x[i].y);
#pragma unroll
            for (int i = 0; i < 4; ++i) mma_f16(c[i], a1, x[i].z, x[i].w);
        }
        float m[2] = {-1e30f, -1e30f};
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                c[i][l] = s * STEP + 8 * i + 2 * t + (l & 1) < cnt ? c[i][l] * scale : -INFINITY;
                m[l >> 1] = fmaxf(m[l >> 1], c[i][l]);
            }
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            m[u] = fmaxf(m[u], __shfl_xor_sync(0xffffffffu, m[u], 1));
            m[u] = fmaxf(m[u], __shfl_xor_sync(0xffffffffu, m[u], 2));
        }
        if (m[0] > best[0] || m[1] > best[1]) {
            float f[2];
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                m[u] = fmaxf(m[u], best[u]);
                f[u] = expf(best[u] - m[u]);
                best[u] = m[u];
                seen[u] *= f[u];
            }
#pragma unroll
            for (int a = 0; a < SUMS; ++a)
#pragma unroll
                for (int l = 0; l < 4; ++l) sum[a][l] *= f[l >> 1];
        }
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                c[i][l] = expf(c[i][l] - best[l >> 1]);
                seen[l >> 1] += c[i][l];
            }
#pragma unroll
        for (int b = 0; b < 8; ++b) {
#pragma unroll
            for (int i = 0; i < 4; ++i) x[i] = next[i];
            if (b == 6 && more) find_keys(s + WARPS, kr);
            if (b < 7) values(vr, b + 1, next);
            else if (more) keys(kr, 0, next);
            const int r = b >> 2 << 1;
            const uint32_t a[4] = {two_halves(c[r][0], c[r][1]), two_halves(c[r][2], c[r][3]),
                                   two_halves(c[r + 1][0], c[r + 1][1]), two_halves(c[r + 1][2], c[r + 1][3])};
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const auto pair = [&](const uint4& p, const uint4& n) {   // (dim i of two positions)
                    const uint32_t u = i < 2 ? p.x : i < 4 ? p.y : i < 6 ? p.z : p.w, v = i < 2 ? n.x : i < 4 ? n.y : i < 6 ? n.z : n.w;
                    return __byte_perm(u, v, i & 1 ? 0x7632 : 0x5410);
                };
                mma_f16(sum[(b & 3) * 8 + i], a, pair(x[0], x[1]), pair(x[2], x[3]));
            }
        }
    }

    // the warps' sums at one largest score, over the sum of the weights
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        seen[u] += __shfl_xor_sync(0xffffffffu, seen[u], 1);
        seen[u] += __shfl_xor_sync(0xffffffffu, seen[u], 2);
        if (t == 0) { top[w][g + 8 * u] = best[u]; total[w][g + 8 * u] = seen[u]; }
    }
    __syncthreads();
    float f[2];
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        float most = top[0][g + 8 * u], all = 0.0f;
#pragma unroll
        for (int i = 1; i < WARPS; ++i) most = fmaxf(most, top[i][g + 8 * u]);
#pragma unroll
        for (int i = 0; i < WARPS; ++i) all += total[i][g + 8 * u] * expf(top[i][g + 8 * u] - most);
        f[u] = expf(best[u] - most) / all;
    }
#pragma unroll
    for (int a = 0; a < SUMS; ++a)
#pragma unroll
        for (int l = 0; l < 4; ++l) sum[a][l] *= f[l >> 1];
    // each time a warp gives another half of its columns and adds the same warp's to the other half: 4 are left to it, summed
#pragma unroll
    for (int half = SUMS / 2, bit = WARPS / 2; bit > 0; half >>= 1, bit >>= 1) {
        const bool upper = (w & bit) != 0;
#pragma unroll
        for (int from = 0; from < half; from += 4) {
            __syncthreads();   // (the ones before are read)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float(&lo)[4] = sum[from + i], (&hi)[4] = sum[from + i + half];
                swap[w][lane][i] = upper ? float4{lo[0], lo[1], lo[2], lo[3]} : float4{hi[0], hi[1], hi[2], hi[3]};
            }
            __syncthreads();
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float4 y = swap[w ^ bit][lane][i];
                const float add[4] = {y.x, y.y, y.z, y.w};
#pragma unroll
                for (int l = 0; l < 4; ++l) sum[from + i][l] = (upper ? sum[from + i + half][l] : sum[from + i][l]) + add[l];
            }
        }
    }
#pragma unroll
    for (int l = 0; l < 4; ++l)
        *(float4*) (out + (g + (l >> 1) * 8) * D + (w >> 1) * 64 + (2 * t + (l & 1)) * 8 + (w & 1) * 4) = {sum[0][l], sum[1][l], sum[2][l], sum[3][l]};
}

// y [T][n_out] = x [T][N] W^T, W [n_out][N] in BF16: block (r, t) has 128 rows of W from 128 r on and 128 tokens from 128 t on,
// side by side in its memory KC columns at a time, a warp the sums of 64 of the tokens with 32 of the rows.  The next columns
// are on their way while it adds these
template <int N>
__global__ void __launch_bounds__(256) k_router_tiles(const uint16_t* __restrict__ W, const float* __restrict__ x,
                                                      float* __restrict__ y, int n_out, int T) {
    constexpr int SIDE = 128, KC = 32;
    static_assert(N % KC == 0);
    __shared__ uint4 xs[2][SIDE][KC / 8], ws[SIDE][KC / 8];
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int t0 = blockIdx.y * SIDE, r0 = blockIdx.x * SIDE, tw = (w >> 2) * 64, rw = (w & 3) * 32;
    float4 px[4];
    uint4 pw[2];
    const auto load = [&](int c) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int at = tid + 256 * i, r = t0 + (at >> 3);
            px[i] = r < T ? *(const float4*) (x + (size_t) r * N + c + (at & 7) * 4) : float4{0.0f, 0.0f, 0.0f, 0.0f};
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int at = tid + 256 * i, r = r0 + (at >> 2);
            pw[i] = r < n_out ? *(const uint4*) (W + (size_t) r * N + c + (at & 3) * 8) : uint4{0u, 0u, 0u, 0u};
        }
    };
    float acc[4][4][4];   // [16 tokens][8 rows]
#pragma unroll
    for (int m = 0; m < 4; ++m)
#pragma unroll
        for (int n = 0; n < 4; ++n)
#pragma unroll
            for (int l = 0; l < 4; ++l) acc[m][n][l] = 0.0f;
    load(0);
#pragma unroll 1
    for (int c = 0; c < N; c += KC) {
        __syncthreads();   // (the columns before are read)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int at = tid + 256 * i;
            const float v[4] = {px[i].x, px[i].y, px[i].z, px[i].w};
            uint32_t hi[4], lo[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                hi[k] = (__float_as_uint(v[k]) + 0x8000u) >> 16;
                lo[k] = (__float_as_uint(v[k] - __uint_as_float(hi[k] << 16)) + 0x8000u) >> 16;
            }
            uint2 *a = (uint2*) xs[0][at >> 3], *b = (uint2*) xs[1][at >> 3];
            a[at & 7] = {hi[0] | hi[1] << 16, hi[2] | hi[3] << 16};
            b[at & 7] = {lo[0] | lo[1] << 16, lo[2] | lo[3] << 16};
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) ws[(tid + 256 * i) >> 2][tid & 3] = pw[i];
        if (c + KC < N) load(c + KC);
        __syncthreads();
        // (a lane: eight of the 32 columns, four a product)
        uint4 b[4];
#pragma unroll
        for (int n = 0; n < 4; ++n) b[n] = ws[rw + n * 8 + g][t];
#pragma unroll
        for (int part = 0; part < 2; ++part)
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const uint4 u = xs[part][tw + m * 16 + g][t], v = xs[part][tw + m * 16 + g + 8][t];
                const uint32_t a0[4] = {u.x, v.x, u.y, v.y}, a1[4] = {u.z, v.z, u.w, v.w};
#pragma unroll
                for (int n = 0; n < 4; ++n) mma_bf16(acc[m][n], a0, b[n].x, b[n].y);
#pragma unroll
                for (int n = 0; n < 4; ++n) mma_bf16(acc[m][n], a1, b[n].z, b[n].w);
            }
    }
#pragma unroll
    for (int m = 0; m < 4; ++m)
#pragma unroll
        for (int n = 0; n < 4; ++n)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = t0 + tw + m * 16 + g + h * 8, col = r0 + rw + n * 8 + t * 2;
                if (row < T && col < n_out) *(float2*) (y + (size_t) row * n_out + col) = {acc[m][n][h * 2], acc[m][n][h * 2 + 1]};
            }
}

}   // namespace nemo
