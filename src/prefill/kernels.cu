// src/prefill/kernels.cu - see include/strata/prefill/kernels.hpp.
#include "strata/prefill/kernels.hpp"
#include "strata/kernels/mrope.hpp"
#include "strata/kernels/router_top10.hpp"
#include "strata/prefill/failure.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cstdint>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace strata::prefill {
namespace {

// The sizes are compile-time per model, so the index arithmetic stays constant division: one variant per qwen4exp
// geometry the engine runs (set_geometry picks it).  HC (4 streams) and S (the GDN state, 128) are common to both.
constexpr int HC = 4, S = 128;
struct GeoQwen38 {   // Qwen3.8-Flash-Next: the sizes every kernel here was written for
    static constexpr int N = 2560, LR = 320, HK = 16, HV = 48, C = 2 * S * HK + S * HV, QH = 24, FF = 640, SFF = 640;
};
struct GeoQwen4 {    // Qwen4 35B-A3B
    static constexpr int N = 2048, LR = 256, HK = 16, HV = 32, C = 2 * S * HK + S * HV, QH = 16, FF = 512, SFF = 512;
};
static_assert(GeoQwen38::C == 10240 && GeoQwen4::C == 8192, "GDN conv channels");
int g_variant = 0;   // 0: GeoQwen38, 1: GeoQwen4 (set_geometry)
template <class F> void with_geo(F&& f) {
    if (g_variant == 1) f(GeoQwen4{});
    else f(GeoQwen38{});
}
#define PF_GEO                                                                                                        \
    [[maybe_unused]] constexpr int N = G::N, D = G::N * HC, LR = G::LR, HK = G::HK, HV = G::HV, C = G::C,          \
                                   QH = G::QH, FF = G::FF, SFF = G::SFF;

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
__device__ __forceinline__ uint16_t bf(float f) {
    uint32_t u = __float_as_uint(f);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ uint16_t hf(float f) { return __half_as_ushort(__float2half_rn(f)); }
// block-wide sum for blockDim.x <= 1024, result broadcast
__device__ float block_sum(float v, float* sh) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) sh[w] = v;
    __syncthreads();
    const int nw = (blockDim.x + 31) >> 5;
    float t = (threadIdx.x < nw) ? sh[threadIdx.x] : 0.0f;
    if (w == 0) t = warp_sum(t);
    if (threadIdx.x == 0) sh[0] = t;
    __syncthreads();
    return sh[0];
}
// A failed launch (an allocation, most of the time) ends this request, not the process: the reason is thrown and
// the caller turns it into an error for the request (include/strata/prefill/failure.hpp).
void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "prefill %s: %s\n", what, cudaGetErrorString(e));
        strata::prefill::fail(std::string("prefill ") + what + ": " + cudaGetErrorString(e));
    }
}
unsigned blocks_for(int64_t n, int t = 256) { return (unsigned) ((n + t - 1) / t); }

// ---------------------------------------------------------------- hyper-connection
template <class G>
__global__ void gr_norm_kernel(const float* __restrict__ R, const float* __restrict__ w, float eps,
                               float* __restrict__ xn, uint16_t* __restrict__ xn16) {
    PF_GEO
    __shared__ float sh[32];
    const int64_t row = blockIdx.x;                 // t * 4 + c
    const int c = (int) (row % HC);
    const float* r = R + row * N;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < N; d += blockDim.x) ss += r[d] * r[d];
    const float rs = rsqrtf(block_sum(ss, sh) / (float) N + eps);
    for (int d = threadIdx.x; d < N; d += blockDim.x) {
        const float v = r[d] * rs * w[c * N + d];
        xn[row * N + d] = v;
        xn16[row * N + d] = bf(v);
    }
}
// F-1: the row scale only (and the BF16 image); gr_mix_r_kernel recomputes r * rs * w itself, in the same order,
// so the FP32 copy of the normalized rows (T x 10240 floats) is neither written nor read
template <class G>
__global__ void gr_norm_rs_kernel(const float* __restrict__ R, const float* __restrict__ w, float eps,
                                  float* __restrict__ rs_out, uint16_t* __restrict__ xn16) {
    PF_GEO
    __shared__ float sh[32];
    const int64_t row = blockIdx.x;                 // t * 4 + c
    const int c = (int) (row % HC);
    const float* r = R + row * N;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < N; d += blockDim.x) ss += r[d] * r[d];
    const float rs = rsqrtf(block_sum(ss, sh) / (float) N + eps);
    if (threadIdx.x == 0) rs_out[row] = rs;
    for (int d = threadIdx.x; d < N; d += blockDim.x) xn16[row * N + d] = bf(r[d] * rs * w[c * N + d]);
}
template <class G>
__global__ void gr_mix_r_kernel(const float* __restrict__ R, const float* __restrict__ rs, const float* __restrict__ w,
                                const float* __restrict__ g, float* __restrict__ mixed, uint16_t* __restrict__ mixed16,
                                int64_t T, uint16_t* __restrict__ mixed_h) {
    PF_GEO
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * N) return;
    const int64_t t = i / N, d = i % N;
    float s = 0.0f;
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        const int64_t j = t * D + c * N + d;
        const float x = R[j] * rs[t * HC + c] * w[c * N + d];   // gr_norm_kernel's value, bit for bit
        s = fmaf(x, sigm(g[j]), s);
    }
    s /= (float) HC;
    mixed[i] = s;
    if (mixed16) mixed16[i] = bf(s);
    if (mixed_h) mixed_h[i] = hf(s);
}
// F-2: gr_write_kernel for one row (t, c), then gr_norm_rs_kernel's reduction over it with the next half's norm
// weights - the same thread-to-element mapping (256 threads, stride 256) and block_sum, so rs and the BF16 image are
// the same bits, and R is not read back
template <class G>
__global__ void __launch_bounds__(256) gr_write_norm_rs_kernel(float* __restrict__ R, const float* __restrict__ bo,
                                                               const float* __restrict__ inj, int64_t inj_ld,
                                                               const float* __restrict__ w, float eps,
                                                               float* __restrict__ rs_out, uint16_t* __restrict__ xn16) {
    PF_GEO
    __shared__ float sh[32];
    const int64_t row = blockIdx.x;                 // t * 4 + c
    const int64_t t = row / HC;
    const int c = (int) (row % HC);
    float* r = R + row * N;
    const float sc = 2.0f * sigm(inj[t * inj_ld + c] / (float) HC);
    constexpr int GRW_PER = (N + 255) / 256;
    float v[GRW_PER];
    float ss = 0.0f;
    int k = 0;
#pragma unroll
    for (int d = threadIdx.x; d < N; d += 256, ++k) {
        const float x = fmaf(bo[t * N + d], sc, r[d]);
        r[d] = x;
        v[k] = x;
        ss += x * x;
    }
    const float rs = rsqrtf(block_sum(ss, sh) / (float) N + eps);
    if (threadIdx.x == 0) rs_out[row] = rs;
    k = 0;
#pragma unroll
    for (int d = threadIdx.x; d < N; d += 256, ++k) xn16[row * N + d] = bf(v[k] * rs * w[c * N + d]);
}
// The hyper-connection read's up projection (lo16 x w_up^T: BF16 in, FP32 sums over K = hc_lr) with gr_mix_r as its
// epilogue, so `gated` (T x 4 n_embd floats, 134 MB for a 4,096-token chunk of Qwen4) is neither written by the GEMM nor
// read back by the mix: gr_mix_r reads R and `gated` at close to the card's bandwidth already, so only fewer bytes make
// the read faster.  Strata's gr_upmix_cuda_kernel (src/prefill/kernels.cu of github.com/Niko1221/Strata, MIT), made a
// template of the geometry.  A block: 128 tokens x 32 columns x the 4 streams (128 output columns), K staged in 32-deep
// slices (cp.async, double-buffered), 8 warps of 32 tokens x 16 columns x 4 streams on mma.m16n8k16 (ldmatrix); a lane
// then holds its (token, column) pairs for all 4 streams, and the mix runs in registers in gr_mix_r_kernel's order
// (x_c = R * rs * w; s = fmaf(x_c, sigm(g_c), s); s / 4) with the BF16 and FP16 images.  Where cuBLAS's up GEMM sums K
// in the same order, `mixed` is the pair's bits (Strata: CUDA 13.3 on an RTX 5090 from 33 tokens); pf_hc_gdn_parity
// checks it on the card it runs on, and MANTISSA_HC_UPMIX picks.
constexpr int UC_BM = 128, UC_BD = 32;   // tokens, columns a stream
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800   // cp.async, bf16 mma: the kernel is empty before sm_80
constexpr int UC_KC = 32, UC_LD = UC_KC + 8;   // k a slice, a staged row
__device__ __forceinline__ void uc_pf_l2(const float* p) { asm volatile("prefetch.global.L2 [%0];" ::"l"(p)); }
__device__ __forceinline__ void uc_cp16(void* s, const void* g) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((unsigned) __cvta_generic_to_shared(s)), "l"(g));
}
__device__ __forceinline__ void uc_ldm4(unsigned (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((unsigned) __cvta_generic_to_shared(p)));
}
__device__ __forceinline__ void uc_mma(float (&d)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#endif
template <class G>
__global__ void __launch_bounds__(256, 2) gr_upmix_kernel(const uint16_t* __restrict__ lo16, const uint16_t* __restrict__ wu,
                                                          const float* __restrict__ R, const float* __restrict__ rs,
                                                          const float* __restrict__ w, float* __restrict__ mixed,
                                                          uint16_t* __restrict__ mixed16, uint16_t* __restrict__ mixed_h,
                                                          int64_t T) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    PF_GEO
    static_assert(HC == 4 && (N % UC_BD) == 0 && (LR % UC_KC) == 0, "gr_upmix_kernel geometry");
    union UpSmem {
        struct {
            __align__(16) uint16_t sA[UC_BM][UC_LD];       // 10,240 B
            __align__(16) uint16_t sB[HC * UC_BD][UC_LD];  // 10,240 B
        } g[2];                                            // 40,960 B
        struct {
            __align__(16) float sR[UC_BM][UC_BD];          // 16,384 B (XOR-swizzled float4: q ^ (r & 7))
            __align__(16) float sRs[UC_BM][HC];            //  2,048 B
            __align__(16) float sW[HC][UC_BD];             //    512 B
            __align__(16) uint8_t pad_[1536];              // to 20,480 B, the size of g[buf]
        } ep[2];                                           // 40,960 B
        struct {
            __align__(16) float sF[UC_BM][UC_BD];          // 16,384 B (XOR-swizzled float4: q ^ (r & 7))
            __align__(16) uint16_t sO[2][UC_BM][UC_BD];    // 16,384 B (XOR-swizzled uint4: q ^ (r & 3))
        } out;                                             // 32,768 B
    };
    static_assert(sizeof(UpSmem) == sizeof(uint16_t) * 2 * (UC_BM + HC * UC_BD) * UC_LD, "ep/out fit inside g[2]");
    __shared__ UpSmem sm;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp >> 1, wn = warp & 1;
    // the column tile varies fastest: the blocks in flight share a token tile (its lo16 rows stay in L2)
    const int64_t t0 = (int64_t) blockIdx.y * UC_BM;
    const int d0 = blockIdx.x * UC_BD;
    // the epilogue's R rows (128 tokens x 4 streams x 128 bytes) asked into L2 now, so they arrive under the GEMM
    for (int i = tid; i < UC_BM * HC; i += 256) {
        const int64_t t = t0 + (i >> 2);
        if (t < T) uc_pf_l2(R + t * D + (i & 3) * N + d0);
    }
    auto stage = [&](int kc, int buf) {
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int i = tid + k * 256;
            const int r = i >> 2, q = i & 3;
            const int64_t t = t0 + r < T ? t0 + r : T - 1;   // the last tile's missing rows read a real row, unused
            uc_cp16(&sm.g[buf].sA[r][q * 8], lo16 + t * LR + kc * UC_KC + q * 8);
            uc_cp16(&sm.g[buf].sB[r][q * 8], wu + ((int64_t) (r >> 5) * N + d0 + (r & 31)) * LR + kc * UC_KC + q * 8);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    auto stage_R = [&](int c, int buf) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int i = tid + k * 256;
            const int r = i >> 3, q = i & 7;
            const int64_t t = t0 + r < T ? t0 + r : T - 1;
            uc_cp16(&sm.ep[buf].sR[r][(q ^ (r & 7)) << 2], R + t * D + c * N + d0 + (q << 2));
        }
    };
    auto stage_rs_w = [&](int buf) {
        if (tid < UC_BM) {
            const int64_t t = t0 + tid < T ? t0 + tid : T - 1;
            uc_cp16(&sm.ep[buf].sRs[tid][0], rs + t * HC);
        } else if (tid < UC_BM + HC * (UC_BD / 4)) {
            const int j = tid - UC_BM;
            const int c = j >> 3, q = j & 7;
            uc_cp16(&sm.ep[buf].sW[c][q << 2], w + c * N + d0 + (q << 2));
        }
    };
    float acc[2][HC][2][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int c = 0; c < HC; ++c)
#pragma unroll
            for (int s = 0; s < 2; ++s)
#pragma unroll
                for (int i = 0; i < 4; ++i) acc[mt][c][s][i] = 0.0f;
    constexpr int NK = LR / UC_KC;
    constexpr int INIT_BUF = ((NK - 1) & 1) ^ 1;
    stage(0, 0);
    for (int kc = 0; kc < NK; ++kc) {
        const int buf = kc & 1;
        asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();
        if (kc + 1 < NK) {
            stage(kc + 1, buf ^ 1);
        } else {
            // R[c = 0], rs and w into the free half while the last K slice computes
            stage_R(0, buf ^ 1);
            stage_rs_w(buf ^ 1);
            asm volatile("cp.async.commit_group;\n" ::);
        }
#pragma unroll
        for (int ks = 0; ks < UC_KC / 16; ++ks) {
            unsigned a[2][4];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) uc_ldm4(a[mt], &sm.g[buf].sA[wm * 32 + mt * 16 + (lane & 15)][ks * 16 + (lane >> 4) * 8]);
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                unsigned b[4];   // b[0..1]: columns 0-7 of this warp's 16, b[2..3]: 8-15 (k 0-7, 8-15 each)
                uc_ldm4(b, &sm.g[buf].sB[c * UC_BD + wn * 16 + (lane & 7) + ((lane >> 4) << 3)][ks * 16 + ((lane >> 3) & 1) * 8]);
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    uc_mma(acc[mt][c][0], a[mt], b[0], b[1]);
                    uc_mma(acc[mt][c][1], a[mt], b[2], b[3]);
                }
            }
        }
    }
    // the epilogue, R[c] double-buffered, in gr_mix_r_kernel's order
    float smv[2][2][2][2];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int s = 0; s < 2; ++s) { smv[mt][h][s][0] = 0.0f; smv[mt][h][s][1] = 0.0f; }
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        const int rbuf = INIT_BUF ^ (c & 1);
        asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();
        if (c + 1 < HC) {
            stage_R(c + 1, rbuf ^ 1);
            asm volatile("cp.async.commit_group;\n" ::);
        }
        float2 w2_reg[2];
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int col = wn * 16 + s * 8 + (lane & 3) * 2;
            w2_reg[s] = *reinterpret_cast<const float2*>(&sm.ep[INIT_BUF].sW[c][col]);
        }
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int r = wm * 32 + mt * 16 + (lane >> 2) + h * 8;
                const float rsc = sm.ep[INIT_BUF].sRs[r][c];
#pragma unroll
                for (int s = 0; s < 2; ++s) {
                    const int col = wn * 16 + s * 8 + (lane & 3) * 2;
                    const int sw_col = (((col >> 2) ^ (r & 7)) << 2) | (col & 3);
                    const float2 r2 = *reinterpret_cast<const float2*>(&sm.ep[rbuf].sR[r][sw_col]);
                    const float x0 = r2.x * rsc * w2_reg[s].x, x1 = r2.y * rsc * w2_reg[s].y;   // gr_mix_r_kernel's order
                    smv[mt][h][s][0] = fmaf(x0, sigm(acc[mt][c][s][h * 2 + 0]), smv[mt][h][s][0]);
                    smv[mt][h][s][1] = fmaf(x1, sigm(acc[mt][c][s][h * 2 + 1]), smv[mt][h][s][1]);
                }
            }
    }
    __syncthreads();   // every read of ep[] before out[] reuses the shared memory
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r = wm * 32 + mt * 16 + (lane >> 2) + h * 8;
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                const int col = wn * 16 + s * 8 + (lane & 3) * 2;
                const float v0 = smv[mt][h][s][0] / (float) HC;
                const float v1 = smv[mt][h][s][1] / (float) HC;
                if (mixed) {
                    const int sw_f = (((col >> 2) ^ (r & 7)) << 2) | (col & 3);
                    *reinterpret_cast<float2*>(&sm.out.sF[r][sw_f]) = make_float2(v0, v1);
                }
                const int sw_o = (((col >> 3) ^ (r & 3)) << 3) | (col & 7);
                if (mixed16) *reinterpret_cast<uint32_t*>(&sm.out.sO[0][r][sw_o]) = (uint32_t) bf(v0) | ((uint32_t) bf(v1) << 16);
                if (mixed_h) *reinterpret_cast<uint32_t*>(&sm.out.sO[1][r][sw_o]) = (uint32_t) hf(v0) | ((uint32_t) hf(v1) << 16);
            }
        }
    __syncthreads();
    if (mixed) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int i = tid + k * 256;
            const int r = i >> 3, q = i & 7;
            const int64_t t = t0 + r;
            if (t < T)
                *reinterpret_cast<float4*>(mixed + t * N + d0 + (q << 2)) =
                    *reinterpret_cast<const float4*>(&sm.out.sF[r][(q ^ (r & 7)) << 2]);
        }
    }
    if (mixed16 || mixed_h) {
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int i = tid + k * 256;
            const int r = i >> 2, q = i & 3;
            const int64_t t = t0 + r;
            if (t < T) {
                const int sw_o = (q ^ (r & 3)) << 3;
                if (mixed16)
                    *reinterpret_cast<uint4*>(mixed16 + t * N + d0 + (q << 3)) = *reinterpret_cast<const uint4*>(&sm.out.sO[0][r][sw_o]);
                if (mixed_h)
                    *reinterpret_cast<uint4*>(mixed_h + t * N + d0 + (q << 3)) = *reinterpret_cast<const uint4*>(&sm.out.sO[1][r][sw_o]);
            }
        }
    }
#endif
}
__global__ void gr_silu_kernel(const float* __restrict__ lo, uint16_t* __restrict__ lo16, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float x = lo[i] / (float) HC;
    lo16[i] = bf(x / (1.0f + __expf(-x)));
}
template <class G>
__global__ void gr_mix_kernel(const float* __restrict__ xn, const float* __restrict__ g, float* __restrict__ mixed,
                              uint16_t* __restrict__ mixed16, int64_t T, uint16_t* __restrict__ mixed_h) {
    PF_GEO
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * N) return;
    const int64_t t = i / N, d = i % N;
    float s = 0.0f;
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        const int64_t j = t * D + c * N + d;
        s = fmaf(xn[j], sigm(g[j]), s);
    }
    s /= (float) HC;
    mixed[i] = s;
    if (mixed16) mixed16[i] = bf(s);
    if (mixed_h) mixed_h[i] = hf(s);
}
template <class G>
__global__ void gr_write_kernel(float* __restrict__ R, const float* __restrict__ bo, const float* __restrict__ inj,
                                int64_t inj_ld, int64_t T) {
    PF_GEO
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * D) return;
    const int64_t t = i / D, c = (i % D) / N, d = i % N;
    R[i] = fmaf(bo[t * N + d], 2.0f * sigm(inj[t * inj_ld + c] / (float) HC), R[i]);
}
template <class G>
__global__ void gr_broadcast_kernel(const float* __restrict__ e, float* __restrict__ R, int64_t T) {
    PF_GEO
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * D) return;
    const int64_t t = i / D, d = i % N;
    R[i] = e[t * N + d];
}

// ---------------------------------------------------------------- GDN
template <class G>
__global__ void gdn_gates_kernel(const float* __restrict__ ab, const float* __restrict__ dt,
                                 const float* __restrict__ ssm_a, float* __restrict__ gate, float* __restrict__ beta,
                                 int64_t T) {
    PF_GEO
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * HV) return;
    const int64_t t = i / HV, h = i % HV;
    const float v = ab[t * 2 * HV + h] + dt[h];
    gate[i] = (v > 20.0f ? v : log1pf(__expf(v))) * ssm_a[h];
    beta[i] = sigm(ab[t * 2 * HV + HV + h]);
}
// one thread per channel, walks the chunk; then a second kernel normalises
template <class G>
__global__ void gdn_conv_kernel(float* __restrict__ hist, const float* __restrict__ qkv, const float* __restrict__ w,
                                float* __restrict__ h, int64_t T) {
    PF_GEO
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float v0 = hist[c * 3], v1 = hist[c * 3 + 1], v2 = hist[c * 3 + 2];
    const float w0 = w[c * 4], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    for (int64_t t = 0; t < T; ++t) {
        const float x = qkv[t * C + c];
        const float s = v0 * w0 + v1 * w1 + v2 * w2 + x * w3;
        h[t * C + c] = s / (1.0f + __expf(-s));
        v0 = v1; v1 = v2; v2 = x;
    }
    hist[c * 3] = v0; hist[c * 3 + 1] = v1; hist[c * 3 + 2] = v2;
}
// C-3: the same 4-tap causal conv, tiled over tokens: thread (c, tile) reads its tile's 3 predecessors from the
// chunk (or the history before it) instead of carrying them - the conv reads inputs, not its own outputs, so the
// tiles are independent. The same expression per element (so the same bits); the history is written afterwards.
constexpr int CONV_TILE = 64;
template <class G>
__global__ void gdn_conv_tiled_kernel(const float* __restrict__ hist, const float* __restrict__ qkv,
                                      const float* __restrict__ w, float* __restrict__ h, int64_t T) {
    PF_GEO
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int64_t t0 = (int64_t) blockIdx.y * CONV_TILE;
    if (t0 >= T) return;
    const int64_t t1 = t0 + CONV_TILE < T ? t0 + CONV_TILE : T;
    auto input = [&](int64_t t) -> float { return t >= 0 ? qkv[t * C + c] : hist[c * 3 + (int) (t + 3)]; };
    float v0 = input(t0 - 3), v1 = input(t0 - 2), v2 = input(t0 - 1);
    const float w0 = w[c * 4], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    for (int64_t t = t0; t < t1; ++t) {
        const float x = qkv[t * C + c];
        const float s = v0 * w0 + v1 * w1 + v2 * w2 + x * w3;
        h[t * C + c] = s / (1.0f + __expf(-s));
        v0 = v1; v1 = v2; v2 = x;
    }
}
// gdn_conv_tiled_kernel with gdn_l2_kernel folded in: a block is one head's 128 channels, so a q/k block normalises
// its tile's rows itself (the same warp sums added in the same order: the same bits) and the chunk's q/k part is not
// read and written a second time. MANTISSA_GDN_CONV_L2=0: the two kernels.
template <class G>
__global__ void __launch_bounds__(128) gdn_conv_tiled_l2_kernel(const float* __restrict__ hist, const float* __restrict__ qkv,
                                                                const float* __restrict__ w, float* __restrict__ h,
                                                                int64_t T, float eps) {
    PF_GEO
    static_assert(S == 128, "gdn_conv_tiled_l2_kernel: a block is one head");
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t t0 = (int64_t) blockIdx.y * CONV_TILE;
    if (t0 >= T) return;
    const int n = (int) (t0 + CONV_TILE < T ? CONV_TILE : T - t0);
    auto input = [&](int64_t t) -> float { return t >= 0 ? qkv[t * C + c] : hist[c * 3 + (int) (t + 3)]; };
    float v0 = input(t0 - 3), v1 = input(t0 - 2), v2 = input(t0 - 1);
    const float w0 = w[c * 4], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    float y[CONV_TILE];
#pragma unroll
    for (int k = 0; k < CONV_TILE; ++k) {
        y[k] = 0.0f;
        if (k < n) {
            const float x = qkv[(t0 + k) * C + c];
            const float s = v0 * w0 + v1 * w1 + v2 * w2 + x * w3;
            y[k] = s / (1.0f + __expf(-s));
            v0 = v1; v1 = v2; v2 = x;
        }
    }
    if (blockIdx.x >= 2 * HK) {   // v channels: no norm
#pragma unroll
        for (int k = 0; k < CONV_TILE; ++k)
            if (k < n) h[(t0 + k) * C + c] = y[k];
        return;
    }
    __shared__ float part[CONV_TILE][4];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int k = 0; k < CONV_TILE; ++k) {
        const float sq = warp_sum(y[k] * y[k]);
        if (lane == 0) part[k][warp] = sq;
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < CONV_TILE; ++k)
        if (k < n) {
            const float ss = part[k][0] + part[k][1] + part[k][2] + part[k][3];
            h[(t0 + k) * C + c] = y[k] * rsqrtf(ss + eps);
        }
}
// the history after the chunk: its last three inputs (the older history where the chunk is shorter than 3)
template <class G>
__global__ void gdn_conv_hist_kernel(float* __restrict__ hist, const float* __restrict__ qkv, int64_t T) {
    PF_GEO
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float v[3];
    for (int k = 0; k < 3; ++k) {
        const int64_t t = T - 3 + k;
        v[k] = t >= 0 ? qkv[t * C + c] : hist[c * 3 + (int) (t + 3)];
    }
    hist[c * 3] = v[0]; hist[c * 3 + 1] = v[1]; hist[c * 3 + 2] = v[2];
}
template <class G>
__global__ void gdn_l2_kernel(float* __restrict__ h, float eps) {
    PF_GEO
    // block (t, head) over the 32 q/k heads, 128 threads
    const int64_t t = blockIdx.y;
    const int head = blockIdx.x;
    float* x = h + t * C + head * S;
    const float v = x[threadIdx.x];
    float sq = warp_sum(v * v);
    __shared__ float part[4];
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = sq;
    __syncthreads();
    const float ss = part[0] + part[1] + part[2] + part[3];
    x[threadIdx.x] = v * rsqrtf(ss + eps);
}
constexpr int RG = 4, RPG = S / RG;
template <class G>
__global__ void __launch_bounds__(S * RG) gdn_rec_kernel(float* __restrict__ state, const float* __restrict__ h,
                                                         const float* __restrict__ gate,
                                                         const float* __restrict__ beta, const float* __restrict__ z,
                                                         const float* __restrict__ gamma, float eps,
                                                         float* __restrict__ y, uint16_t* __restrict__ y16, int64_t T) {
    PF_GEO
    __shared__ float sk[S], sq[S], red[RG][S], wsum[16];
    const int head = blockIdx.x, col = threadIdx.x, rg = threadIdx.y, tid = rg * S + col;
    const int qh = head % HK;
    float s[RPG];
    float* base = state + ((size_t) (rg * RPG) * HV + head) * S + col;
    const size_t rs = (size_t) HV * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * rs];
    const float g_col = gamma[col];
    for (int64_t t = 0; t < T; ++t) {
        const float* ht = h + t * C;
        __syncthreads();
        if (tid < S) { sq[tid] = ht[qh * S + tid]; sk[tid] = ht[HK * S + qh * S + tid]; }
        __syncthreads();
        const float g = __expf(gate[t * HV + head]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
        red[rg][col] = kv;
        __syncthreads();
        const float kv_col = red[0][col] + red[1][col] + red[2][col] + red[3][col];
        const float delta = (ht[2 * HK * S + head * S + col] - g * kv_col) * beta[t * HV + head];
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
            o = fmaf(s[r], sq[rg * RPG + r], o);
        }
        __syncthreads();
        red[rg][col] = o;
        __syncthreads();
        float oc = 0.0f, sp = 0.0f;
        if (rg == 0) {
            oc = (red[0][col] + red[1][col] + red[2][col] + red[3][col]) * rsqrtf((float) S);
            sp = oc * oc;
        }
        sp = warp_sum(sp);
        if ((tid & 31) == 0) wsum[tid >> 5] = sp;
        __syncthreads();
        if (rg == 0) {
            const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
            const float v = oc * rsqrtf(ss / (float) S + eps) * g_col * sigm(z[t * HV * S + head * S + col]);
            y[t * HV * S + head * S + col] = v;
            y16[t * HV * S + head * S + col] = hf(v);
        }
    }
#pragma unroll
    for (int r = 0; r < RPG; ++r) base[r * rs] = s[r];
}

// D-2: the recurrence with the value columns split over 4 blocks per head (4x the blocks of the kernel above, a
// quarter of its threads per __syncthreads), and the output norm - the only step that couples the head's columns -
// in its own kernel. Per column the same arithmetic in the same order (the 4 row-group partial sums added as
// red[0] + red[1] + red[2] + red[3]; the norm's warp sums over the same 32-column warps): the same bits.
constexpr int CB = 32, NCB = S / CB;
template <class G>
__global__ void __launch_bounds__(CB * RG) gdn_rec_cols_kernel(float* __restrict__ state, const float* __restrict__ h,
                                                                const float* __restrict__ gate,
                                                                const float* __restrict__ beta,
                                                                float* __restrict__ oc_out, int64_t T) {
    PF_GEO
    __shared__ float sk[S], sq[S], red[RG][CB];
    const int head = blockIdx.x / NCB, cb = blockIdx.x % NCB;
    const int c = threadIdx.x, rg = threadIdx.y, tid = rg * CB + c, col = cb * CB + c;
    const int qh = head % HK;
    float s[RPG];
    float* base = state + ((size_t) (rg * RPG) * HV + head) * S + col;
    const size_t rs = (size_t) HV * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * rs];
    for (int64_t t = 0; t < T; ++t) {
        const float* ht = h + t * C;
        __syncthreads();
        if (tid < S) { sq[tid] = ht[qh * S + tid]; sk[tid] = ht[HK * S + qh * S + tid]; }
        __syncthreads();
        const float g = __expf(gate[t * HV + head]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
        red[rg][c] = kv;
        __syncthreads();
        const float kv_col = red[0][c] + red[1][c] + red[2][c] + red[3][c];
        const float delta = (ht[2 * HK * S + head * S + col] - g * kv_col) * beta[t * HV + head];
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
            o = fmaf(s[r], sq[rg * RPG + r], o);
        }
        __syncthreads();
        red[rg][c] = o;
        __syncthreads();
        if (rg == 0) oc_out[t * HV * S + head * S + col] = (red[0][c] + red[1][c] + red[2][c] + red[3][c]) * rsqrtf((float) S);
    }
#pragma unroll
    for (int r = 0; r < RPG; ++r) base[r * rs] = s[r];
}
template <class G>
__global__ void __launch_bounds__(S) gdn_out_norm_kernel(const float* __restrict__ z, const float* __restrict__ gamma,
                                                         float eps, float* __restrict__ y, uint16_t* __restrict__ y16) {
    PF_GEO
    __shared__ float wsum[4];
    const int64_t t = blockIdx.x;
    const int head = blockIdx.y, col = threadIdx.x;
    const size_t at = (size_t) t * HV * S + (size_t) head * S + col;
    const float oc = y[at];
    float sp = warp_sum(oc * oc);
    if ((col & 31) == 0) wsum[col >> 5] = sp;
    __syncthreads();
    const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
    const float v = oc * rsqrtf(ss / (float) S + eps) * gamma[col] * sigm(z[t * HV * S + head * S + col]);
    y[at] = v;
    y16[at] = hf(v);
}

// Strata's faster GDN recurrences (src/prefill/kernels.cu of github.com/Niko1221/Strata, MIT; its gdn_rec_parity checks
// the bits).  Per value head and column, the same arithmetic in the same order as gdn_rec_cols_kernel: the same bits.
//
// gdn_rec_cols_pipe_kernel: gdn_rec_cols_kernel with the next token's q/k rows, v, gate and beta loaded into registers
// while this token computes.
template <class G>
__global__ void __launch_bounds__(CB * RG) gdn_rec_cols_pipe_kernel(float* __restrict__ state, const float* __restrict__ h,
                                                                      const float* __restrict__ gate,
                                                                      const float* __restrict__ beta,
                                                                      float* __restrict__ oc_out, int64_t T) {
    PF_GEO
    constexpr int NT = CB * RG, LPT = S / NT;   // threads, q/k rows loaded per thread
    __shared__ float sk[S], sq[S], red[RG][CB];
    const int head = blockIdx.x / NCB, cb = blockIdx.x % NCB;
    const int c = threadIdx.x, rg = threadIdx.y, tid = rg * CB + c, col = cb * CB + c;
    const int qh = head % HK;
    float s[RPG];
    float* base = state + ((size_t) (rg * RPG) * HV + head) * S + col;
    const size_t rs = (size_t) HV * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * rs];
    float nq[LPT], nk[LPT], nv = 0.0f, ng = 0.0f, nb = 0.0f;
    auto fetch = [&](int64_t t) {
        const float* ht = h + t * C;
#pragma unroll
        for (int u = 0; u < LPT; ++u) { nq[u] = ht[qh * S + tid + u * NT]; nk[u] = ht[HK * S + qh * S + tid + u * NT]; }
        nv = ht[2 * HK * S + head * S + col];
        ng = gate[t * HV + head];
        nb = beta[t * HV + head];
    };
    if (T > 0) fetch(0);
    for (int64_t t = 0; t < T; ++t) {
        float cq[LPT], ck[LPT];
#pragma unroll
        for (int u = 0; u < LPT; ++u) { cq[u] = nq[u]; ck[u] = nk[u]; }
        const float cv = nv, cg = ng, cbt = nb;
        __syncthreads();
#pragma unroll
        for (int u = 0; u < LPT; ++u) { sq[tid + u * NT] = cq[u]; sk[tid + u * NT] = ck[u]; }
        __syncthreads();
        if (t + 1 < T) fetch(t + 1);
        const float g = __expf(cg);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
        red[rg][c] = kv;
        __syncthreads();
        const float kv_col = red[0][c] + red[1][c] + red[2][c] + red[3][c];
        const float delta = (cv - g * kv_col) * cbt;
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
            o = fmaf(s[r], sq[rg * RPG + r], o);
        }
        __syncthreads();
        red[rg][c] = o;
        __syncthreads();
        if (rg == 0) oc_out[t * HV * S + head * S + col] = (red[0][c] + red[1][c] + red[2][c] + red[3][c]) * rsqrtf((float) S);
    }
#pragma unroll
    for (int r = 0; r < RPG; ++r) base[r * rs] = s[r];
}
// gdn_rec_kh_kernel: one thread for the value heads that share a key head (head % HK: column c of heads qh, qh + HK, ...,
// row group rg).  The cols kernels spend their time in shared memory, not in arithmetic: every thread of a warp needs the
// same q and k values per token, and a warp receives one such broadcast value per clock.  Here each q/k value a thread
// loads feeds every value head of its key head, and a token's k row goes into registers once for both of its uses.  The
// inputs come in blocks of GDN_TB tokens, copied to shared memory by cp.async while the block before computes, and the
// two cross-row-group sums have arrays of their own, so a token takes 2 __syncthreads instead of 5.  HK * NCB blocks
// (64) instead of HV * NCB; it pays where all of them are resident at once (gdn_keyhead_ok).
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
#define MANTISSA_GDN_CP_ASYNC 0   // (never launched there, see gdn_keyhead_ok)
#else
#define MANTISSA_GDN_CP_ASYNC 1
#endif
__device__ __forceinline__ void gdn_cp4(float* smem, const float* gmem) {
#if MANTISSA_GDN_CP_ASYNC
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"((unsigned) __cvta_generic_to_shared(smem)), "l"(gmem));
#else
    *smem = *gmem;
#endif
}
__device__ __forceinline__ void gdn_cp16(float* smem, const float* gmem) {
#if MANTISSA_GDN_CP_ASYNC
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((unsigned) __cvta_generic_to_shared(smem)), "l"(gmem));
#else
    *reinterpret_cast<float4*>(smem) = *reinterpret_cast<const float4*>(gmem);
#endif
}
__device__ __forceinline__ void gdn_cp_commit() {
#if MANTISSA_GDN_CP_ASYNC
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}
__device__ __forceinline__ void gdn_cp_wait_prev() {   // every group but the newest has landed
#if MANTISSA_GDN_CP_ASYNC
    asm volatile("cp.async.wait_group 1;\n" ::);
#endif
}
constexpr int GDN_TB = 8;   // tokens per staged block
template <class G>
__global__ void __launch_bounds__(CB * RG) gdn_rec_kh_kernel(float* __restrict__ state, const float* __restrict__ h,
                                                               const float* __restrict__ gate,
                                                               const float* __restrict__ beta,
                                                               float* __restrict__ oc_out, int64_t T) {
    PF_GEO
    constexpr int VPK = HV / HK;   // value heads per key head
    static_assert(VPK * HK == HV && VPK <= RG, "gdn_rec_kh_kernel: whole value heads per key head, one row group each");
    constexpr int TB = GDN_TB, NT = CB * RG, QKP = S / 4, VP = CB / 4;   // threads, 16-byte pieces of a q/k row, of v
    __shared__ __align__(16) float sq[2][TB][S];
    __shared__ __align__(16) float sk[2][TB][S];
    __shared__ __align__(16) float sv[2][TB][VPK][CB];
    __shared__ float sg[2][TB][VPK], sb[2][TB][VPK], rkv[VPK][RG][CB], ro[VPK][RG][CB];
    const int qh = blockIdx.x / NCB, cb = blockIdx.x % NCB;
    const int c = threadIdx.x, rg = threadIdx.y, tid = rg * CB + c, col = cb * CB + c;
    float s[VPK][RPG];
    const size_t rs = (size_t) HV * S;
#pragma unroll
    for (int j = 0; j < VPK; ++j) {
        const float* base = state + ((size_t) (rg * RPG) * HV + qh + j * HK) * S + col;
#pragma unroll
        for (int r = 0; r < RPG; ++r) s[j][r] = base[r * rs];
    }
    const int64_t nblk = (T + TB - 1) / TB;
    auto stage = [&](int64_t k) {   // tokens [k * TB, k * TB + TB) into buffer k & 1
        const int bb = (int) (k & 1);
        const int64_t t0 = k * TB;
        for (int p = tid; p < TB * 2 * QKP; p += NT) {
            const int i = p / (2 * QKP), w = p % (2 * QKP), isk = w / QKP, jj = (w % QKP) * 4;
            if (t0 + i < T)
                gdn_cp16(isk ? &sk[bb][i][jj] : &sq[bb][i][jj], h + (t0 + i) * C + (isk ? HK * S : 0) + qh * S + jj);
        }
        for (int p = tid; p < TB * VPK * VP; p += NT) {
            const int i = p / (VPK * VP), w = p % (VPK * VP), j = w / VP, jj = (w % VP) * 4;
            if (t0 + i < T)
                gdn_cp16(&sv[bb][i][j][jj], h + (t0 + i) * C + 2 * HK * S + (qh + j * HK) * S + cb * CB + jj);
        }
        for (int p = tid; p < 2 * TB * VPK; p += NT) {
            const int isb = p / (TB * VPK), w = p % (TB * VPK), i = w / VPK, j = w % VPK;
            if (t0 + i < T)
                gdn_cp4(isb ? &sb[bb][i][j] : &sg[bb][i][j], (isb ? beta : gate) + (t0 + i) * HV + qh + j * HK);
        }
    };
    if (nblk > 0) stage(0);
    gdn_cp_commit();
    for (int64_t k = 0; k < nblk; ++k) {
        // buffer (k + 1) & 1 was read by block k - 1, whose last token's second __syncthreads every thread has passed
        if (k + 1 < nblk) stage(k + 1);
        gdn_cp_commit();
        gdn_cp_wait_prev();
        __syncthreads();
        const int bb = (int) (k & 1);
        const int n = (int) ((T - k * TB) < TB ? (T - k * TB) : TB);
        for (int i = 0; i < n; ++i) {
            const int64_t t = k * TB + i;
            float kc[RPG];
#pragma unroll
            for (int r = 0; r < RPG; ++r) kc[r] = sk[bb][i][rg * RPG + r];
            float g[VPK], kv[VPK], delta[VPK], o[VPK];
#pragma unroll
            for (int j = 0; j < VPK; ++j) { g[j] = __expf(sg[bb][i][j]); kv[j] = 0.0f; o[j] = 0.0f; }
#pragma unroll
            for (int r = 0; r < RPG; ++r)
#pragma unroll
                for (int j = 0; j < VPK; ++j) kv[j] = fmaf(s[j][r], kc[r], kv[j]);
#pragma unroll
            for (int j = 0; j < VPK; ++j) rkv[j][rg][c] = kv[j];
            __syncthreads();
#pragma unroll
            for (int j = 0; j < VPK; ++j) {
                const float kv_col = rkv[j][0][c] + rkv[j][1][c] + rkv[j][2][c] + rkv[j][3][c];
                delta[j] = (sv[bb][i][j][c] - g[j] * kv_col) * sb[bb][i][j];
            }
#pragma unroll
            for (int r = 0; r < RPG; ++r) {
                const float qr = sq[bb][i][rg * RPG + r];
#pragma unroll
                for (int j = 0; j < VPK; ++j) {
                    s[j][r] = fmaf(g[j], s[j][r], kc[r] * delta[j]);
                    o[j] = fmaf(s[j][r], qr, o[j]);
                }
            }
#pragma unroll
            for (int j = 0; j < VPK; ++j) ro[j][rg][c] = o[j];
            __syncthreads();
            if (rg < VPK)   // row group j writes head j's output
                oc_out[t * HV * S + (qh + rg * HK) * S + col] =
                    (ro[rg][0][c] + ro[rg][1][c] + ro[rg][2][c] + ro[rg][3][c]) * rsqrtf((float) S);
        }
    }
#pragma unroll
    for (int j = 0; j < VPK; ++j) {
        float* base = state + ((size_t) (rg * RPG) * HV + qh + j * HK) * S + col;
#pragma unroll
        for (int r = 0; r < RPG; ++r) base[r * rs] = s[j][r];
    }
}
// gdn_out_norm_kernel as one warp per (token, head), four heads a block: no __syncthreads and no shared memory, the same
// 32-lane warp sums added left to right (the same bits); the FP32 result, which nothing reads, is not stored.
template <class G>
__global__ void __launch_bounds__(S) gdn_out_norm_warp4_kernel(const float* __restrict__ z, const float* __restrict__ gamma,
                                                               float eps, const float* __restrict__ y,
                                                               uint16_t* __restrict__ y16) {
    PF_GEO
    static_assert(S == 128 && (HV % 4) == 0, "gdn_out_norm_warp4_kernel: S = 128, whole groups of 4 heads");
    const int64_t t = blockIdx.x;
    const int head = (int) blockIdx.y * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const size_t base = (size_t) t * HV * S + (size_t) head * S + lane;
    const float o0 = y[base], o1 = y[base + 32], o2 = y[base + 64], o3 = y[base + 96];
    const float z0 = z[base], z1 = z[base + 32], z2 = z[base + 64], z3 = z[base + 96];
    const float sp0 = warp_sum(o0 * o0), sp1 = warp_sum(o1 * o1), sp2 = warp_sum(o2 * o2), sp3 = warp_sum(o3 * o3);
    const float ss = sp0 + sp1 + sp2 + sp3;
    const float rn = rsqrtf(ss / (float) S + eps);
    y16[base] = hf(o0 * rn * gamma[lane] * sigm(z0));
    y16[base + 32] = hf(o1 * rn * gamma[lane + 32] * sigm(z1));
    y16[base + 64] = hf(o2 * rn * gamma[lane + 64] * sigm(z2));
    y16[base + 96] = hf(o3 * rn * gamma[lane + 96] * sigm(z3));
}

// ---------------------------------------------------------------- MoE
template <int REG, int K>
__global__ void route_kernel(const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ wout,
                             int64_t T) {
    const int64_t t = (int64_t) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (t >= T) return;
    const int lane = threadIdx.x & 31;
    const float* lg = logits + t * (REG * 32);
    float v[REG];
#pragma unroll
    for (int i = 0; i < REG; ++i) v[i] = lg[lane + i * 32];
    float mx = -INFINITY;
#pragma unroll
    for (int i = 0; i < REG; ++i) mx = fmaxf(mx, v[i]);
    mx = warp_max(mx);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < REG; ++i) { v[i] = expf(v[i] - mx); sum += v[i]; }
    const float rcp = 1.0f / warp_sum(sum);
#pragma unroll
    for (int i = 0; i < REG; ++i) { v[i] *= rcp; if (isnan(v[i])) v[i] = -FLT_MAX; }
    float selected = 0.0f, selected_sum = 0.0f;
    for (int rank = 0; rank < K; ++rank) {
        float best = v[0];
        int ex = lane;
#pragma unroll
        for (int i = 1; i < REG; ++i) if (v[i] > best) { best = v[i]; ex = lane + i * 32; }
#pragma unroll
        for (int m = 16; m; m >>= 1) {
            const float ob = __shfl_xor_sync(0xffffffffu, best, m);
            const int oi = __shfl_xor_sync(0xffffffffu, ex, m);
            if (ob > best || (ob == best && oi < ex)) { best = ob; ex = oi; }
        }
        if ((ex & 31) == lane) { v[ex / 32] = -INFINITY; selected_sum += best; }
        if (lane == 0) ids[t * K + rank] = ex;
        if (rank == lane) selected = best;
    }
    selected_sum = fmaxf(warp_sum(selected_sum), 6.103515625e-5f);
    if (lane < K) wout[t * K + lane] = selected / selected_sum;
}
// Strata blob: gate/up codes [1280][640 B], down codes [2560][160 B], gate/up scales [1280][40] f16, down scales [2560][10] f16
template <bool HALF>
__global__ void blob_dequant_kernel(const uint8_t* __restrict__ blob, uint16_t* __restrict__ gu16,
                                    uint16_t* __restrict__ d16) {
    constexpr size_t O_D_CODES = (size_t) 1280 * 640, O_GU_SC = O_D_CODES + (size_t) 2560 * 160,
                     O_D_SC = O_GU_SC + (size_t) 1280 * 40 * 2;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;   // one thread per 4 weights (one code byte)
    const int64_t n_gu = 1280LL * 640, n_d = 2560LL * 160;
    if (i < n_gu) {
        const int64_t row = i / 640, byte = i % 640;
        const uint8_t c = blob[row * 640 + byte];
        const uint8_t* sp = blob + O_GU_SC + (size_t) (row * 40 + (byte * 4) / 64) * 2;
        const float d = __half2float(__ushort_as_half((uint16_t) (sp[0] | (sp[1] << 8))));
        uint16_t* o = gu16 + row * 2560 + byte * 4;
#pragma unroll
        for (int k = 0; k < 4; ++k) { const float v = (float) (((c >> (2 * k)) & 3) - 1) * d; o[k] = HALF ? hf(v) : bf(v); }
    } else if (i < n_gu + n_d) {
        const int64_t j = i - n_gu, row = j / 160, byte = j % 160;
        const uint8_t c = blob[O_D_CODES + row * 160 + byte];
        const uint8_t* sp = blob + O_D_SC + (size_t) (row * 10 + (byte * 4) / 64) * 2;
        const float d = __half2float(__ushort_as_half((uint16_t) (sp[0] | (sp[1] << 8))));
        uint16_t* o = d16 + row * 640 + byte * 4;
#pragma unroll
        for (int k = 0; k < 4; ++k) { const float v = (float) (((c >> (2 * k)) & 3) - 1) * d; o[k] = HALF ? hf(v) : bf(v); }
    }
}
template <class G>
__global__ void swiglu_il_kernel(const float* __restrict__ gu, uint16_t* __restrict__ h16, int64_t n) {
    PF_GEO
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * FF) return;
    const int64_t r = i / FF, k = i % FF;
    const float g = gu[r * 2 * FF + 2 * k], u = gu[r * 2 * FF + 2 * k + 1];
    h16[i] = hf(g / (1.0f + __expf(-g)) * u);
}
template <class G>
__global__ void swiglu_split_kernel(const float* __restrict__ gu, uint16_t* __restrict__ h16, int64_t n) {
    PF_GEO
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * FF) return;
    const int64_t r = i / FF, k = i % FF;
    const float g = gu[r * 2 * FF + k], u = gu[r * 2 * FF + FF + k];
    h16[i] = hf(g / (1.0f + __expf(-g)) * u);
}
template <class G>
__global__ void swiglu_pair_kernel(const float* __restrict__ g, const float* __restrict__ u, uint16_t* __restrict__ h16,
                                   int64_t n) {
    PF_GEO
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * SFF) return;
    const float a = g[i];
    h16[i] = hf(a / (1.0f + __expf(-a)) * u[i]);
}
__global__ void gather_rows16_kernel(const uint16_t* __restrict__ x, const int32_t* __restrict__ src,
                                     uint16_t* __restrict__ dst, int64_t n, int64_t width) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;   // one uint4 (8 bf16)
    const int64_t per = width / 8;
    if (i >= n * per) return;
    const int64_t r = i / per, j = i % per;
    reinterpret_cast<uint4*>(dst)[r * per + j] = reinterpret_cast<const uint4*>(x)[(int64_t) src[r] * per + j];
}
template <class G, int K>
__global__ void moe_combine_kernel(const float* __restrict__ Dm, const int32_t* __restrict__ slot,
                                   const float* __restrict__ w, const float* __restrict__ shared,
                                   const float* __restrict__ sg, float* __restrict__ bo, int64_t T) {
    PF_GEO
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * N) return;
    const int64_t t = i / N, d = i % N;
    float s = 0.0f;
#pragma unroll
    for (int k = 0; k < K; ++k) s = fmaf(w[t * K + k], Dm[(int64_t) slot[t * K + k] * N + d], s);
    bo[i] = s + shared[i] * sigm(sg[t]);
}

// ---------------------------------------------------------------- QSA helpers
__global__ void rms_rows_kernel(float* __restrict__ x, const float* __restrict__ w, int64_t cols, int64_t ld, float eps) {
    __shared__ float sh[32];
    float* r = x + (int64_t) blockIdx.x * ld;
    float ss = 0.0f;
    for (int64_t c = threadIdx.x; c < cols; c += blockDim.x) ss += r[c] * r[c];
    const float s = rsqrtf(block_sum(ss, sh) / (float) cols + eps);
    __syncthreads();
    for (int64_t c = threadIdx.x; c < cols; c += blockDim.x) r[c] = s * r[c] * w[c];
}
__global__ void rope_kernel(float* __restrict__ x, int64_t heads, int64_t dim, int64_t ld, int64_t pos0,
                            float theta_scale, const int32_t* __restrict__ mtab) {
    const int64_t row = blockIdx.x;             // t * heads + h
    const int pair = threadIdx.x;               // 0..31
    const int64_t t = row / heads, h = row % heads;
    float* p = x + t * ld + h * dim;
    const float theta = (float) strata::kernels::mrope_pos(mtab, (int) (pos0 + t), pair) * powf(theta_scale, (float) pair);
    const float c = cosf(theta), s = sinf(theta);
    const float a = p[pair], b = p[pair + 32];
    p[pair] = a * c - b * s;
    p[pair + 32] = a * s + b * c;
}
template <class G>
__global__ void split_q_kernel(const float* __restrict__ qf, float* __restrict__ q, int64_t T) {
    PF_GEO
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * QH * 256) return;
    const int64_t t = i / (QH * 256), h = (i / 256) % QH, d = i % 256;
    q[i] = qf[t * QH * 512 + h * 512 + d];
}
template <class G>
__global__ void gate_attn_kernel(const float* __restrict__ a, const float* __restrict__ qf, uint16_t* __restrict__ o16,
                                 int64_t T) {
    PF_GEO
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * QH * 256) return;
    const int64_t t = i / (QH * 256), h = (i / 256) % QH, d = i % 256;
    o16[i] = hf(a[i] * (1.0f / (1.0f + expf(-qf[t * QH * 512 + h * 512 + 256 + d]))));
}

// one block per (token, kv head, 64-value group); 64 threads. KV streaming: the pool page only if the block is
// resident (table >= 0), and the host copy and the prompt path's staging pool (both identity layout) when given.
__global__ void kv_append_kernel(const float* __restrict__ K, const float* __restrict__ V, int64_t pos0,
                                 const int32_t* __restrict__ table, int64_t page_size, uint16_t* k_pool,
                                 uint16_t* v_pool, int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale,
                                 strata::kernels::KvHostPools host, strata::kernels::KvHostPools stage) {
    const int64_t t = blockIdx.x;
    const int kvh = blockIdx.y, g = blockIdx.z >> 1;
    const bool is_v = (blockIdx.z & 1) != 0;
    const int d = g * 64 + threadIdx.x;
    const float x = (is_v ? V : K)[t * 512 + kvh * 256 + d];
    const int64_t pos = pos0 + t;
    const int64_t page = table[pos / page_size];
    const int64_t row = (page * 2 + kvh) * page_size + pos % page_size;
    const int64_t row_id = ((pos / page_size) * 2 + kvh) * page_size + pos % page_size;
    if (k_pool != nullptr) {
        const uint16_t h = hf(x);
        if (page >= 0) (is_v ? v_pool : k_pool)[row * 256 + d] = h;
        if (host.k_pool != nullptr) (is_v ? host.v_pool : host.k_pool)[row_id * 256 + d] = h;
        if (stage.k_pool != nullptr) (is_v ? stage.v_pool : stage.k_pool)[row_id * 256 + d] = h;
        return;
    }
    float a = warp_max(fabsf(x));
    __shared__ float wm[2];
    if ((threadIdx.x & 31) == 0) wm[threadIdx.x >> 5] = a;
    __syncthreads();
    const float amax = fmaxf(wm[0], wm[1]);
    const uint16_t sb = hf(amax / 127.0f);
    const float sf = __half2float(__ushort_as_half(sb));
    int q = 0;
    if (sf > 0.0f) { q = __float2int_rn(x / sf); q = q < -127 ? -127 : (q > 127 ? 127 : q); }
    if (page >= 0) {
        (is_v ? v_q : k_q)[row * 256 + d] = (int8_t) q;
        if (threadIdx.x == 0) (is_v ? v_scale : k_scale)[row * 4 + g] = sb;
    }
    if (host.k_q != nullptr) {
        (is_v ? host.v_q : host.k_q)[row_id * 256 + d] = (int8_t) q;
        if (threadIdx.x == 0) (is_v ? host.v_scale : host.k_scale)[row_id * 4 + g] = sb;
    }
    if (stage.k_q != nullptr) {
        (is_v ? stage.v_q : stage.k_q)[row_id * 256 + d] = (int8_t) q;
        if (threadIdx.x == 0) (is_v ? stage.v_scale : stage.k_scale)[row_id * 4 + g] = sb;
    }
}
__global__ void to_f16_kernel(const float* __restrict__ x, uint16_t* __restrict__ y, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        y[i] = hf(x[i]);
}
__global__ void round_f16_kernel(const float* __restrict__ x, float* __restrict__ y, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        y[i] = __half2float(__float2half_rn(x[i]));
}
__global__ void to_bf16_kernel(const float* __restrict__ x, uint16_t* __restrict__ y, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        y[i] = bf(x[i]);
}

}  // namespace

namespace {
template <class Gt>
bool geo_is(const core::ModelGeometry& g) {
    return g.n_embd == Gt::N && g.hc == HC && g.hc_lr == Gt::LR && g.ssm_state_size == S && g.ssm_k_heads == Gt::HK &&
           g.ssm_v_heads == Gt::HV && g.ssm_conv_channels == Gt::C && g.n_head == Gt::QH && g.head_dim == 256 &&
           g.n_head_kv == 2 && g.n_ff == Gt::FF && g.n_ff_shexp == Gt::SFF;
}
}  // namespace
bool set_geometry(const core::ModelGeometry& g, std::string& err) {
    if (geo_is<GeoQwen38>(g)) g_variant = 0;
    else if (geo_is<GeoQwen4>(g)) g_variant = 1;
    else {
        err = "prefill: no prompt kernels for this geometry (n_embd " + std::to_string(g.n_embd) + ", hc_lr " +
              std::to_string(g.hc_lr) + ", GDN " + std::to_string(g.ssm_k_heads) + "/" + std::to_string(g.ssm_v_heads) +
              " heads, " + std::to_string(g.n_head) + "/" + std::to_string(g.n_head_kv) + " attention heads of " +
              std::to_string(g.head_dim) + ", experts " + std::to_string(g.n_ff) + " wide, shared " +
              std::to_string(g.n_ff_shexp) + "): built for Qwen3.8-Flash-Next and Qwen4 35B-A3B";
        return false;
    }
    return true;
}
bool geometry_canonical() { return g_variant == 0; }

void kv_append(const float* K, const float* V, int64_t T, int64_t pos0, const int32_t* page_table, int64_t page_size,
               uint16_t* k_pool, uint16_t* v_pool, int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale,
               void* stream, const strata::kernels::KvHostPools* host, const strata::kernels::KvHostPools* stage) {
    if (T <= 0) return;
    kv_append_kernel<<<dim3((unsigned) T, 2, 8), 64, 0, (cudaStream_t) stream>>>(
        K, V, pos0, page_table, page_size, k_pool, v_pool, k_q, v_q, k_scale, v_scale,
        host ? *host : strata::kernels::KvHostPools{}, stage ? *stage : strata::kernels::KvHostPools{});
    check("kv_append");
}
void to_f16(const float* x, uint16_t* y, int64_t n, void* stream) {
    if (n <= 0) return;
    to_f16_kernel<<<(unsigned) ((n + 255) / 256 < 4096 ? (n + 255) / 256 : 4096), 256, 0, (cudaStream_t) stream>>>(x, y, n);
    check("to_f16");
}
void round_f16(const float* x, float* y, int64_t n, void* stream) {
    if (n <= 0) return;
    round_f16_kernel<<<(unsigned) ((n + 255) / 256 < 4096 ? (n + 255) / 256 : 4096), 256, 0, (cudaStream_t) stream>>>(x, y, n);
    check("round_f16");
}
void to_bf16(const float* x, uint16_t* y, int64_t n, void* stream) {
    if (n <= 0) return;
    to_bf16_kernel<<<(unsigned) ((n + 255) / 256 < 4096 ? (n + 255) / 256 : 4096), 256, 0, (cudaStream_t) stream>>>(x, y, n);
    check("to_bf16");
}

void gr_norm(const float* R, const float* w_norm, float eps, float* xn, uint16_t* xn16, int64_t T, void* stream) {
    with_geo([&](auto G) {
        gr_norm_kernel<decltype(G)><<<(unsigned) (T * HC), 256, 0, (cudaStream_t) stream>>>(R, w_norm, eps, xn, xn16);
    });
    check("gr_norm");
}
void gr_norm_rs(const float* R, const float* w_norm, float eps, float* rs, uint16_t* xn16, int64_t T, void* stream) {
    with_geo([&](auto G) {
        gr_norm_rs_kernel<decltype(G)><<<(unsigned) (T * HC), 256, 0, (cudaStream_t) stream>>>(R, w_norm, eps, rs, xn16);
    });
    check("gr_norm_rs");
}
void gr_mix_r(const float* R, const float* rs, const float* w_norm, const float* gated, float* mixed, uint16_t* mixed16,
              int64_t T, void* stream, uint16_t* mixed_h) {
    with_geo([&](auto G) {
        using Gt = decltype(G);
        gr_mix_r_kernel<Gt><<<blocks_for(T * Gt::N), 256, 0, (cudaStream_t) stream>>>(R, rs, w_norm, gated, mixed,
                                                                                    mixed16, T, mixed_h);
    });
    check("gr_mix_r");
}
bool gr_upmix(const uint16_t* lo16, const uint16_t* w_up, const float* R, const float* rs, const float* w_norm,
              float* mixed, uint16_t* mixed16, uint16_t* mixed_h, int64_t T, void* stream) {
    if (T <= 0 || (((uintptr_t) lo16 | (uintptr_t) w_up | (uintptr_t) R | (uintptr_t) rs | (uintptr_t) w_norm |
                    (uintptr_t) mixed | (uintptr_t) mixed16 | (uintptr_t) mixed_h) & 15u) != 0)
        return false;
    bool done = false;
    with_geo([&](auto G) {
        using Gt = decltype(G);
        static int known[64] = {};   // per device: 0 not asked yet, 1 the kernel runs there, 2 not (before sm_80)
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return; }
        if (known[dev] == 0) {
            int major = 0;
            cudaFuncAttributes fa{};
            const bool good = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                              major >= 8 && cudaFuncGetAttributes(&fa, gr_upmix_kernel<Gt>) == cudaSuccess &&
                              fa.binaryVersion >= 80;
            if (good)
                cudaFuncSetAttribute(gr_upmix_kernel<Gt>, cudaFuncAttributePreferredSharedMemoryCarveout,
                                     cudaSharedmemCarveoutMaxShared);
            cudaGetLastError();
            known[dev] = good ? 1 : 2;
        }
        if (known[dev] != 1) return;
        gr_upmix_kernel<Gt><<<dim3(Gt::N / UC_BD, (unsigned) ((T + UC_BM - 1) / UC_BM)), 256, 0, (cudaStream_t) stream>>>(
            lo16, w_up, R, rs, w_norm, mixed, mixed16, mixed_h, T);
        done = true;
    });
    if (done) check("gr_upmix");
    return done;
}
void gr_write_norm_rs(float* R, const float* bo, const float* inj, int64_t inj_ld, const float* w_norm_next, float eps,
                      float* rs, uint16_t* xn16, int64_t T, void* stream) {
    with_geo([&](auto G) {
        gr_write_norm_rs_kernel<decltype(G)><<<(unsigned) (T * HC), 256, 0, (cudaStream_t) stream>>>(
            R, bo, inj, inj_ld, w_norm_next, eps, rs, xn16);
    });
    check("gr_write_norm_rs");
}
void gr_silu(const float* lo, uint16_t* lo16, int64_t T, void* stream) {
    const int64_t lr = g_variant == 1 ? GeoQwen4::LR : GeoQwen38::LR;
    gr_silu_kernel<<<blocks_for(T * lr), 256, 0, (cudaStream_t) stream>>>(lo, lo16, T * lr);
    check("gr_silu");
}
void gr_mix(const float* xn, const float* gated, float* mixed, uint16_t* mixed16, int64_t T, void* stream,
            uint16_t* mixed_h) {
    with_geo([&](auto G) {
        using Gt = decltype(G);
        gr_mix_kernel<Gt><<<blocks_for(T * Gt::N), 256, 0, (cudaStream_t) stream>>>(xn, gated, mixed, mixed16, T, mixed_h);
    });
    check("gr_mix");
}
void gr_write(float* R, const float* bo, const float* inj, int64_t inj_ld, int64_t T, void* stream) {
    with_geo([&](auto G) {
        using Gt = decltype(G);
        gr_write_kernel<Gt><<<blocks_for(T * Gt::N * HC), 256, 0, (cudaStream_t) stream>>>(R, bo, inj, inj_ld, T);
    });
    check("gr_write");
}
void gr_broadcast(const float* e, float* R, int64_t T, void* stream) {
    with_geo([&](auto G) {
        using Gt = decltype(G);
        gr_broadcast_kernel<Gt><<<blocks_for(T * Gt::N * HC), 256, 0, (cudaStream_t) stream>>>(e, R, T);
    });
    check("gr_broadcast");
}
void gdn_gates(const float* ab, const float* dt, const float* ssm_a, float* gate, float* beta, int64_t T, void* stream) {
    with_geo([&](auto G) {
        using Gt = decltype(G);
        gdn_gates_kernel<Gt><<<blocks_for(T * Gt::HV), 256, 0, (cudaStream_t) stream>>>(ab, dt, ssm_a, gate, beta, T);
    });
    check("gdn_gates");
}
namespace { int g_conv_l2_force = 0; }   // 0 auto, 1 fused, 2 conv + l2 (the parity test runs both)
void gdn_conv_force_l2(int mode) { g_conv_l2_force = mode; }
void gdn_conv(float* history, const float* qkv, const float* conv_w, float* h, int64_t T, float eps, void* stream) {
    static const bool serial = std::getenv("MANTISSA_GDN_CONV_SERIAL") != nullptr;   // the old walk (A/B)
    with_geo([&](auto G) {
        using Gt = decltype(G);
        constexpr int C = Gt::C, HK = Gt::HK;
        static const bool fuse_l2 = [] { const char* v = std::getenv("MANTISSA_GDN_CONV_L2"); return v == nullptr || std::atoi(v) != 0; }();
        if (serial || T <= CONV_TILE) {
            gdn_conv_kernel<Gt><<<C / 128, 128, 0, (cudaStream_t) stream>>>(history, qkv, conv_w, h, T);
        } else if (g_conv_l2_force == 1 || (g_conv_l2_force == 0 && fuse_l2)) {
            gdn_conv_tiled_l2_kernel<Gt><<<dim3(C / 128, (unsigned) ((T + CONV_TILE - 1) / CONV_TILE)), 128, 0,
                                           (cudaStream_t) stream>>>(history, qkv, conv_w, h, T, eps);
            gdn_conv_hist_kernel<Gt><<<C / 128, 128, 0, (cudaStream_t) stream>>>(history, qkv, T);
            return;
        } else {
            gdn_conv_tiled_kernel<Gt><<<dim3(C / 128, (unsigned) ((T + CONV_TILE - 1) / CONV_TILE)), 128, 0,
                                        (cudaStream_t) stream>>>(history, qkv, conv_w, h, T);
            gdn_conv_hist_kernel<Gt><<<C / 128, 128, 0, (cudaStream_t) stream>>>(history, qkv, T);
        }
        gdn_l2_kernel<Gt><<<dim3(2 * HK, (unsigned) T), S, 0, (cudaStream_t) stream>>>(h, eps);
    });
    check("gdn_conv");
}
namespace {
// gdn_rec_kh_kernel where it pays: a card with cp.async (sm_80+) that holds all of its HK * NCB blocks at once (each walks
// the whole chunk, so a second wave would double the time).  Strata measured it 1.41x the pipelined kernel on a 4080
// SUPER and 1.53-1.57x with 32-38 SMs (an RTX 5070 Laptop has 36).  Per call, from the current device (a layer split can
// mix cards).  MANTISSA_GDN_KEYHEAD=0: the pipelined kernel.
template <class Gt> bool gdn_keyhead_ok() {
    static const bool off = [] { const char* v = std::getenv("MANTISSA_GDN_KEYHEAD"); return v != nullptr && std::atoi(v) == 0; }();
    if (off) return false;
    static int known[64] = {};   // per device: 0 not asked yet, 1 yes, 2 no
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    if (known[dev] == 0) {
        int major = 0, sms = 0, per_sm = 0;
        const bool yes = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                         cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && major >= 8 &&
                         cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, gdn_rec_kh_kernel<Gt>, CB * RG, 0) ==
                             cudaSuccess &&
                         (int64_t) per_sm * sms >= (int64_t) Gt::HK * NCB;
        if (!yes) cudaGetLastError();
        known[dev] = yes ? 1 : 2;
    }
    return known[dev] == 1;
}
// the recurrence by path: 0 auto, 1 one block per head (fused norm), 2 columns, 3 columns pipelined, 4 key heads;
// the norm by path: 0 auto, 1 a block per (token, head), 2 a warp per (token, head).  The parity test runs each.
int g_gdn_rec_force = 0, g_gdn_norm_force = 0;
}  // namespace
void gdn_recurrence(float* state, const float* h, const float* gate, const float* beta, const float* z,
                    const float* gamma, float eps, float* y, uint16_t* y16, int64_t T, void* stream) {
    static const bool serial = std::getenv("MANTISSA_GDN_REC_HEADS") != nullptr;   // the one-block-per-head kernel (A/B)
    // MANTISSA_GDN_PIPELINE=0: the columns kernel as before (the pipelined and key-head kernels are the same bits)
    static const bool pipe = [] { const char* v = std::getenv("MANTISSA_GDN_PIPELINE"); return v == nullptr || std::atoi(v) != 0; }();
    // MANTISSA_GDN_NORM_WARP=0: the norm a block per (token, head) as before (the same bits)
    static const bool norm_warp = [] { const char* v = std::getenv("MANTISSA_GDN_NORM_WARP"); return v == nullptr || std::atoi(v) != 0; }();
    with_geo([&](auto G) {
        using Gt = decltype(G);
        constexpr int HV = Gt::HV, HK = Gt::HK;
        const cudaStream_t cs = (cudaStream_t) stream;
        int rec = g_gdn_rec_force;
        if (rec == 0) rec = (serial || T <= 0) ? 1 : !pipe ? 2 : gdn_keyhead_ok<Gt>() ? 4 : 3;
        if (rec == 4 && !gdn_keyhead_ok<Gt>()) rec = 3;
        if (rec == 1) {
            gdn_rec_kernel<Gt><<<HV, dim3(S, RG), 0, cs>>>(state, h, gate, beta, z, gamma, eps, y, y16, T);
            return;
        }
        if (rec == 4) gdn_rec_kh_kernel<Gt><<<HK * NCB, dim3(CB, RG), 0, cs>>>(state, h, gate, beta, y, T);
        else if (rec == 3) gdn_rec_cols_pipe_kernel<Gt><<<HV * NCB, dim3(CB, RG), 0, cs>>>(state, h, gate, beta, y, T);
        else gdn_rec_cols_kernel<Gt><<<HV * NCB, dim3(CB, RG), 0, cs>>>(state, h, gate, beta, y, T);
        const int nm = g_gdn_norm_force != 0 ? g_gdn_norm_force : norm_warp ? 2 : 1;
        if (T <= 0) return;
        if (nm == 2) gdn_out_norm_warp4_kernel<Gt><<<dim3((unsigned) T, HV / 4), S, 0, cs>>>(z, gamma, eps, y, y16);
        else gdn_out_norm_kernel<Gt><<<dim3((unsigned) T, HV), S, 0, cs>>>(z, gamma, eps, y, y16);
    });
    check("gdn_recurrence");
}
void gdn_recurrence_force(int rec, int norm) {
    g_gdn_rec_force = rec;
    g_gdn_norm_force = norm;
}
void route(const float* logits, int32_t* ids, float* weights, int64_t T, int64_t n_expert, int64_t k, void* stream) {
    // the warp kernel where the expert count fills whole lanes and k is one it is built for; the generic one else
    if (n_expert == 512 && k == 10)
        route_kernel<16, 10><<<(unsigned) ((T + 7) / 8), 256, 0, (cudaStream_t) stream>>>(logits, ids, weights, T);
    else if (n_expert == 256 && k == 10)
        route_kernel<8, 10><<<(unsigned) ((T + 7) / 8), 256, 0, (cudaStream_t) stream>>>(logits, ids, weights, T);
    else if (n_expert == 256 && k == 8)
        route_kernel<8, 8><<<(unsigned) ((T + 7) / 8), 256, 0, (cudaStream_t) stream>>>(logits, ids, weights, T);
    else
        strata::kernels::router_top10(logits, (int) T, (int) n_expert, (int) k, ids, weights, stream);
    check("route");
}
// (the Strata Q2_0 blob is Qwen3.8-Flash-Next's: 2560 x 640 experts; set_geometry refuses a canonical pack elsewhere)
void blob_dequant(const uint8_t* blob, uint16_t* gu16, uint16_t* down16, void* stream) {
    if (g_variant != 0) strata::prefill::fail("prefill blob_dequant: the Strata Q2_0 pack holds 2560 x 640 experts only");
    blob_dequant_kernel<false><<<blocks_for(1280LL * 640 + 2560LL * 160), 256, 0, (cudaStream_t) stream>>>(blob, gu16, down16);
    check("blob_dequant");
}
void blob_dequant_f16(const uint8_t* blob, uint16_t* gu16, uint16_t* down16, void* stream) {
    if (g_variant != 0) strata::prefill::fail("prefill blob_dequant: the Strata Q2_0 pack holds 2560 x 640 experts only");
    blob_dequant_kernel<true><<<blocks_for(1280LL * 640 + 2560LL * 160), 256, 0, (cudaStream_t) stream>>>(blob, gu16, down16);
    check("blob_dequant_f16");
}
void swiglu_interleaved(const float* gu, uint16_t* h16, int64_t n, void* stream) {
    if (n <= 0) return;
    with_geo([&](auto G) {
        using Gt = decltype(G);
        swiglu_il_kernel<Gt><<<blocks_for(n * Gt::FF), 256, 0, (cudaStream_t) stream>>>(gu, h16, n);
    });
    check("swiglu_interleaved");
}
void swiglu_split(const float* gu, uint16_t* h16, int64_t n, void* stream) {
    if (n <= 0) return;
    with_geo([&](auto G) {
        using Gt = decltype(G);
        swiglu_split_kernel<Gt><<<blocks_for(n * Gt::FF), 256, 0, (cudaStream_t) stream>>>(gu, h16, n);
    });
    check("swiglu_split");
}
void swiglu_pair(const float* g, const float* u, uint16_t* h16, int64_t n, void* stream) {
    with_geo([&](auto G) {
        using Gt = decltype(G);
        swiglu_pair_kernel<Gt><<<blocks_for(n * Gt::SFF), 256, 0, (cudaStream_t) stream>>>(g, u, h16, n);
    });
    check("swiglu_pair");
}
namespace {
__global__ void copy_i32_kernel(int32_t* __restrict__ dst, const int32_t* __restrict__ src, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        dst[i] = src[i];
}
}  // namespace
void copy_i32(int32_t* dst, const int32_t* src, int64_t n, void* stream) {
    if (n <= 0) return;
    const int64_t b = (n + 255) / 256;
    copy_i32_kernel<<<(unsigned) (b < 256 ? b : 256), 256, 0, (cudaStream_t) stream>>>(dst, src, n);
    check("copy_i32");
}
void gather_rows16(const uint16_t* x16, const int32_t* src, uint16_t* dst16, int64_t n, int64_t width, void* stream) {
    if (n <= 0) return;
    gather_rows16_kernel<<<blocks_for(n * (width / 8)), 256, 0, (cudaStream_t) stream>>>(x16, src, dst16, n, width);
    check("gather_rows16");
}
void moe_combine(const float* Dm, const int32_t* slot, const float* w, const float* shared, const float* sg, float* bo,
                 int64_t T, int64_t k, void* stream) {
    if (k != 10 && k != 8) strata::prefill::fail("prefill moe_combine: " + std::to_string(k) + " experts a token (8 or 10)");
    with_geo([&](auto G) {
        using Gt = decltype(G);
        if (k == 10)
            moe_combine_kernel<Gt, 10><<<blocks_for(T * Gt::N), 256, 0, (cudaStream_t) stream>>>(Dm, slot, w, shared,
                                                                                               sg, bo, T);
        else
            moe_combine_kernel<Gt, 8><<<blocks_for(T * Gt::N), 256, 0, (cudaStream_t) stream>>>(Dm, slot, w, shared,
                                                                                              sg, bo, T);
    });
    check("moe_combine");
}
void rms_rows(float* x, const float* w, int64_t rows, int64_t cols, int64_t ld, float eps, void* stream) {
    if (rows <= 0) return;
    rms_rows_kernel<<<(unsigned) rows, 256, 0, (cudaStream_t) stream>>>(x, w, cols, ld, eps);
    check("rms_rows");
}
void rope(float* x, int64_t T, int64_t heads, int64_t dim, int64_t ld, int64_t pos0, float freq_base, void* stream) {
    const float theta_scale = powf(freq_base, -2.0f / 64.0f);
    rope_kernel<<<(unsigned) (T * heads), 32, 0, (cudaStream_t) stream>>>(x, heads, dim, ld, pos0, theta_scale, strata::kernels::mrope_table());
    check("rope");
}
void split_q(const float* q_full, float* q, int64_t T, void* stream) {
    with_geo([&](auto G) {
        using Gt = decltype(G);
        split_q_kernel<Gt><<<blocks_for(T * Gt::QH * 256), 256, 0, (cudaStream_t) stream>>>(q_full, q, T);
    });
    check("split_q");
}
void gate_attn(const float* attn, const float* q_full, uint16_t* out16, int64_t T, void* stream) {
    with_geo([&](auto G) {
        using Gt = decltype(G);
        gate_attn_kernel<Gt><<<blocks_for(T * Gt::QH * 256), 256, 0, (cudaStream_t) stream>>>(attn, q_full, out16, T);
    });
    check("gate_attn");
}

}  // namespace strata::prefill
