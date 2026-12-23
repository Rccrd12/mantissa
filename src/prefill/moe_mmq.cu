// src/prefill/moe_mmq.cu - see include/strata/prefill/moe_mmq.hpp.  llama.cpp's MMQ (ggml-cuda, MIT) is compiled
// from the pinned llama.cpp checkout the build already takes ggml from; src/prefill/ggml_cuda_host.cu supplies the
// few host symbols of ggml-cuda.cu it references.
#include "strata/prefill/moe_mmq.hpp"
#include "strata/prefill/failure.hpp"

#include "common.cuh"
#include "convert.cuh"
#include "mmq.cuh"
#include "quantize.cuh"

#include <atomic>   // the refused products' count
#include <cstdio>
#include <cstdlib>

namespace strata::prefill::mmq {
namespace {

// A failed launch (an allocation, most of the time) ends this request, not the process: the reason is thrown and
// the caller turns it into an error for the request (include/strata/prefill/failure.hpp).
void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "prefill mmq: %s: %s\n", what, cudaGetErrorString(e));
        strata::prefill::fail(std::string("prefill mmq: ") + what + ": " + cudaGetErrorString(e));
    }
}

int64_t pad512(int64_t n) { return (n + 511) / 512 * 512; }

__global__ void copy16_kernel(const uint4* __restrict__ a, int64_t na, const uint4* __restrict__ b, int64_t nb,
                              uint4* __restrict__ ab_dst, const uint4* __restrict__ c, int64_t nc, uint4* __restrict__ c_dst) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < na) ab_dst[i] = a[i];
    else if (i < na + nb) ab_dst[i] = b[i - na];
    else if (i < na + nb + nc) c_dst[i - na - nb] = c[i - na - nb];
}
__global__ void copy1_kernel(const uint8_t* __restrict__ a, int64_t na, const uint8_t* __restrict__ b, int64_t nb,
                             uint8_t* __restrict__ ab_dst, const uint8_t* __restrict__ c, int64_t nc, uint8_t* __restrict__ c_dst) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < na) ab_dst[i] = a[i];
    else if (i < na + nb) ab_dst[i] = b[i - na];
    else if (i < na + nb + nc) c_dst[i - na - nb] = c[i - na - nb];
}

// Strata blob: gate/up codes [1280][640 B], down codes [2560][160 B], gate/up scales [1280][40] f16, down scales
// [2560][10] f16 (the layout of prefill/kernels.cu's blob_dequant_kernel).  A GGUF Q2_0 block is {f16 d; 16 code
// bytes} with the same 2-bit codes in the same order, so a block is a scale and a 16-byte run of codes.
__global__ void strata_q2_kernel(const uint8_t* __restrict__ blob, uint16_t* __restrict__ gu, uint16_t* __restrict__ dn) {
    constexpr size_t O_D_CODES = (size_t) 1280 * 640, O_GU_SC = O_D_CODES + (size_t) 2560 * 160,
                     O_D_SC = O_GU_SC + (size_t) 1280 * 40 * 2;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;   // one GGUF block
    const int64_t n_gu = 1280LL * 40, n_d = 2560LL * 10;
    const uint8_t* codes;
    const uint16_t* scale;
    uint16_t* out;
    if (i < n_gu) {
        const int64_t row = i / 40, b = i % 40;
        codes = blob + row * 640 + b * 16;
        scale = (const uint16_t*) (blob + O_GU_SC) + row * 40 + b;
        out = gu + i * 9;
    } else if (i < n_gu + n_d) {
        const int64_t j = i - n_gu, row = j / 10, b = j % 10;
        codes = blob + O_D_CODES + row * 160 + b * 16;
        scale = (const uint16_t*) (blob + O_D_SC) + row * 10 + b;
        out = dn + j * 9;
    } else {
        return;
    }
    const uint4 q = *(const uint4*) codes;
    const uint16_t* qh = (const uint16_t*) &q;
    out[0] = *scale;
#pragma unroll
    for (int k = 0; k < 8; ++k) out[1 + k] = qh[k];
}

__global__ void swiglu_kernel(const float* __restrict__ gu, float* __restrict__ h, int64_t rows, int64_t n_ff,
                              bool interleaved) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * n_ff) return;
    const int64_t r = i / n_ff, k = i % n_ff;
    const float* row = gu + r * 2 * n_ff;
    const float g = interleaved ? row[2 * k] : row[k], u = interleaved ? row[2 * k + 1] : row[n_ff + k];
    h[i] = g / (1.0f + __expf(-g)) * u;
}

__global__ void iota_kernel(int32_t* dst, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = (int32_t) i;
}

__global__ void bounds_one_kernel(int32_t* dst, int32_t rows) {
    if (threadIdx.x == 0) { dst[0] = 0; dst[1] = rows; }
}

// quantize_mmq_q8_1 (ggml-cuda quantize.cu, MIT) reading 16-bit rows (FP16 or BF16) instead of FP32 ones: the same
// blocks, scales and sums, without an FP32 copy of the rows.  Rows are not gathered (no ids), one channel.
template <mmq_q8_1_ds_layout ds_layout, bool bf16>
__global__ void quantize16_mmq_q8_1(const uint16_t* __restrict__ x, void* __restrict__ vy, const int64_t ne00,
                                    const int64_t s01, const int64_t ne0, const int ne1) {
    constexpr int vals_per_scale = ds_layout == MMQ_Q8_1_DS_LAYOUT_D2S6 ? 64 : 32;
    constexpr int vals_per_sum   = ds_layout == MMQ_Q8_1_DS_LAYOUT_D2S6 ? 16 : 32;
    const int64_t i0 = ((int64_t) blockDim.x * blockIdx.y + threadIdx.x) * 4;
    if (i0 >= ne0) return;
    float4 xi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (i0 < ne00) {
        const uint2 u = *(const uint2*) (x + (int64_t) blockIdx.x * s01 + i0);   // four 16-bit values
        float2 a, b;
        if constexpr (bf16) {
            a = __bfloat1622float2(*(const __nv_bfloat162*) &u.x);
            b = __bfloat1622float2(*(const __nv_bfloat162*) &u.y);
        } else {
            a = __half22float2(*(const __half2*) &u.x);
            b = __half22float2(*(const __half2*) &u.y);
        }
        xi = make_float4(a.x, a.y, b.x, b.y);
    }
    block_q8_1_mmq* y = (block_q8_1_mmq*) vy;
    const int64_t k_block = i0 / QK8_1_MMQ;
    const int64_t iqs = i0 % QK8_1_MMQ;
    float amax = fmaxf(fmaxf(fabsf(xi.x), fabsf(xi.y)), fmaxf(fabsf(xi.z), fabsf(xi.w)));
#pragma unroll
    for (int offset = vals_per_scale / 8; offset > 0; offset >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, offset, WARP_SIZE));
    float sum = 0.0f;
    if (ds_layout != MMQ_Q8_1_DS_LAYOUT_D4) {
        sum = xi.x + xi.y + xi.z + xi.w;
#pragma unroll
        for (int offset = vals_per_sum / 8; offset > 0; offset >>= 1)
            sum += __shfl_xor_sync(0xFFFFFFFF, sum, offset, WARP_SIZE);
    }
    const float d_inv = 127.0f / amax;
    char4 q;
    q.x = roundf(xi.x * d_inv);
    q.y = roundf(xi.y * d_inv);
    q.z = roundf(xi.z * d_inv);
    q.w = roundf(xi.w * d_inv);
    const float d = 1.0f / d_inv;
    const int64_t ib = k_block * ne1 + blockIdx.x;
    char4* yqs4 = (char4*) y[ib].qs;
    yqs4[iqs / 4] = q;
    if (ds_layout == MMQ_Q8_1_DS_LAYOUT_D2S6) {
        if (iqs % 16 == 0 && iqs < 96) {
            y[ib].d2s6[2 + iqs / 16] = sum;
            if (iqs % 64 == 0) y[ib].d2s6[iqs / 64] = d;
        }
    } else if (iqs % 32 == 0) {
        if (ds_layout == MMQ_Q8_1_DS_LAYOUT_DS4) y[ib].ds4[iqs / 32] = make_half2(d, sum);
        else y[ib].d4[iqs / 32] = d;
    }
}

template <bool bf16>
void quantize16_launch(const uint16_t* x, void* xq, ggml_type t, int64_t cols, int64_t ld, int64_t rows, cudaStream_t st) {
    const int64_t ne0 = pad512(cols);
    const dim3 grid((unsigned) rows, (unsigned) ((ne0 + 4 * CUDA_QUANTIZE_BLOCK_SIZE_MMQ - 1) / (4 * CUDA_QUANTIZE_BLOCK_SIZE_MMQ)), 1);
    const dim3 block(CUDA_QUANTIZE_BLOCK_SIZE_MMQ, 1, 1);
    switch (mmq_get_q8_1_ds_layout(t)) {
        case MMQ_Q8_1_DS_LAYOUT_D4:
            quantize16_mmq_q8_1<MMQ_Q8_1_DS_LAYOUT_D4, bf16><<<grid, block, 0, st>>>(x, xq, cols, ld, ne0, (int) rows);
            break;
        case MMQ_Q8_1_DS_LAYOUT_DS4:
            quantize16_mmq_q8_1<MMQ_Q8_1_DS_LAYOUT_DS4, bf16><<<grid, block, 0, st>>>(x, xq, cols, ld, ne0, (int) rows);
            break;
        case MMQ_Q8_1_DS_LAYOUT_D2S6:
            quantize16_mmq_q8_1<MMQ_Q8_1_DS_LAYOUT_D2S6, bf16><<<grid, block, 0, st>>>(x, xq, cols, ld, ne0, (int) rows);
            break;
        default:
            ck(cudaErrorInvalidValue, "quantize16: layout");
    }
}

unsigned blocks(int64_t n) { return (unsigned) ((n + 255) / 256); }

}  // namespace

bool built() { return true; }

bool supported(int t) {
    switch ((ggml_type) t) {
        case GGML_TYPE_Q2_0: case GGML_TYPE_IQ2_XXS: case GGML_TYPE_IQ2_XS: case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS: case GGML_TYPE_IQ3_S: case GGML_TYPE_IQ4_NL: case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_Q8_0:   // the draft layer's dense matrices (E-9)
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_Q2_K: case GGML_TYPE_Q3_K: case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K: case GGML_TYPE_Q6_K:
            return true;   // (the Mantissa quants' candidates, docs/QUANT-PLAN.md; IQ1_M has no MMQ)
        default:
            return false;
    }
}

bool supported_extra(int t) {
    switch ((ggml_type) t) {
        case GGML_TYPE_Q4_0: case GGML_TYPE_Q4_1: case GGML_TYPE_Q5_0: case GGML_TYPE_Q5_1:
            return true;
        default:
            return false;
    }
}

size_t matrix_bytes(int t, int64_t rows, int64_t cols) {
    return (size_t) rows * (size_t) (cols / ggml_blck_size((ggml_type) t)) * ggml_type_size((ggml_type) t);
}

size_t q8_bytes(int64_t rows, int64_t cols) {
    return (size_t) rows * (size_t) pad512(cols) * sizeof(block_q8_1_mmq) / (4 * QK8_1) + 128 * sizeof(block_q8_1_mmq);
}

size_t q8_block_bytes() { return sizeof(block_q8_1_mmq); }

void quantize(const float* x, const int32_t* ids, void* xq, int t, int64_t cols, int64_t ld, int64_t rows, void* stream) {
    if (rows <= 0) return;
    quantize_mmq_q8_1_cuda(x, ids, xq, (ggml_type) t, cols, ld, rows * ld, rows * ld, pad512(cols), rows, 1, 1,
                           (cudaStream_t) stream);
    ck(cudaGetLastError(), "quantize");
}

Context::Context() {
    int dev = 0;
    cudaGetDevice(&dev);
    ctx_ = new ggml_backend_cuda_context(dev);
}
Context::~Context() { delete (ggml_backend_cuda_context*) ctx_; }

namespace {

void dispatch(ggml_backend_cuda_context& ctx, const mmq_args& a, cudaStream_t s) {
    switch (a.type_x) {
        case GGML_TYPE_Q2_0: mul_mat_q_case<GGML_TYPE_Q2_0>(ctx, a, s); break;
        case GGML_TYPE_IQ2_XXS: mul_mat_q_case<GGML_TYPE_IQ2_XXS>(ctx, a, s); break;
        case GGML_TYPE_IQ2_XS: mul_mat_q_case<GGML_TYPE_IQ2_XS>(ctx, a, s); break;
        case GGML_TYPE_IQ2_S: mul_mat_q_case<GGML_TYPE_IQ2_S>(ctx, a, s); break;
        case GGML_TYPE_IQ3_XXS: mul_mat_q_case<GGML_TYPE_IQ3_XXS>(ctx, a, s); break;
        case GGML_TYPE_IQ3_S: mul_mat_q_case<GGML_TYPE_IQ3_S>(ctx, a, s); break;
        case GGML_TYPE_IQ4_NL: mul_mat_q_case<GGML_TYPE_IQ4_NL>(ctx, a, s); break;
        case GGML_TYPE_IQ4_XS: mul_mat_q_case<GGML_TYPE_IQ4_XS>(ctx, a, s); break;
        case GGML_TYPE_Q8_0: mul_mat_q_case<GGML_TYPE_Q8_0>(ctx, a, s); break;
        case GGML_TYPE_IQ1_S: mul_mat_q_case<GGML_TYPE_IQ1_S>(ctx, a, s); break;
        case GGML_TYPE_Q5_0: mul_mat_q_case<GGML_TYPE_Q5_0>(ctx, a, s); break;   // (the Qwen path: prefill.cpp; mantissa-gemma4)
        case GGML_TYPE_Q4_0: mul_mat_q_case<GGML_TYPE_Q4_0>(ctx, a, s); break;   // (mantissa-gemma4's products)
        case GGML_TYPE_Q4_1: mul_mat_q_case<GGML_TYPE_Q4_1>(ctx, a, s); break;
        case GGML_TYPE_Q5_1: mul_mat_q_case<GGML_TYPE_Q5_1>(ctx, a, s); break;
        case GGML_TYPE_Q2_K: mul_mat_q_case<GGML_TYPE_Q2_K>(ctx, a, s); break;
        case GGML_TYPE_Q3_K: mul_mat_q_case<GGML_TYPE_Q3_K>(ctx, a, s); break;
        case GGML_TYPE_Q4_K: mul_mat_q_case<GGML_TYPE_Q4_K>(ctx, a, s); break;
        case GGML_TYPE_Q5_K: mul_mat_q_case<GGML_TYPE_Q5_K>(ctx, a, s); break;
        case GGML_TYPE_Q6_K: mul_mat_q_case<GGML_TYPE_Q6_K>(ctx, a, s); break;
        default:
            std::fprintf(stderr, "prefill mmq: type %d is not covered\n", (int) a.type_x);
            std::exit(1);
    }
    ck(cudaGetLastError(), "mul_mat_q");
}

}  // namespace

// MMQ finds expert e at w + e * (expert_bytes / type size) WHOLE blocks (stride_channel_x), so a
// stride that is not a whole number of blocks would be truncated and every expert after the first parsed off its
// block boundaries.  stride_refused() refuses such a product without a launch and counts it (launch_errors()).
// Every caller's stride is whole blocks, so this never fires.
static std::atomic<int> g_refused{0};
int launch_errors() { return g_refused.load(std::memory_order_relaxed); }
static bool stride_refused(const Product& p) {
    const ggml_type t = (ggml_type) p.type;
    if (!supported(p.type) || p.expert_bytes % ggml_type_size(t) == 0) return false;
    if (g_refused.fetch_add(1, std::memory_order_relaxed) < 8)
        std::fprintf(stderr, "prefill mmq: type %d: expert stride %zu B is not whole %zu-B blocks (refused)\n", (int) t,
                     p.expert_bytes, ggml_type_size(t));
    return true;
}

void Context::run(const Product& p, void* stream) {
    if (p.n <= 0 || p.max_rows <= 0) return;
    if (stride_refused(p)) return;
    const ggml_type t = (ggml_type) p.type;
    const int64_t qk = ggml_blck_size(t), bpr = p.w_cols / qk;
    const mmq_args a = {(const char*) p.w, t, (const int*) p.xq, p.ids, p.bounds, p.dst, nullptr,
                        p.w_cols, p.w_rows, p.total_rows, bpr, p.total_rows, p.ld_dst,
                        p.n, p.n, (int64_t) (p.expert_bytes / ggml_type_size(t)), 0, 0,
                        1, 1, 0, 0, 0,
                        p.max_rows, p.tile_rows > 0 ? p.tile_rows : p.max_rows};
    dispatch(*(ggml_backend_cuda_context*) ctx_, a, (cudaStream_t) stream);
}

// STRATA_MMQ_GLU: the build compiles MMQ from a copy of ggml-cuda with third_party/ggml/mmq-fused-swiglu.patch
bool glu_supported(int t, int64_t n_ff) {
#if defined(STRATA_MMQ_GLU)
    if (!ggml_cuda_mmq_fusion_supported((ggml_type) t) || n_ff <= 0 || n_ff % 128 != 0) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    return turing_mma_available(ggml_cuda_info().devices[dev].cc);
#else
    (void) t;
    (void) n_ff;
    return false;
#endif
}

void Context::run_glu(const Product& p, float limit, void* stream) {
#if defined(STRATA_MMQ_GLU)
    if (p.n <= 0 || p.max_rows <= 0) return;
    if (stride_refused(p)) return;
    const ggml_type t = (ggml_type) p.type;
    const int64_t qk = ggml_blck_size(t), bpr = p.w_cols / qk, n_ff = p.w_rows / 2;
    // x the up rows, x_gate the gate rows of each expert's matrix; the output has n_ff rows
    mmq_args a = {(const char*) p.w + (size_t) n_ff * (size_t) bpr * ggml_type_size(t), t, (const int*) p.xq, p.ids,
                  p.bounds, p.dst, nullptr,
                  p.w_cols, n_ff, p.total_rows, bpr, p.total_rows, p.ld_dst,
                  p.n, p.n, (int64_t) (p.expert_bytes / ggml_type_size(t)), 0, 0,
                  1, 1, 0, 0, 0,
                  p.max_rows, p.tile_rows > 0 ? p.tile_rows : p.max_rows};
    a.x_gate = (const char*) p.w;
    a.glu_limit = limit;
    dispatch(*(ggml_backend_cuda_context*) ctx_, a, (cudaStream_t) stream);
#else
    (void) p;
    (void) limit;
    (void) stream;
    std::fprintf(stderr, "prefill mmq: this build has no fused gate/up product\n");
    std::exit(1);
#endif
}

void bench(int t, int64_t rows, int64_t cols) {
    constexpr int NE = 16, REP = 20;
    if (!supported(t) && !supported_extra(t)) return;
    const size_t eb = matrix_bytes(t, rows, cols);
    void *w = nullptr, *xq = nullptr;
    float *x = nullptr, *dst = nullptr;
    int32_t *ids = nullptr, *bnd = nullptr;
    const int64_t R = NE * 128;
    ck(cudaMalloc(&w, eb * NE + (1 << 20)), "bench");
    ck(cudaMalloc(&xq, q8_bytes(R, cols)), "bench");
    ck(cudaMalloc((void**) &x, (size_t) (R * cols) * 4), "bench");
    ck(cudaMalloc((void**) &dst, (size_t) (R * rows) * 4), "bench");
    ck(cudaMalloc((void**) &ids, (size_t) (R + IDS_PAD) * 4), "bench");
    ck(cudaMalloc((void**) &bnd, (NE + 1) * 4), "bench");
    cudaMemset(w, 0x35, eb * NE + (1 << 20));
    cudaMemset(x, 0, (size_t) (R * cols) * 4);
    cudaStream_t s = nullptr;
    cudaEvent_t e0, e1;
    cudaStreamCreate(&s);
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    iota(ids, R + IDS_PAD, s);
    Context ctx;
    for (int n : {1, NE}) {
        std::fprintf(stderr, "mmq bench: type %d, %lld x %lld, %d expert%s:", t, (long long) rows, (long long) cols, n, n > 1 ? "s" : "");
        for (int j : {8, 16, 24, 32, 48, 64, 80, 96, 112, 128}) {
            int32_t b[NE + 1];
            for (int i = 0; i <= n; ++i) b[i] = i * j;
            cudaMemcpy(bnd, b, (size_t) (n + 1) * 4, cudaMemcpyHostToDevice);
            quantize(x, nullptr, xq, t, cols, cols, n * j, s);
            Product p;
            p.w = w; p.type = t; p.w_rows = rows; p.w_cols = cols; p.expert_bytes = eb; p.n = n;
            p.xq = xq; p.bounds = bnd; p.ids = ids; p.total_rows = n * j; p.max_rows = j; p.tile_rows = j;
            p.dst = dst; p.ld_dst = rows;
            ctx.run(p, s);
            cudaEventRecord(e0, s);
            for (int i = 0; i < REP; ++i) ctx.run(p, s);
            cudaEventRecord(e1, s);
            cudaEventSynchronize(e1);
            float ms = 0;
            cudaEventElapsedTime(&ms, e0, e1);
            std::fprintf(stderr, "  %d: %.1f us", j, ms * 1e3 / REP);
        }
        std::fprintf(stderr, "\n");
    }
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaStreamDestroy(s);
    for (void* p : {w, xq, (void*) x, (void*) dst, (void*) ids, (void*) bnd}) cudaFree(p);
    ck(cudaGetLastError(), "bench");
}

void gather_native(const void* gate, const void* up, size_t gu_half_bytes, const void* down, size_t d_bytes,
                   void* gu_dst, void* d_dst, void* stream) {
    const cudaStream_t s = (cudaStream_t) stream;
    const bool a16 = ((uintptr_t) gate | (uintptr_t) up | (uintptr_t) down | (uintptr_t) gu_dst | (uintptr_t) d_dst |
                      gu_half_bytes | d_bytes) % 16 == 0;
    if (a16) {
        const int64_t na = (int64_t) gu_half_bytes / 16, nc = (int64_t) d_bytes / 16;
        copy16_kernel<<<blocks(2 * na + nc), 256, 0, s>>>((const uint4*) gate, na, (const uint4*) up, na, (uint4*) gu_dst,
                                                          (const uint4*) down, nc, (uint4*) d_dst);
    } else {
        const int64_t na = (int64_t) gu_half_bytes, nc = (int64_t) d_bytes;
        copy1_kernel<<<blocks(2 * na + nc), 256, 0, s>>>((const uint8_t*) gate, na, (const uint8_t*) up, na,
                                                         (uint8_t*) gu_dst, (const uint8_t*) down, nc, (uint8_t*) d_dst);
    }
    ck(cudaGetLastError(), "gather_native");
}

void gather_strata_q2(const uint8_t* blob, void* gu_dst, void* d_dst, void* stream) {
    strata_q2_kernel<<<blocks(1280LL * 40 + 2560LL * 10), 256, 0, (cudaStream_t) stream>>>(blob, (uint16_t*) gu_dst,
                                                                                         (uint16_t*) d_dst);
    ck(cudaGetLastError(), "gather_strata_q2");
}

void swiglu(const float* gu, float* h, int64_t rows, int64_t n_ff, bool interleaved, void* stream) {
    if (rows <= 0) return;
    swiglu_kernel<<<blocks(rows * n_ff), 256, 0, (cudaStream_t) stream>>>(gu, h, rows, n_ff, interleaved);
    ck(cudaGetLastError(), "swiglu");
}

void bounds_one(int32_t* dst, int64_t rows, void* stream) {
    bounds_one_kernel<<<1, 32, 0, (cudaStream_t) stream>>>(dst, (int32_t) rows);
    ck(cudaGetLastError(), "bounds_one");
}

void quantize16(const uint16_t* x, bool bf16, void* xq, int t, int64_t cols, int64_t ld, int64_t rows, void* stream) {
    if (rows <= 0) return;
    if (bf16) quantize16_launch<true>(x, xq, (ggml_type) t, cols, ld, rows, (cudaStream_t) stream);
    else quantize16_launch<false>(x, xq, (ggml_type) t, cols, ld, rows, (cudaStream_t) stream);
    ck(cudaGetLastError(), "quantize16");
}

void iota(int32_t* dst, int64_t n, void* stream) {
    if (n <= 0) return;
    iota_kernel<<<blocks(n), 256, 0, (cudaStream_t) stream>>>(dst, n);
    ck(cudaGetLastError(), "iota");
}

bool to_f16_supported(int t) { return ggml_get_to_fp16_cuda((ggml_type) t) != nullptr; }

bool to_f16(int t, const void* w, uint16_t* dst, int64_t n, void* stream) {
    const to_fp16_cuda_t f = ggml_get_to_fp16_cuda((ggml_type) t);
    if (f == nullptr) return false;
    f(w, (half*) dst, n, (cudaStream_t) stream);
    ck(cudaGetLastError(), "to_f16");
    return true;
}

extern "C" void strata_mmq_pool_slab(int dev, void* base, size_t bytes);   // src/prefill/ggml_cuda_host.cu's pool

void pool_slab(int dev, void* base, size_t bytes) { strata_mmq_pool_slab(dev, base, bytes); }

}  // namespace strata::prefill::mmq
