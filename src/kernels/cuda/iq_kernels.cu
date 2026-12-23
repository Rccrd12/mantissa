// src/kernels/cuda/iq_kernels.cu - see include/strata/kernels/iq_kernels.hpp.
//
// The dot products (vec_dot_*_q8_1), the dequantizers and the q8_1 quantizer are transcribed from llama.cpp
// (ggml/src/ggml-cuda/vecdotq.cuh, dequantize.cuh, quantize.cu at the commit in third_party/ggml/VERSION.txt;
// MIT license, third_party/ggml/LICENSE).  The block structs and codebook grids come from its ggml-common.h,
// included unchanged.
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/kernels/tq_types.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "strata/kernels/dp4a.hpp"   // sm_60: __dp4a -> the vmad fallback

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"
#include "../../../third_party/strata_fused/src/kernels/cuda/tq_lut_i8.cuh"   // Gyro's codebook in int8, at one scale

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <type_traits>
#include <utility>

namespace strata::kernels {
namespace {

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e)); std::exit(1); }
}

// ---------------------------------------------------------------- llama.cpp helpers (vecdotq.cuh)
__device__ __forceinline__ int get_int_b2(const void* x, const int& i32) {
    const uint16_t* x16 = (const uint16_t*) x;
    int x32 = x16[2 * i32 + 0] << 0;
    x32 |= x16[2 * i32 + 1] << 16;
    return x32;
}
__device__ __forceinline__ int get_int_b4(const void* x, const int& i32) { return ((const int*) x)[i32]; }
__device__ __forceinline__ uint32_t unpack_ksigns(const uint8_t v) {
    const uint32_t p = __popc(v) & 1;
    const uint32_t s = v ^ p << 7;
    return s * 0x01010101;
}
__device__ __forceinline__ int2 get_int_from_table_16(const int& q4, const int8_t* table) {
    const uint32_t* table32 = (const uint32_t*) table;
    uint32_t tmp[2];
    const uint32_t low_high_selection_indices = (0x32103210 | ((q4 & 0x88888888) >> 1));
#pragma unroll
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t shift = 16 * i;
        const uint32_t low = __byte_perm(table32[0], table32[1], q4 >> shift);
        const uint32_t high = __byte_perm(table32[2], table32[3], q4 >> shift);
        tmp[i] = __byte_perm(low, high, low_high_selection_indices >> shift);
    }
    return make_int2(__byte_perm(tmp[0], tmp[1], 0x6420), __byte_perm(tmp[0], tmp[1], 0x7531));
}
#define ggml_cuda_dp4a(a, b, c) __dp4a((a), (b), (c))

// ---------------------------------------------------------------- the dot products (vecdotq.cuh)
__device__ __forceinline__ float vec_dot_q2_0_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                   const int& kbx, const int& iqs) {
    const block_q2_0* bq2_0 = (const block_q2_0*) vbq + kbx;
    const float d2 = bq2_0->d;
    const int16_t* qs = (const int16_t*) bq2_0->qs + iqs * 4;
    const block_q8_1* bq8_1_chunk = bq8_1 + iqs;
    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int q = qs[j];
        const int u = get_int_b4(bq8_1_chunk->qs, j * 2 + 0);
        const int v = get_int_b4(bq8_1_chunk->qs, j * 2 + 1);
        const int qe = __byte_perm(0x020100FF, 0x020100FF, q >> 0);
        const int qo = __byte_perm(0x020100FF, 0x020100FF, q >> 2);
        const int qx = __byte_perm(qe, qo, 0x5140);
        const int qy = __byte_perm(qe, qo, 0x7362);
        sumi = ggml_cuda_dp4a(u, qx, sumi);
        sumi = ggml_cuda_dp4a(v, qy, sumi);
    }
    const float d8 = __low2float(bq8_1_chunk->ds);
    return d2 * d8 * sumi;
}

__device__ __forceinline__ float vec_dot_iq2_xxs_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                      const int& kbx, const int& iqs) {
    const block_iq2_xxs* bq2 = (const block_iq2_xxs*) vbq + kbx;
    const int q2 = get_int_b2(bq2->qs, iqs);
    const uint8_t* aux8 = (const uint8_t*) &q2;
    const uint32_t aux32 = get_int_b2(bq2->qs, iqs + 1);
    int sumi = 0;
#pragma unroll
    for (int k0 = 0; k0 < 8; k0 += 2) {
        const uint2 grid_pos = ((const uint2*) iq2xxs_grid)[aux8[k0 / 2]];
        const uint32_t signs = unpack_ksigns(aux32 >> (7 * k0 / 2));
        const int signs0 = __vcmpne4(signs & 0x08040201, 0);
        const int grid0 = __vsub4(grid_pos.x ^ signs0, signs0);
        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, k0 + 0);
        sumi = ggml_cuda_dp4a(grid0, u0, sumi);
        const int signs1 = __vcmpne4(signs & 0x80402010, 0);
        const int grid1 = __vsub4(grid_pos.y ^ signs1, signs1);
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, k0 + 1);
        sumi = ggml_cuda_dp4a(grid1, u1, sumi);
    }
    const int ls = aux32 >> 27 | 1;
    sumi = sumi * ls / 8;
    const float d = __half2float(bq2->d) * __low2float(bq8_1[iqs / 2].ds);
    return d * sumi;
}

__device__ __forceinline__ float vec_dot_iq2_xs_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                     const int& kbx, const int& iqs) {
    const block_iq2_xs* bq2 = (const block_iq2_xs*) vbq + kbx;
    const int2 q2_packed = make_int2(get_int_b2(bq2->qs, iqs + 0), get_int_b2(bq2->qs, iqs + 1));
    const uint16_t* q2 = (const uint16_t*) &q2_packed;
    const int ls0 = bq2->scales[iqs / 2] & 0x0F;
    const int ls1 = bq2->scales[iqs / 2] >> 4;
    int sumi0 = 0, sumi1 = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const uint2 grid_pos = ((const uint2*) iq2xs_grid)[q2[l0 / 2] & 0x1FF];
        const uint32_t signs = unpack_ksigns(q2[l0 / 2] >> 9);
        const int signs0 = __vcmpne4(signs & 0x08040201, 0);
        const int grid_l = __vsub4(grid_pos.x ^ signs0, signs0);
        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 0);
        const int signs1 = __vcmpne4(signs & 0x80402010, 0);
        const int grid_h = __vsub4(grid_pos.y ^ signs1, signs1);
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 1);
        if (l0 < 4) {
            sumi0 = ggml_cuda_dp4a(grid_l, u0, sumi0);
            sumi0 = ggml_cuda_dp4a(grid_h, u1, sumi0);
        } else {
            sumi1 = ggml_cuda_dp4a(grid_l, u0, sumi1);
            sumi1 = ggml_cuda_dp4a(grid_h, u1, sumi1);
        }
    }
    const int sumi = (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;
    const float d = __half2float(bq2->d) * __low2float(bq8_1[iqs / 2].ds);
    return d * sumi;
}

__device__ __forceinline__ float vec_dot_iq2_s_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                    const int& kbx, const int& iqs) {
    const block_iq2_s* bq2 = (const block_iq2_s*) vbq + kbx;
    const int qs_packed = get_int_b2(bq2->qs, iqs / 2);
    const uint8_t* qs = (const uint8_t*) &qs_packed;
    const int qh = bq2->qh[iqs / 2];
    const int signs_packed_32 = get_int_b2(bq2->qs, QK_K / 32 + iqs / 2);
    const uint8_t* signs_packed_8 = (const uint8_t*) &signs_packed_32;
    const int ls0 = bq2->scales[iqs / 2] & 0x0F;
    const int ls1 = bq2->scales[iqs / 2] >> 4;
    int sumi0 = 0, sumi1 = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int* grid_pos = (const int*) (iq2s_grid + (qs[l0 / 2] | ((qh << (8 - l0)) & 0x300)));
        const int signs0 = __vcmpne4(((signs_packed_8[l0 / 2] & 0x03) << 7) | ((signs_packed_8[l0 / 2] & 0x0C) << 21), 0x00000000);
        const int signs1 = __vcmpne4(((signs_packed_8[l0 / 2] & 0x30) << 3) | ((signs_packed_8[l0 / 2] & 0xC0) << 17), 0x00000000);
        const int grid_l = __vsub4(grid_pos[0] ^ signs0, signs0);
        const int grid_h = __vsub4(grid_pos[1] ^ signs1, signs1);
        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 1);
        if (l0 < 4) {
            sumi0 = ggml_cuda_dp4a(grid_l, u0, sumi0);
            sumi0 = ggml_cuda_dp4a(grid_h, u1, sumi0);
        } else {
            sumi1 = ggml_cuda_dp4a(grid_l, u0, sumi1);
            sumi1 = ggml_cuda_dp4a(grid_h, u1, sumi1);
        }
    }
    const int sumi = (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;
    const float d = __half2float(bq2->d) * __low2float(bq8_1[iqs / 2].ds);
    return d * sumi;
}

__device__ __forceinline__ float vec_dot_iq3_xxs_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                      const int& kbx, const int& iqs) {
    const block_iq3_xxs* bq3 = (const block_iq3_xxs*) vbq + kbx;
    const int2 q3_packed = make_int2(get_int_b2(bq3->qs, iqs), get_int_b2(bq3->qs, iqs + 1));
    const uint8_t* q3 = (const uint8_t*) &q3_packed;
    const uint32_t aux32 = get_int_b2(bq3->qs, QK_K / 16 + iqs / 2);
    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int2 grid_pos = make_int2(iq3xxs_grid[q3[l0 + 0]], iq3xxs_grid[q3[l0 + 1]]);
        const uint32_t signs = unpack_ksigns(aux32 >> (7 * l0 / 2));
        const int signs0 = __vcmpne4(signs & 0x08040201, 0);
        const int grid_l = __vsub4(grid_pos.x ^ signs0, signs0);
        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 0);
        const int signs1 = __vcmpne4(signs & 0x80402010, 0);
        const int grid_h = __vsub4(grid_pos.y ^ signs1, signs1);
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 1);
        sumi = ggml_cuda_dp4a(grid_l, u0, sumi);
        sumi = ggml_cuda_dp4a(grid_h, u1, sumi);
    }
    const int ls = aux32 >> 28;
    sumi = (ls * sumi + sumi / 2) / 2;
    const float d = __half2float(bq3->d) * __low2float(bq8_1[iqs / 2].ds);
    return d * sumi;
}

__device__ __forceinline__ float vec_dot_iq3_s_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                    const int& kbx, const int& iqs) {
    const block_iq3_s* bq3 = (const block_iq3_s*) vbq + kbx;
    const int2 qs_packed = make_int2(get_int_b2(bq3->qs, iqs + 0), get_int_b2(bq3->qs, iqs + 1));
    const uint8_t* qs = (const uint8_t*) &qs_packed;
    const int qh = bq3->qh[iqs / 2];
    const int signs_packed_32 = get_int_b2(bq3->signs, iqs / 2);
    const uint8_t* signs_packed_8 = (const uint8_t*) &signs_packed_32;
    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int2 grid_pos = make_int2(iq3s_grid[qs[l0 + 0] | ((qh << (8 - l0)) & 0x100)],
                                        iq3s_grid[qs[l0 + 1] | ((qh << (7 - l0)) & 0x100)]);
        const int signs0 = __vcmpne4(((signs_packed_8[l0 / 2] & 0x03) << 7) | ((signs_packed_8[l0 / 2] & 0x0C) << 21), 0x00000000);
        const int signs1 = __vcmpne4(((signs_packed_8[l0 / 2] & 0x30) << 3) | ((signs_packed_8[l0 / 2] & 0xC0) << 17), 0x00000000);
        const int grid_l = __vsub4(grid_pos.x ^ signs0, signs0);
        const int grid_h = __vsub4(grid_pos.y ^ signs1, signs1);
        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 1);
        sumi = ggml_cuda_dp4a(grid_l, u0, sumi);
        sumi = ggml_cuda_dp4a(grid_h, u1, sumi);
    }
    sumi *= 1 + 2 * ((bq3->scales[iqs / 4] >> ((iqs << 1) & 0x04)) & 0x0F);
    const float d = __half2float(bq3->d) * __low2float(bq8_1[iqs / 2].ds);
    return d * sumi;
}

__device__ __forceinline__ float vec_dot_iq1_m_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                    const int& kbx, const int& iqs) {
    const block_iq1_m* bq1 = (const block_iq1_m*) vbq + kbx;
    const int qs_packed = get_int_b4(bq1->qs, iqs);
    const uint8_t* qs = (const uint8_t*) &qs_packed;
    int sumi[2] = {0, 0};
    float sumf[2] = {0.0f, 0.0f};
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int qhl = bq1->qh[2 * iqs + l0 / 4] >> (4 * ((l0 / 2) % 2));
        const int grid = iq1s_grid_gpu[qs[l0 / 2] | ((qhl & 0x07) << 8)];
        const int grid0 = (grid >> 0) & 0x0F0F0F0F;
        const int grid1 = (grid >> 4) & 0x0F0F0F0F;
        const int u0 = get_int_b4(bq8_1[iqs].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs].qs, l0 + 1);
        sumi[l0 / 4] = ggml_cuda_dp4a(grid0, u0, sumi[l0 / 4]);
        sumi[l0 / 4] = ggml_cuda_dp4a(grid1, u1, sumi[l0 / 4]);
        const float delta = -1.0f + IQ1M_DELTA - (qhl & 0x08) * (2.0f * IQ1M_DELTA / 0x08);
        int sumy = 0;
        sumy = ggml_cuda_dp4a(u0, 0x01010101, sumy);
        sumy = ggml_cuda_dp4a(u1, 0x01010101, sumy);
        sumf[l0 / 4] += delta * sumy;
    }
    const uint16_t* sc = (const uint16_t*) bq1->scales;
    iq1m_scale_t scale;
    scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000);
    const float d = __half2float(scale.f16) * __low2float(bq8_1[iqs].ds);
    const int tmp = sc[iqs / 2] >> (6 * (iqs % 2));
    const int sc0 = 2 * ((tmp >> 0) & 0x07) + 1;
    const int sc1 = 2 * ((tmp >> 3) & 0x07) + 1;
    return d * ((sumi[0] + sumf[0]) * sc0 + (sumi[1] + sumf[1]) * sc1);
}

// IQ1_S: one call covers one 32-elem q8_1 chunk (iqs 0..7 within a 256 block); the delta term rides
// the q8_1 block's fp16 sum (ds.y) exactly as vecdotq.cuh does it.
__device__ __forceinline__ float vec_dot_iq1_s_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                    const int& kbx, const int& iqs) {
    const block_iq1_s* bq1 = (const block_iq1_s*) vbq + kbx;
    const int qs_packed = get_int_b2(bq1->qs, iqs);
    const uint8_t* qs = (const uint8_t*) &qs_packed;
    const int qh = bq1->qh[iqs];
    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int grid = iq1s_grid_gpu[qs[l0 / 2] | (((qh >> 3 * (l0 / 2)) & 0x07) << 8)];
        const int grid0 = (grid >> 0) & 0x0F0F0F0F;
        const int grid1 = (grid >> 4) & 0x0F0F0F0F;
        const int u0 = get_int_b4(bq8_1[iqs].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs].qs, l0 + 1);
        sumi = ggml_cuda_dp4a(grid0, u0, sumi);
        sumi = ggml_cuda_dp4a(grid1, u1, sumi);
    }
    const float d1q = __half2float(bq1->d) * (((qh >> 11) & 0x0E) + 1);
    const float delta = -1.0f + IQ1S_DELTA - (qh & 0x8000) * (2.0f * IQ1S_DELTA / 0x8000);
    const float2 ds = __half22float2(bq8_1[iqs].ds);
    return d1q * (ds.x * sumi + ds.y * delta);
}

__device__ __forceinline__ float vec_dot_iq4_nl_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                     const int& kbx, const int& iqs) {
    const block_iq4_nl* bq4 = (const block_iq4_nl*) vbq + kbx;
    const int* q8 = (const int*) bq8_1->qs + iqs;
    int sumi = 0;
#pragma unroll
    for (int l = 0; l < 2; ++l) {
        const int aux_q4 = get_int_b2(bq4->qs, iqs + l);
        const int2 v = get_int_from_table_16(aux_q4, kvalues_iq4nl);
        sumi = ggml_cuda_dp4a(v.x, q8[l + 0], sumi);
        sumi = ggml_cuda_dp4a(v.y, q8[l + 4], sumi);
    }
    const float d = __half2float(bq4->d) * __low2float(bq8_1->ds);
    return d * sumi;
}

// MXFP4 (vecdotq.cuh's vec_dot_mxfp4_q8_1): 32 E2M1 values and one E8M0 exponent a block, 17 bytes (no alignment: the
// values are read a byte at a time).  The table holds twice the E2M1 values, so the scale is halved.
__device__ __forceinline__ int get_int_b1(const void* x, const int& i32) {
    const uint8_t* x8 = (const uint8_t*) x;
    int x32 = x8[4 * i32 + 0] << 0;
    x32 |= x8[4 * i32 + 1] << 8;
    x32 |= x8[4 * i32 + 2] << 16;
    x32 |= x8[4 * i32 + 3] << 24;
    return x32;
}
__device__ __forceinline__ float e8m0_to_fp32_half(uint8_t x) {
    const uint32_t bits = x < 2 ? 0x00200000u << x : (uint32_t) (x - 1) << 23;   // 2^(x - 127) / 2
    return __uint_as_float(bits);
}
__device__ __forceinline__ float vec_dot_mxfp4_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                    const int& kbx, const int& iqs) {
    const block_mxfp4* bq4 = (const block_mxfp4*) vbq + kbx;
    const int* q8 = (const int*) bq8_1->qs + iqs;
    int sumi = 0;
#pragma unroll
    for (int l = 0; l < 2; ++l) {
        const int aux_q4 = get_int_b1(bq4->qs, iqs + l);
        const int2 v = get_int_from_table_16(aux_q4, kvalues_mxfp4);
        sumi = ggml_cuda_dp4a(v.x, q8[l + 0], sumi);
        sumi = ggml_cuda_dp4a(v.y, q8[l + 4], sumi);
    }
    return e8m0_to_fp32_half(bq4->e) * __low2float(bq8_1->ds) * sumi;
}

// Q4_0 / Q4_1 / Q5_1 / Q8_0 (vecdotq.cuh's vec_dot_*_q8_1 + their _impl<VDR 2>, unchanged): the plain 32-value
// formats some of unsloth's quants keep a few expert tensors in (Qwen4 UD-Q6_K's Q8_0 ones, its Q8_0 quant, Gemma 4's
// Q4_1 / Q5_1 downs) - for native_expert_grouped.  One call covers half a block (iqs 0 or 2; Q8_0: a quarter, 0..6).
__device__ __forceinline__ float vec_dot_q4_0_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                   const int& kbx, const int& iqs) {
    const block_q4_0* b = (const block_q4_0*) vbq + kbx;
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int v = get_int_b2(b->qs, iqs + i);
        sumi = ggml_cuda_dp4a((v >> 0) & 0x0F0F0F0F, get_int_b4(bq8_1->qs, iqs + i), sumi);
        sumi = ggml_cuda_dp4a((v >> 4) & 0x0F0F0F0F, get_int_b4(bq8_1->qs, iqs + i + QI4_0), sumi);
    }
    const float2 ds8f = __half22float2(bq8_1->ds);
    return __half2float(b->d) * (sumi * ds8f.x - (8 * 2 / QI4_0) * ds8f.y);
}
__device__ __forceinline__ float vec_dot_q4_1_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                   const int& kbx, const int& iqs) {
    const block_q4_1* b = (const block_q4_1*) vbq + kbx;
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int v = get_int_b4(b->qs, iqs + i);
        sumi = ggml_cuda_dp4a((v >> 0) & 0x0F0F0F0F, get_int_b4(bq8_1->qs, iqs + i), sumi);
        sumi = ggml_cuda_dp4a((v >> 4) & 0x0F0F0F0F, get_int_b4(bq8_1->qs, iqs + i + QI4_1), sumi);
    }
    const float2 dm4f = __half22float2(b->dm), ds8f = __half22float2(bq8_1->ds);
    return sumi * (dm4f.x * ds8f.x) + (dm4f.y * ds8f.y) / (QI8_1 / (2 * QR4_1));
}
__device__ __forceinline__ float vec_dot_q5_1_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                   const int& kbx, const int& iqs) {
    const block_q5_1* b = (const block_q5_1*) vbq + kbx;
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int vl = get_int_b4(b->qs, iqs + i);
        const int vh = get_int_b4(b->qh, 0) >> (4 * (iqs + i));
        int vi0 = (vl >> 0) & 0x0F0F0F0F;
        vi0 |= (vh << 4) & 0x00000010;
        vi0 |= (vh << 11) & 0x00001000;
        vi0 |= (vh << 18) & 0x00100000;
        vi0 |= (vh << 25) & 0x10000000;
        sumi = ggml_cuda_dp4a(vi0, get_int_b4(bq8_1->qs, iqs + i), sumi);
        int vi1 = (vl >> 4) & 0x0F0F0F0F;
        vi1 |= (vh >> 12) & 0x00000010;
        vi1 |= (vh >> 5) & 0x00001000;
        vi1 |= (vh << 2) & 0x00100000;
        vi1 |= (vh << 9) & 0x10000000;
        sumi = ggml_cuda_dp4a(vi1, get_int_b4(bq8_1->qs, iqs + i + QI5_1), sumi);
    }
    const float2 dm5f = __half22float2(b->dm), ds8f = __half22float2(bq8_1->ds);
    return sumi * (dm5f.x * ds8f.x) + (dm5f.y * ds8f.y) / (QI5_1 / 2);
}
__device__ __forceinline__ float vec_dot_q8_0_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                   const int& kbx, const int& iqs) {
    const block_q8_0* b = (const block_q8_0*) vbq + kbx;
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) sumi = ggml_cuda_dp4a(get_int_b2(b->qs, iqs + i), get_int_b4(bq8_1->qs, iqs + i), sumi);
    return __half2float(b->d) * __low2float(bq8_1->ds) * sumi;
}

// BF16 weights (unsloth's Qwen4 UD-Q8_K_XL keeps one layer's experts unquantized) against the Q8_1 activations: a
// call covers 8 of a 32-value run (iqs 0, 2, 4, 6: the activation's ints iqs and iqs + 1), FP32 sums
__device__ __forceinline__ float vec_dot_bf16_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                   const int& kbx, const int& iqs) {
    const uint16_t* w = (const uint16_t*) vbq + (size_t) kbx * 32 + 4 * iqs;
    float sum = 0.0f;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int q = get_int_b4(bq8_1->qs, iqs + h);
#pragma unroll
        for (int b = 0; b < 4; ++b)
            sum += __uint_as_float((uint32_t) w[4 * h + b] << 16) * (float) (int8_t) (q >> (8 * b));
    }
    return sum * __low2float(bq8_1->ds);
}

// Q5_0 (vecdotq.cuh's vec_dot_q5_0_q8_1 + _impl<VDR 2>, unchanged): unsloth's Qwen3.8 UD-IQ2_XS keeps one layer's
// routed down experts (blk.4) in this format.  One call covers half a 32-value block (iqs 0 or 2).
__device__ __forceinline__ float vec_dot_q5_0_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                   const int& kbx, const int& iqs) {
    const block_q5_0* bq5_0 = (const block_q5_0*) vbq + kbx;
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int vl = get_int_b2(bq5_0->qs, iqs + i);
        const int vh = get_int_b2(bq5_0->qh, 0) >> (4 * (iqs + i));
        const int u0 = get_int_b4(bq8_1->qs, iqs + i);
        const int u1 = get_int_b4(bq8_1->qs, iqs + i + QI5_0);
        int vi0 = (vl >> 0) & 0x0F0F0F0F;
        vi0 |= (vh << 4) & 0x00000010;
        vi0 |= (vh << 11) & 0x00001000;
        vi0 |= (vh << 18) & 0x00100000;
        vi0 |= (vh << 25) & 0x10000000;
        sumi = ggml_cuda_dp4a(vi0, u0, sumi);
        int vi1 = (vl >> 4) & 0x0F0F0F0F;
        vi1 |= (vh >> 12) & 0x00000010;
        vi1 |= (vh >> 5) & 0x00001000;
        vi1 |= (vh << 2) & 0x00100000;
        vi1 |= (vh << 9) & 0x10000000;
        sumi = ggml_cuda_dp4a(vi1, u1, sumi);
    }
    const float d5 = __half2float(bq5_0->d);
    const float2 ds8f = __half22float2(bq8_1->ds);
    return d5 * (sumi * ds8f.x - (16 * 2 / QI5_0) * ds8f.y);
}

// IQ4_XS: 256 values as 8 sub-blocks of 32 (6-bit scale each); one call covers one sub-block (iqs = 4 * sub-block),
// and `bq8_1` is the super-block's first q8_1 block, so the call's activation is bq8_1[iqs / 4].  Strata's Qwen IQ3_S
// file keeps one layer's routed gate/up experts in this format.
__device__ __forceinline__ float vec_dot_iq4_xs_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                     const int& kbx, const int& iqs) {
    const block_iq4_xs* bq4 = (const block_iq4_xs*) vbq + kbx;
    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int aux_q4 = get_int_b4(bq4->qs, iqs + j);
        const int2 v = get_int_from_table_16(aux_q4, kvalues_iq4nl);
        const int u0 = get_int_b4(bq8_1[iqs / 4].qs, j + 0);
        const int u1 = get_int_b4(bq8_1[iqs / 4].qs, j + 4);
        sumi = ggml_cuda_dp4a(v.x, u0, sumi);
        sumi = ggml_cuda_dp4a(v.y, u1, sumi);
    }
    const int ls = ((bq4->scales_l[iqs / 8] >> (iqs & 0x04)) & 0x0F) | (((bq4->scales_h >> (iqs / 2)) & 0x03) << 4);
    sumi *= ls - 32;
    const float d = __half2float(bq4->d) * __low2float(bq8_1[iqs / 4].ds);
    return d * sumi;
}

// Q5_K: 256 values, 8 sub-blocks of 32 with 6-bit scales and mins; one call covers 2 x 4 values of two sub-blocks
// (VDR 2).  Q4_K / Q5_K experts take it.  vecdotq.cuh's vec_dot_q5_K_q8_1 and its _impl_vmmq at
// the pinned commit (the branch-free scale unpacking).
__device__ __forceinline__ float vec_dot_q5_K_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                   const int& kbx, const int& iqs) {
    const block_q5_K* bq5_K = (const block_q5_K*) vbq + kbx;
    int vl[2], vh[2], u[2 * QR5_K];
    float d8[QR5_K];
    const int bq8_offset = QR5_K * ((iqs / 2) / (QI8_1 / 2));
    const int* ql = (const int*) (bq5_K->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
    const int* qh = (const int*) (bq5_K->qh + 4 * ((iqs / 2) % 4));
    vl[0] = ql[0];
    vl[1] = ql[4];
    vh[0] = qh[0] >> bq8_offset;
    vh[1] = qh[4] >> bq8_offset;
    const uint16_t* scales = (const uint16_t*) bq5_K->scales;
    const int j = bq8_offset / 2;
    const int jm = j & 1;
    const uint32_t s0 = scales[jm + 0];
    const uint32_t s2 = scales[jm + 2];
    const uint32_t s4 = scales[jm + 4];
    const uint32_t hi = (uint32_t) -(int32_t) (j >= 2);
    uint16_t aux[2];
    aux[0] = (uint16_t) (((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
    aux[1] = (uint16_t) (((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
    const uint8_t* sc = (const uint8_t*) aux;
    const uint8_t* m = sc + 2;
#pragma unroll
    for (int i = 0; i < QR5_K; ++i) {
        const block_q8_1* bq8i = bq8_1 + bq8_offset + i;
        d8[i] = __low2float(bq8i->ds);
        const int* q8 = (const int*) bq8i->qs + ((iqs / 2) % 4);
        u[2 * i + 0] = q8[0];
        u[2 * i + 1] = q8[4];
    }
    float sumf_d = 0.0f, sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < QR5_K; ++i) {
        const int vl0i = (vl[0] >> (4 * i)) & 0x0F0F0F0F;
        const int vl1i = (vl[1] >> (4 * i)) & 0x0F0F0F0F;
        const int vh0i = ((vh[0] >> i) << 4) & 0x10101010;
        const int vh1i = ((vh[1] >> i) << 4) & 0x10101010;
        const int v0i = vl0i | vh0i;
        const int v1i = vl1i | vh1i;
        const int dot1 = ggml_cuda_dp4a(v0i, u[2 * i + 0], ggml_cuda_dp4a(v1i, u[2 * i + 1], 0));
        const int dot2 = ggml_cuda_dp4a(0x01010101, u[2 * i + 0], ggml_cuda_dp4a(0x01010101, u[2 * i + 1], 0));
        sumf_d += d8[i] * (dot1 * sc[i]);
        sumf_m += d8[i] * (dot2 * m[i]);
    }
    const float2 dm5f = __half22float2(bq5_K->dm);
    return dm5f.x * sumf_d - dm5f.y * sumf_m;
}

// ---------------------------------------------------------------- Gyro's trellis types (AgentionAI: tq_types.hpp)
// src/kernels/cpu/tq_rows.hpp says what a block is.  A call is a lane of 16 weights - four steps, eight of the pair
// types - against half a q8_1 block.
// the states of steps 4q .. 4q + 3 (their low 15 bits; what is above them is noise)
template<int TY>
__device__ __forceinline__ void tq_states(const uint8_t* __restrict__ qs8, int q, uint32_t* st) {
    constexpr int K = tq_bits(TY);
    const uint16_t* qs = (const uint16_t*) qs8;   // (a block has an even size: 2-byte aligned)
    if constexpr (K == 8) {   // a step's state: the byte before it, then its own
        const uint32_t v = qs[2 * q] | (uint32_t) qs[2 * q + 1] << 16;
        st[0] = (uint32_t) qs8[(4 * q + 31) & 31] << 8 | (v & 0xFF);
        st[1] = (v & 0xFF) << 8 | (v >> 8 & 0xFF);
        st[2] = (v & 0xFF00) | (v >> 16 & 0xFF);
        st[3] = (v >> 8 & 0xFF00) | v >> 24;
    } else {                  // the windows at bits (S - 1 - t) K of the stream: all four in 3 K + 15 bits from the last one's
        constexpr int S = tq_steps(TY), NW = S * K / 16;
        const int o = (S - 4 - 4 * q) * K, i = o >> 4, r = o & 15;
        const uint64_t v = (uint64_t) qs[i] | (uint64_t) qs[i + 1 < NW ? i + 1 : i + 1 - NW] << 16 |
                           (uint64_t) qs[i + 2 < NW ? i + 2 : i + 2 - NW] << 32 |
                           (uint64_t) qs[i + 3 < NW ? i + 3 : i + 3 - NW] << 48;
#pragma unroll
        for (int j = 0; j < 4; ++j) st[j] = (uint32_t) (v >> (r + (3 - j) * K));
    }
}
// the 16 weights of lane l as four ints of int8, times the block's scale and TQ_LUT_I8_SCALE
template<int TY>
__device__ __forceinline__ void tq_lane(const uint8_t* __restrict__ block, int l, int* w) {
    uint32_t st[4];
    if constexpr (tq_steps(TY) == 64) {   // two weights a step
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            tq_states<TY>(block + 2, 2 * l + h, st);
#pragma unroll
            for (int j = 0; j < 4; ++j) st[j] = tq_lut_i8[(st[j] & 0x7FFFu) * 0x9E3779B1u >> 21];
            w[2 * h] = (int) (st[0] | st[1] << 16);
            w[2 * h + 1] = (int) (st[2] | st[3] << 16);
        }
    } else {
        tq_states<TY>(block + 2, l, st);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t x = (st[j] & 0x7FFFu) * 0x9E3779B1u;
            w[j] = (int) ((uint32_t) tq_lut_i8[x >> 21] | (uint32_t) tq_lut_i8[(x >> 10) & 2047u] << 16);
        }
    }
}
template<int TY>
__device__ __forceinline__ float vec_dot_tq_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                 const int& kbx, const int& l) {
    const uint8_t* b = (const uint8_t*) vbq + (size_t) kbx * tq_block_bytes(TY);
    int w[4];
    tq_lane<TY>(b, l, w);
    const block_q8_1* y = bq8_1 + l / 2;
    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) sumi = ggml_cuda_dp4a(w[j], get_int_b4(y->qs, 4 * (l & 1) + j), sumi);
    return __half2float(*(const __half*) b) * TQ_LUT_I8_SCALE * __low2float(y->ds) * (float) sumi;
}
// a matrix of n weights as Q8_0 blocks, with the same int8 weights: block x's lane of 16 by a warp's lane
template<int TY>
__global__ void tq_to_q8_0_kernel(const uint8_t* __restrict__ w, block_q8_0* __restrict__ y, int64_t n) {
    STRATA_PDL_ENTRY();
    const int64_t at = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;   // (a thread: 16 weights)
    if (at >= n / 16) return;
    const uint8_t* b = w + (size_t) (at / 8) * tq_block_bytes(TY);
    int v[4];
    tq_lane<TY>(b, (int) (at % 8), v);
    block_q8_0* q = y + at / 2;
    uint16_t* out = (uint16_t*) q->qs + 8 * (at & 1);     // (Q8_0's 34 bytes: 2-byte aligned)
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        out[2 * j] = (uint16_t) v[j];
        out[2 * j + 1] = (uint16_t) ((uint32_t) v[j] >> 16);
    }
    if ((at & 1) == 0) *(__half*) &q->d = __float2half(__half2float(*(const __half*) b) * TQ_LUT_I8_SCALE);
}

// Gyro's rotation (strata/artifact/hadamard.hpp) of a warp's 128 values: v[j] the value at 32 j + lane, already times its
// sign, and at 32 j + lane of the result
__device__ __forceinline__ void rotate128_warp(float* v, int lane) {
#pragma unroll
    for (int h = 1; h < 32; h <<= 1)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float o = __shfl_xor_sync(0xffffffffu, v[j], h);
            v[j] = lane & h ? o - v[j] : v[j] + o;
        }
    const float a = v[0] + v[1], b = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3];
    const float k = 0.08838834764831845f;   // 1 / sqrt(128)
    v[0] = (a + c) * k;
    v[1] = (b + d) * k;
    v[2] = (a - c) * k;
    v[3] = (b - d) * k;
}
// rows of n values, a multiple of 128, in place: a warp a 128-value piece, the signs those of a row
__global__ void rotate128_kernel(float* x, const float* __restrict__ signs, int n, int rows) {
    STRATA_PDL_ENTRY();
    const long piece = (long) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int per = n / 128, lane = threadIdx.x & 31;
    if (piece >= (long) per * rows) return;
    float* p = x + piece * 128;
    const float* sg = signs + (piece % per) * 128;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = p[32 * j + lane] * sg[32 * j + lane];
    rotate128_warp(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) p[32 * j + lane] = v[j];
}

// ---------------------------------------------------------------- the formats
// qk = values per block, ipb = dot calls per block (qi / vdr), step = the iqs stride between calls.
template<int TY> struct Fmt;
template<> struct Fmt<16> { static constexpr int qk = 256, ipb = 8, step = 2;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq2_xxs_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<17> { static constexpr int qk = 256, ipb = 8, step = 2;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq2_xs_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<18> { static constexpr int qk = 256, ipb = 8, step = 2;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq3_xxs_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<20> { static constexpr int qk = 32, ipb = 2, step = 2;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq4_nl_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<39> { static constexpr int qk = 32, ipb = 2, step = 2;   // MXFP4: QI 4 / VDR 2
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_mxfp4_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<2> { static constexpr int qk = 32, ipb = 2, step = 2;    // Q4_0: QI4_0 4 / VDR 2
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q4_0_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<3> { static constexpr int qk = 32, ipb = 2, step = 2;    // Q4_1: QI4_1 4 / VDR 2
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q4_1_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<7> { static constexpr int qk = 32, ipb = 2, step = 2;    // Q5_1: QI5_1 4 / VDR 2
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q5_1_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<8> { static constexpr int qk = 32, ipb = 4, step = 2;    // Q8_0: QI8_0 8 / VDR 2
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q8_0_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<30> { static constexpr int qk = 32, ipb = 4, step = 2;   // BF16, a 32-value run as a "block"
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_bf16_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<6> { static constexpr int qk = 32, ipb = 2, step = 2;    // Q5_0: QI5_0 4 / VDR 2
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q5_0_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<21> { static constexpr int qk = 256, ipb = 8, step = 2;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq3_s_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<23> { static constexpr int qk = 256, ipb = 8, step = 4;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq4_xs_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<22> { static constexpr int qk = 256, ipb = 8, step = 2;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq2_s_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<29> { static constexpr int qk = 256, ipb = 8, step = 1;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq1_m_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<19> { static constexpr int qk = 256, ipb = 8, step = 1;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq1_s_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<13> { static constexpr int qk = 256, ipb = 16, step = 2;   // QI5_K 32 / VDR 2
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q5_K_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<42> { static constexpr int qk = 64, ipb = 2, step = 1;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q2_0_q8_1(v, y, kbx, iqs); } };
template<int TY> struct FmtTq { static constexpr int qk = 128, ipb = 8, step = 1;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_tq_q8_1<TY>(v, y, kbx, iqs); } };
template<> struct Fmt<144> : FmtTq<144> {};
template<> struct Fmt<145> : FmtTq<145> {};
template<> struct Fmt<146> : FmtTq<146> {};
template<> struct Fmt<147> : FmtTq<147> {};
template<> struct Fmt<148> : FmtTq<148> {};
template<> struct Fmt<149> : FmtTq<149> {};
template<> struct Fmt<150> : FmtTq<150> {};
template<> struct Fmt<151> : FmtTq<151> {};
#include "iq_kquant.cuh"   // Fmt<10> .. Fmt<14>, the K-quants (Q2_K .. Q6_K) for native_expert_grouped

// ---------------------------------------------------------------- decode once, apply per token (after Basalt, MIT)
// A format with a Split has its dot cut in two: `load` (the weight side of one call: the grid lookups, the signs, the
// scale) and `apply` (the activation side: the dp4a chain and the same integer and float steps as Fmt<TY>::dot).
// apply(load(..)) is the dot's arithmetic on the same values, so a column is bit-identical to Fmt<TY>::dot's
// (hit_multi_parity checks it); several tokens of a group share one load.  The IQ3_XXS grid can come from shared memory.
template<int TY> struct Split;
template<int TY> inline constexpr bool kSplit = false;
template<> inline constexpr bool kSplit<18> = true;
template<> struct Split<18> {   // IQ3_XXS
    struct W { int g[8]; int ls; float dw; };
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ grid) {
        const block_iq3_xxs* bq3 = (const block_iq3_xxs*) vbq + kbx;
        const int2 q3_packed = make_int2(get_int_b2(bq3->qs, iqs), get_int_b2(bq3->qs, iqs + 1));
        const uint8_t* q3 = (const uint8_t*) &q3_packed;
        const uint32_t aux32 = get_int_b2(bq3->qs, QK_K / 16 + iqs / 2);
        W r;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int2 grid_pos = make_int2(grid[q3[l0 + 0]], grid[q3[l0 + 1]]);
            const uint32_t signs = unpack_ksigns(aux32 >> (7 * l0 / 2));
            const int signs0 = __vcmpne4(signs & 0x08040201, 0);
            r.g[l0 + 0] = __vsub4(grid_pos.x ^ signs0, signs0);
            const int signs1 = __vcmpne4(signs & 0x80402010, 0);
            r.g[l0 + 1] = __vsub4(grid_pos.y ^ signs1, signs1);
        }
        r.ls = aux32 >> 28;
        r.dw = __half2float(bq3->d);
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) sumi = ggml_cuda_dp4a(r.g[j], get_int_b4(bq8_1[iqs / 2].qs, j), sumi);
        sumi = (r.ls * sumi + sumi / 2) / 2;
        const float d = r.dw * __low2float(bq8_1[iqs / 2].ds);
        return d * sumi;
    }
};
template<> inline constexpr bool kSplit<23> = true;
template<> struct Split<23> {   // IQ4_XS
    struct W { int2 v[4]; int ls; float dw; };
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__) {
        const block_iq4_xs* bq4 = (const block_iq4_xs*) vbq + kbx;
        W r;
#pragma unroll
        for (int j = 0; j < 4; ++j) r.v[j] = get_int_from_table_16(get_int_b4(bq4->qs, iqs + j), kvalues_iq4nl);
        r.ls = ((bq4->scales_l[iqs / 8] >> (iqs & 0x04)) & 0x0F) | (((bq4->scales_h >> (iqs / 2)) & 0x03) << 4);
        r.dw = __half2float(bq4->d);
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            sumi = ggml_cuda_dp4a(r.v[j].x, get_int_b4(bq8_1[iqs / 4].qs, j + 0), sumi);
            sumi = ggml_cuda_dp4a(r.v[j].y, get_int_b4(bq8_1[iqs / 4].qs, j + 4), sumi);
        }
        sumi *= r.ls - 32;
        const float d = r.dw * __low2float(bq8_1[iqs / 4].ds);
        return d * sumi;
    }
};
template<> inline constexpr bool kSplit<20> = true;
template<> struct Split<20> {   // IQ4_NL
    struct W { int2 v[2]; float dw; };
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__) {
        const block_iq4_nl* bq4 = (const block_iq4_nl*) vbq + kbx;
        W r;
#pragma unroll
        for (int l = 0; l < 2; ++l) r.v[l] = get_int_from_table_16(get_int_b2(bq4->qs, iqs + l), kvalues_iq4nl);
        r.dw = __half2float(bq4->d);
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        const int* q8 = (const int*) bq8_1->qs + iqs;
        int sumi = 0;
#pragma unroll
        for (int l = 0; l < 2; ++l) {
            sumi = ggml_cuda_dp4a(r.v[l].x, q8[l + 0], sumi);
            sumi = ggml_cuda_dp4a(r.v[l].y, q8[l + 4], sumi);
        }
        const float d = r.dw * __low2float(bq8_1->ds);
        return d * sumi;
    }
};

template<int TY> struct SplitTq {   // Gyro's trellis types
    struct W { int v[4]; float dw; };
    __device__ static W load(const void* __restrict__ vbq, int kbx, int l, const uint32_t* __restrict__) {
        const uint8_t* b = (const uint8_t*) vbq + (size_t) kbx * tq_block_bytes(TY);
        W r;
        tq_lane<TY>(b, l, r.v);
        r.dw = __half2float(*(const __half*) b) * TQ_LUT_I8_SCALE;
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int l) {
        const block_q8_1* y = bq8_1 + l / 2;
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) sumi = ggml_cuda_dp4a(r.v[j], get_int_b4(y->qs, 4 * (l & 1) + j), sumi);
        return r.dw * __low2float(y->ds) * (float) sumi;
    }
};
template<> inline constexpr bool kSplit<144> = true;
template<> inline constexpr bool kSplit<145> = true;
template<> inline constexpr bool kSplit<146> = true;
template<> inline constexpr bool kSplit<147> = true;
template<> inline constexpr bool kSplit<148> = true;
template<> inline constexpr bool kSplit<149> = true;
template<> inline constexpr bool kSplit<150> = true;
template<> inline constexpr bool kSplit<151> = true;
template<> struct Split<144> : SplitTq<144> {};
template<> struct Split<145> : SplitTq<145> {};
template<> struct Split<146> : SplitTq<146> {};
template<> struct Split<147> : SplitTq<147> {};
template<> struct Split<148> : SplitTq<148> {};
template<> struct Split<149> : SplitTq<149> {};
template<> struct Split<150> : SplitTq<150> {};
template<> struct Split<151> : SplitTq<151> {};

// The IQ3_XXS grid (256 words) in a block's shared memory: every thread of the block calls it before any returns.
template<int TY> inline constexpr bool kStageGrid = TY == 18;
template<int TY>
__device__ __forceinline__ const uint32_t* stage_grid(uint32_t* buf) {
    if constexpr (kStageGrid<TY>) {
        for (int i = threadIdx.x; i < 256; i += blockDim.x) buf[i] = iq3xxs_grid[i];
        __syncthreads();
        return buf;
    } else {
        return nullptr;
    }
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// One row against one q8_1 activation, the whole warp: call k = (block, part) is lane-strided.
template<int TY>
__device__ __forceinline__ float row_dot(const uint8_t* row, const block_q8_1* x, int nb, int lane) {
    using F = Fmt<TY>;
    float s = 0.0f;
    for (int k = lane; k < nb * F::ipb; k += 32) {
        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        s += F::dot(row, x + kbx * (F::qk / 32), kbx, iqs);
    }
    return warp_sum(s);
}

/// One row against NC q8_1 activations at once.
///
/// row_dot() is called once per activation column and re-reads and re-dequantises the SAME weight bytes
/// each time, so a k-column batch paid the weight traffic k times.  Here the block index is the OUTER loop:
/// one block is loaded and decoded once and applied to every column.  The per-lane accumulation order is
/// unchanged (same k, same stride, same warp_sum), so each column is bit-identical to the single-column
/// call - this is a scheduling change, not an arithmetic one (tests/iq_mmvq_parity_test.cu checks it over
/// every supported format and width).
template<int TY, int NC>
__device__ __forceinline__ void row_dot_multi(const uint8_t* row, const block_q8_1* x, int xb, int nb, int lane,
                                              float* s, const uint32_t* grid = nullptr) {
    using F = Fmt<TY>;
    for (int k = lane; k < nb * F::ipb; k += 32) {
        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const block_q8_1* base = x + (size_t) kbx * (F::qk / 32);
        if constexpr (kSplit<TY>) {   // the weight side decoded once for the NC columns
            if constexpr (TY != 18) (void) grid;
            const typename Split<TY>::W w = Split<TY>::load(row, kbx, iqs, TY == 18 && grid == nullptr ? iq3xxs_grid : grid);
#pragma unroll
            for (int c = 0; c < NC; ++c) s[c] += Split<TY>::apply(w, base + (size_t) c * (size_t) xb, iqs);
        } else {
#pragma unroll
            for (int c = 0; c < NC; ++c) s[c] += F::dot(row, base + (size_t) c * (size_t) xb, kbx, iqs);
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) s[c] = warp_sum(s[c]);
}

/// row_dot_multi's gather form: NC activations anywhere (a group's entries point at their tokens' rows).  The
/// same per-lane order and warp_sum as row_dot, so each column is bit-identical to it.
template<int TY, int NC>
__device__ __forceinline__ void row_dot_gather(const uint8_t* row, const block_q8_1* const* xs, int nb, int lane,
                                               float* s, const uint32_t* grid = nullptr) {
    using F = Fmt<TY>;
    for (int k = lane; k < nb * F::ipb; k += 32) {
        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const size_t off = (size_t) kbx * (F::qk / 32);
        if constexpr (kSplit<TY>) {
            if constexpr (TY != 18) (void) grid;
            const typename Split<TY>::W w = Split<TY>::load(row, kbx, iqs, TY == 18 && grid == nullptr ? iq3xxs_grid : grid);
#pragma unroll
            for (int c = 0; c < NC; ++c) s[c] += Split<TY>::apply(w, xs[c] + off, iqs);
        } else {
#pragma unroll
            for (int c = 0; c < NC; ++c) s[c] += F::dot(row, xs[c] + off, kbx, iqs);
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) s[c] = warp_sum(s[c]);
}

template<int TY, int NC>
__global__ void __launch_bounds__(128) mmvq_multi_kernel(const uint8_t* __restrict__ w, size_t row_bytes,
                                                         const block_q8_1* __restrict__ x, float* __restrict__ y,
                                                         int n_in, int n_out, int ncols) {
    STRATA_PDL_ENTRY();
    const int row = blockIdx.x * 4 + threadIdx.y;
    if (row >= n_out) return;
    const int lane = threadIdx.x;
    const int nb = n_in / Fmt<TY>::qk;
    const int xb = n_in / 32;
    const uint8_t* wr = w + (size_t) row * row_bytes;
    int c0 = 0;
    for (; c0 + NC <= ncols; c0 += NC) {
        float s[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) s[c] = 0.0f;
        row_dot_multi<TY, NC>(wr, x + (size_t) c0 * (size_t) xb, xb, nb, lane, s);
        if (lane == 0) {
#pragma unroll
            for (int c = 0; c < NC; ++c) y[(size_t) (c0 + c) * (size_t) n_out + (size_t) row] = s[c];
        }
    }
    for (; c0 < ncols; ++c0) {                 // the tail: the single-column form
        const float s = row_dot<TY>(wr, x + (size_t) c0 * (size_t) xb, nb, lane);
        if (lane == 0) y[(size_t) c0 * (size_t) n_out + (size_t) row] = s;
    }
}

template<int TY>
__global__ void __launch_bounds__(128) mmvq_kernel(const uint8_t* __restrict__ w, size_t row_bytes,
                                                   const block_q8_1* __restrict__ x, float* __restrict__ y, int n_in,
                                                   int n_out, int ncols);

/// The widest column group a batch supports; a single column keeps the plain kernel.
template<int TY>
inline void launch_mmvq(const uint8_t* W, size_t rb, const block_q8_1* X, float* y, int n_in, int n_out, int ncols,
                        const dim3& grid, const dim3& block, cudaStream_t s) {
    if (ncols >= 8)
        strata::kernels::pdl::launch(mmvq_multi_kernel<TY, 8>, grid, block, 0, s, W, rb, X, y, n_in, n_out, ncols);
    else if (ncols >= 4)
        strata::kernels::pdl::launch(mmvq_multi_kernel<TY, 4>, grid, block, 0, s, W, rb, X, y, n_in, n_out, ncols);
    else if (ncols >= 2)
        strata::kernels::pdl::launch(mmvq_multi_kernel<TY, 2>, grid, block, 0, s, W, rb, X, y, n_in, n_out, ncols);
    else
        strata::kernels::pdl::launch(mmvq_kernel<TY>, grid, block, 0, s, W, rb, X, y, n_in, n_out, ncols);
}

template<int TY>
__global__ void __launch_bounds__(128) mmvq_kernel(const uint8_t* __restrict__ w, size_t row_bytes,
                                                   const block_q8_1* __restrict__ x, float* __restrict__ y, int n_in,
                                                   int n_out, int ncols) {
    STRATA_PDL_ENTRY();
    const int row = blockIdx.x * 4 + threadIdx.y;
    if (row >= n_out) return;
    const int lane = threadIdx.x;
    const int nb = n_in / Fmt<TY>::qk;
    const uint8_t* wr = w + (size_t) row * row_bytes;
    for (int c = 0; c < ncols; ++c) {
        const float s = row_dot<TY>(wr, x + (size_t) c * (n_in / 32), nb, lane);
        if (lane == 0) y[(size_t) c * n_out + row] = s;
    }
}

// mmvq_kernel for several matrices at once, one column each (blockIdx.y a matrix: its weights at w.p[y], its column
// x + y * x_stride blocks, its output y + y * n_out): each matrix's rows the same sums as mmvq_kernel gives them
struct MvPtrs { const uint8_t* p[16]; };
template<int TY>
__global__ void __launch_bounds__(128) mmvq_experts_kernel(MvPtrs w, size_t row_bytes, const block_q8_1* __restrict__ x,
                                                           int x_stride, float* __restrict__ y, int n_in, int n_out) {
    STRATA_PDL_ENTRY();
    const int row = blockIdx.x * 4 + threadIdx.y;
    if (row >= n_out) return;
    const int e = blockIdx.y, lane = threadIdx.x;
    const int nb = n_in / Fmt<TY>::qk;
    const float s = row_dot<TY>(w.p[e] + (size_t) row * row_bytes, x + (size_t) e * x_stride, nb, lane);
    if (lane == 0) y[(size_t) e * n_out + row] = s;
}

// ---------------------------------------------------------------- grouped native experts
constexpr int GU_ROWS = 8;     // rows per block (one warp each)

/// A weight row against a group's entries NC at a time (from e, while NC remain): the row is read once for the NC
/// tokens instead of once per token.  Returns the first entry left.  wide = 0 (MANTISSA_HIT_MULTI=0) keeps the
/// one-token-at-a-time loop; the sums are bit-identical either way.
template<int TG, int NC>
__device__ __forceinline__ int hit_rows(const uint8_t* wr, const block_q8_1* xq, int xb, int nb, int lane,
                                        const int32_t* ent_tok, int e, int e1, int wide, float* dst, int64_t n_ff,
                                        int r, const uint32_t* grid) {
    if (!wide) return e;
    for (; e + NC <= e1; e += NC) {
        const block_q8_1* xs[NC];
        float s[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) { xs[c] = xq + (size_t) ent_tok[e + c] * xb; s[c] = 0.0f; }
        row_dot_gather<TG, NC>(wr, xs, nb, lane, s, grid);
        if (lane == 0) {
#pragma unroll
            for (int c = 0; c < NC; ++c) dst[(size_t) (e + c) * n_ff + r] = s[c];
        }
    }
    return e;
}

template<int TG>
__global__ void __launch_bounds__(256) native_gu_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                        const int32_t* __restrict__ grp_start,
                                                        const int32_t* __restrict__ n_groups,
                                                        const int32_t* __restrict__ ent_tok,
                                                        const block_q8_1* __restrict__ xq, NativeExpertLayout L,
                                                        float* __restrict__ gate, float* __restrict__ up, int wide) {
    STRATA_PDL_ENTRY();
    const int ng = *n_groups;
    if ((int) blockIdx.y >= ng) return;
    __shared__ uint32_t grid_buf[kStageGrid<TG> ? 256 : 1];
    const uint32_t* grid = wide ? stage_grid<TG>(grid_buf) : nullptr;   // (before any thread of the block returns)
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * GU_ROWS + warp;             // 0 .. 2*n_ff
    if (row >= 2 * L.n_ff) return;
    const bool is_up = row >= L.n_ff;
    const int r = is_up ? row - (int) L.n_ff : row;
    const size_t w_off = (is_up ? L.up_off : 0) + (size_t) r * L.gu_row;
    const int nb = (int) (L.n_embd / Fmt<TG>::qk), xb = (int) (L.n_embd / 32);
    float* dst = is_up ? up : gate;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {   // the group stride (gridDim.y <= the groups a call can have)
        const uint8_t* wr = (const uint8_t*) grp_ptr[g] + w_off;
        const int e1 = grp_start[g + 1];
        int e = hit_rows<TG, 4>(wr, xq, xb, nb, lane, ent_tok, grp_start[g], e1, wide, dst, L.n_ff, r, grid);
        if (e + 3 == e1) e = hit_rows<TG, 3>(wr, xq, xb, nb, lane, ent_tok, e, e1, wide, dst, L.n_ff, r, grid);
        e = hit_rows<TG, 2>(wr, xq, xb, nb, lane, ent_tok, e, e1, wide, dst, L.n_ff, r, grid);
        for (; e < e1; ++e) {
            const float s = row_dot<TG>(wr, xq + (size_t) ent_tok[e] * xb, nb, lane);
            if (lane == 0) dst[(size_t) e * L.n_ff + r] = s;
        }
    }
}

// A mixed layer's half (gate: UP = false, up: UP = true) by its own type TG: the same rows, dot and stores as
// native_gu_kernel's for that half.  native_expert_grouped launches it twice where the gate and up types differ.
template<int TG, bool UP>
__global__ void __launch_bounds__(256) native_gu_half_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                             const int32_t* __restrict__ grp_start,
                                                             const int32_t* __restrict__ n_groups,
                                                             const int32_t* __restrict__ ent_tok,
                                                             const block_q8_1* __restrict__ xq, NativeExpertLayout L,
                                                             float* __restrict__ dst, int wide) {
    STRATA_PDL_ENTRY();
    const int ng = *n_groups;
    if ((int) blockIdx.y >= ng) return;
    __shared__ uint32_t grid_buf[kStageGrid<TG> ? 256 : 1];
    const uint32_t* grid = wide ? stage_grid<TG>(grid_buf) : nullptr;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * GU_ROWS + warp;              // 0 .. n_ff
    if (r >= L.n_ff) return;
    const size_t w_off = UP ? L.up_off + (size_t) r * L.u_row : (size_t) r * L.gu_row;
    const int nb = (int) (L.n_embd / Fmt<TG>::qk), xb = (int) (L.n_embd / 32);
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const uint8_t* wr = (const uint8_t*) grp_ptr[g] + w_off;
        const int e1 = grp_start[g + 1];
        int e = hit_rows<TG, 4>(wr, xq, xb, nb, lane, ent_tok, grp_start[g], e1, wide, dst, L.n_ff, r, grid);
        if (e + 3 == e1) e = hit_rows<TG, 3>(wr, xq, xb, nb, lane, ent_tok, e, e1, wide, dst, L.n_ff, r, grid);
        e = hit_rows<TG, 2>(wr, xq, xb, nb, lane, ent_tok, e, e1, wide, dst, L.n_ff, r, grid);
        for (; e < e1; ++e) {
            const float s = row_dot<TG>(wr, xq + (size_t) ent_tok[e] * xb, nb, lane);
            if (lane == 0) dst[(size_t) e * L.n_ff + r] = s;
        }
    }
}

template<bool UP>
bool launch_gu_half(int ty, dim3 grid, cudaStream_t s, const unsigned long long* grp_ptr, const int32_t* grp_start,
                    const int32_t* n_groups, const int32_t* ent_tok, const block_q8_1* X, const NativeExpertLayout& L,
                    float* dst, int wide) {
#define MANTISSA_GU_HALF(T) case T: strata::kernels::pdl::launch(native_gu_half_kernel<T, UP>, grid, 256, 0, s, grp_ptr, grp_start, n_groups, \
                                                                                  ent_tok, X, L, dst, wide); return true;
    switch (ty) {
        MANTISSA_GU_HALF(10) MANTISSA_GU_HALF(11) MANTISSA_GU_HALF(12) MANTISSA_GU_HALF(13) MANTISSA_GU_HALF(14)
        MANTISSA_GU_HALF(16) MANTISSA_GU_HALF(17) MANTISSA_GU_HALF(18) MANTISSA_GU_HALF(19) MANTISSA_GU_HALF(20)
        MANTISSA_GU_HALF(21) MANTISSA_GU_HALF(22) MANTISSA_GU_HALF(23) MANTISSA_GU_HALF(29)
        MANTISSA_GU_HALF(2) MANTISSA_GU_HALF(3) MANTISSA_GU_HALF(6) MANTISSA_GU_HALF(7) MANTISSA_GU_HALF(8)
        MANTISSA_GU_HALF(39) MANTISSA_GU_HALF(30)
        MANTISSA_GU_HALF(144) MANTISSA_GU_HALF(145) MANTISSA_GU_HALF(146) MANTISSA_GU_HALF(147)
        MANTISSA_GU_HALF(148) MANTISSA_GU_HALF(149) MANTISSA_GU_HALF(150) MANTISSA_GU_HALF(151)
        default: return false;
    }
#undef MANTISSA_GU_HALF
}

// ggml_gelu's tanh form, as mantissa-gemma4's experts take it: 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))
__device__ __forceinline__ float gelu_tanh_f(float x) {
    return 0.5f * x * (1.0f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x)));
}

__global__ void swiglu_entries_kernel(const float* __restrict__ gate, const float* __restrict__ up, float* __restrict__ h,
                                      float limit, long long n, int gelu) {
    STRATA_PDL_ENTRY();
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (gelu) {   // (Gemma 4's experts: gelu(gate) * up, no limit)
        h[i] = gelu_tanh_f(gate[i]) * up[i];
        return;
    }
    // limit = +inf is the plain unclamped path (qwen4exp, __expf); a finite limit is a clamped
    // swiglu, which needs the precise expf - its parity tolerance is tighter than the
    // intrinsic's argument-scaled error at the |g| ~ 30 the model's gates reach
    if (limit == INFINITY) {
        const float g = gate[i];
        h[i] = (g / (1.0f + __expf(-g))) * up[i];
        return;
    }
    const float g = fminf(gate[i], limit);
    const float u = fminf(fmaxf(up[i], -limit), limit);
    h[i] = (g / (1.0f + expf(-g))) * u;
}

// A group's down rows NC entries at a time (from e, while NC remain): its entries' rows are contiguous in hq.
template<int TD, int NC>
__device__ __forceinline__ int down_rows(const uint8_t* wr, const block_q8_1* hq, int hb, int nb, int lane,
                                         const int32_t* ent_dst, int e, int e1, float* out, int64_t n_embd, int r,
                                         const uint32_t* grid) {
    for (; e + NC <= e1; e += NC) {
        float s[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) s[c] = 0.0f;
        row_dot_multi<TD, NC>(wr, hq + (size_t) e * hb, hb, nb, lane, s, grid);
        if (lane == 0) {
#pragma unroll
            for (int c = 0; c < NC; ++c) out[(size_t) ent_dst[e + c] * n_embd + r] = s[c];
        }
    }
    return e;
}

// A down row of 16 calls (n_ff 512 of an i-quant: 2 blocks of 8) leaves half of row_dot's warp idle: two rows a warp,
// a half-warp each, lane t making the call lane t made.  row_dot's sum is then (s + lane t + 16's 0) and the xor
// 8, 4, 2, 1 steps, which stay inside the half: the same bits.
template<int TY, int NC>
__device__ __forceinline__ void row_dot_h16(const uint8_t* row, const block_q8_1* x, int xb, int t, float* s,
                                            const uint32_t* grid) {
    using F = Fmt<TY>;
    const int kbx = t / F::ipb, iqs = F::step * (t % F::ipb);
    const block_q8_1* base = x + (size_t) kbx * (F::qk / 32);
    if constexpr (kSplit<TY>) {
        if constexpr (TY != 18) (void) grid;
        const typename Split<TY>::W w = Split<TY>::load(row, kbx, iqs, TY == 18 && grid == nullptr ? iq3xxs_grid : grid);
#pragma unroll
        for (int c = 0; c < NC; ++c) s[c] = __fadd_rn(0.0f, Split<TY>::apply(w, base + (size_t) c * (size_t) xb, iqs));
    } else {
        (void) grid;
#pragma unroll
        for (int c = 0; c < NC; ++c) s[c] = __fadd_rn(0.0f, F::dot(row, base + (size_t) c * (size_t) xb, kbx, iqs));
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        s[c] = __fadd_rn(s[c], 0.0f);   // (row_dot's xor-16 step: the idle half's 0)
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) s[c] += __shfl_xor_sync(0xffffffffu, s[c], o);
    }
}

template<int TD, int NC>
__device__ __forceinline__ int down_rows_h16(const uint8_t* wr, const block_q8_1* hq, int hb, int t, bool st,
                                             const int32_t* ent_dst, int e, int e1, float* out, int64_t n_embd, int r,
                                             const uint32_t* grid) {
    for (; e + NC <= e1; e += NC) {
        float s[NC];
        row_dot_h16<TD, NC>(wr, hq + (size_t) e * hb, hb, t, s, grid);
        if (st && t == 0) {
#pragma unroll
            for (int c = 0; c < NC; ++c) out[(size_t) ent_dst[e + c] * n_embd + r] = s[c];
        }
    }
    return e;
}

template<int TD>
__global__ void __launch_bounds__(256) native_down_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                          const unsigned long long* __restrict__ grp_dptr,
                                                          const int32_t* __restrict__ grp_start,
                                                          const int32_t* __restrict__ n_groups,
                                                          const int32_t* __restrict__ ent_dst,
                                                          const block_q8_1* __restrict__ hq, NativeExpertLayout L,
                                                          float* __restrict__ out, int wide, int h16) {
    STRATA_PDL_ENTRY();
    const int ng = *n_groups;
    if ((int) blockIdx.y >= ng) return;
    __shared__ uint32_t grid_buf[kStageGrid<TD> ? 256 : 1];
    const uint32_t* grid = wide ? stage_grid<TD>(grid_buf) : nullptr;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (h16) {   // 16 rows a block, two a warp (the caller checked the row is 16 calls)
        const int r = blockIdx.x * 16 + warp * 2 + (lane >> 4), t = lane & 15;
        if (blockIdx.x * 16 + warp * 2 >= L.n_embd) return;   // (both halves: the shuffles keep the whole warp)
        const bool st = r < L.n_embd;
        const int rr = st ? r : (int) L.n_embd - 1;
        const size_t w_off = L.down_off + (size_t) rr * L.d_row;
        const int hb = (int) (L.n_ff / 32);
        for (int g = blockIdx.y; g < ng; g += gridDim.y) {
            const uint8_t* wr = grp_dptr ? (const uint8_t*) grp_dptr[g] + (w_off - L.down_off) : (const uint8_t*) grp_ptr[g] + w_off;
            const int e1 = grp_start[g + 1];
            int e = grp_start[g];
            if (wide) {
                e = down_rows_h16<TD, 4>(wr, hq, hb, t, st, ent_dst, e, e1, out, L.n_embd, rr, grid);
                if (e + 3 == e1) e = down_rows_h16<TD, 3>(wr, hq, hb, t, st, ent_dst, e, e1, out, L.n_embd, rr, grid);
                e = down_rows_h16<TD, 2>(wr, hq, hb, t, st, ent_dst, e, e1, out, L.n_embd, rr, grid);
            }
            e = down_rows_h16<TD, 1>(wr, hq, hb, t, st, ent_dst, e, e1, out, L.n_embd, rr, wide ? grid : nullptr);
        }
        return;
    }
    const int r = blockIdx.x * 8 + warp;
    if (r >= L.n_embd) return;
    const size_t w_off = L.down_off + (size_t) r * L.d_row;
    const int nb = (int) (L.n_ff / Fmt<TD>::qk), hb = (int) (L.n_ff / 32);
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const uint8_t* wr = grp_dptr ? (const uint8_t*) grp_dptr[g] + (w_off - L.down_off) : (const uint8_t*) grp_ptr[g] + w_off;
        const int e1 = grp_start[g + 1];
        int e = grp_start[g];
        if (wide) {   // 4, a last 3, then 2 at a time
            e = down_rows<TD, 4>(wr, hq, hb, nb, lane, ent_dst, e, e1, out, L.n_embd, r, grid);
            if (e + 3 == e1) e = down_rows<TD, 3>(wr, hq, hb, nb, lane, ent_dst, e, e1, out, L.n_embd, r, grid);
            e = down_rows<TD, 2>(wr, hq, hb, nb, lane, ent_dst, e, e1, out, L.n_embd, r, grid);
        }
        for (; e < e1; ++e) {
            const float s = row_dot<TD>(wr, hq + (size_t) e * hb, nb, lane);
            if (lane == 0) out[(size_t) ent_dst[e] * L.n_embd + r] = s;
        }
    }
}

// ---------------------------------------------------------------- q8_1 (quantize.cu)
__global__ void quantize_q8_1_kernel(const float* __restrict__ x, block_q8_1* __restrict__ y, long long n) {
    STRATA_PDL_ENTRY();
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float xi = x[i];
    float amax = fabsf(xi), sum = xi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
    }
    const float d = fminf(amax / 127.0f, 65504.0f);   // finite in FP16 (upstream #1448); below that nothing changes
    const int8_t q = amax == 0.0f ? 0 : fmaxf(-127.0f, fminf(127.0f, roundf(xi / d)));
    const long long ib = i / 32, iqs = i % 32;
    y[ib].qs[iqs] = q;
    if (iqs == 0) y[ib].ds = make_half2(d, fmaxf(-65504.0f, fminf(65504.0f, sum)));
}

// swiglu_entries_kernel and quantize_q8_1_kernel in one, over the entries the groups use (grp_start[n_groups] of the
// cap_entries the launch covers): the same h, in a register instead of a round trip, so the same q8_1 bits.
__global__ void swiglu_q8_1_entries_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                                           block_q8_1* __restrict__ y, float limit, const int32_t* __restrict__ grp_start,
                                           const int32_t* __restrict__ n_groups, int n_ff, long long cap, int gelu) {
    STRATA_PDL_ENTRY();
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= cap || i >= (long long) grp_start[*n_groups] * n_ff) return;   // (n_ff % 32 == 0: whole warps leave)
    float xi;
    if (gelu) {
        xi = gelu_tanh_f(gate[i]) * up[i];
    } else if (limit == INFINITY) {
        const float g = gate[i];
        xi = (g / (1.0f + __expf(-g))) * up[i];
    } else {
        const float g = fminf(gate[i], limit);
        const float u = fminf(fmaxf(up[i], -limit), limit);
        xi = (g / (1.0f + expf(-g))) * u;
    }
    float amax = fabsf(xi), sum = xi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
    }
    const float d = fminf(amax / 127.0f, 65504.0f);
    const int8_t q = amax == 0.0f ? 0 : fmaxf(-127.0f, fminf(127.0f, roundf(xi / d)));
    const long long ib = i / 32, iqs = i % 32;
    y[ib].qs[iqs] = q;
    if (iqs == 0) y[ib].ds = make_half2(d, fmaxf(-65504.0f, fminf(65504.0f, sum)));
}

// a warp's 32 values as one q8_1 block, as quantize_q8_1_kernel makes it
__device__ __forceinline__ void store_q8_1(block_q8_1* __restrict__ y, float xi, int lane) {
    float amax = fabsf(xi), sum = xi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
    }
    const float d = fminf(amax / 127.0f, 65504.0f);
    y->qs[lane] = amax == 0.0f ? (int8_t) 0 : (int8_t) fmaxf(-127.0f, fminf(127.0f, roundf(xi / d)));
    if (lane == 0) y->ds = make_half2(d, fmaxf(-65504.0f, fminf(65504.0f, sum)));
}

// quantize_q8_1_kernel of the rows rotated (Gyro): x stays as it is; a warp a 128-value piece
__global__ void rotate_quantize_q8_1_kernel(const float* __restrict__ x, const float* __restrict__ signs,
                                            block_q8_1* __restrict__ y, int per, long long pieces) {
    STRATA_PDL_ENTRY();
    const long long piece = (long long) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (piece >= pieces) return;
    const int lane = threadIdx.x & 31;
    const float* p = x + piece * 128;
    const float* sg = signs + (piece % per) * 128;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = p[32 * j + lane] * sg[32 * j + lane];
    rotate128_warp(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) store_q8_1(y + piece * 4 + j, v[j], lane);
}

// swiglu_q8_1_entries_kernel for down matrices stored rotated: h rotated before it is quantized
__global__ void swiglu_rotate_q8_1_entries_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                                                  const float* __restrict__ signs, block_q8_1* __restrict__ y, float limit,
                                                  const int32_t* __restrict__ grp_start,
                                                  const int32_t* __restrict__ n_groups, int n_ff, long long cap, int gelu) {
    STRATA_PDL_ENTRY();
    const long long piece = (long long) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (piece * 128 >= cap || piece * 128 >= (long long) grp_start[*n_groups] * n_ff) return;
    const int lane = threadIdx.x & 31;
    const float* sg = signs + (piece % (n_ff / 128)) * 128;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const long long i = piece * 128 + 32 * j + lane;
        float g = gate[i], u = up[i], h;
        if (gelu) {
            h = gelu_tanh_f(g) * u;
        } else if (limit == INFINITY) {
            h = (g / (1.0f + __expf(-g))) * u;
        } else {
            g = fminf(g, limit);
            u = fminf(fmaxf(u, -limit), limit);
            h = (g / (1.0f + expf(-g))) * u;
        }
        v[j] = h * sg[32 * j + lane];
    }
    rotate128_warp(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) store_q8_1(y + piece * 4 + j, v[j], lane);
}

// ---------------------------------------------------------------- dequant (dequantize.cuh)
template<typename dst_t> __device__ __forceinline__ dst_t cvt(float v);
template<> __device__ __forceinline__ float cvt<float>(float v) { return v; }
template<> __device__ __forceinline__ __half cvt<__half>(float v) { return __float2half(v); }

template<typename dst_t>
__device__ void dq_iq2_xxs(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_iq2_xxs* x = (const block_iq2_xxs*) vx;
    const int64_t il = tid / 8, ib = tid % 8;
    dst_t* y = yy + 32 * ib + 8 * il;
    const uint16_t* q2 = x[ibs].qs + 4 * ib;
    const uint8_t* aux8 = (const uint8_t*) q2;
    const uint8_t* grid = (const uint8_t*) (iq2xxs_grid + aux8[il]);
    const uint32_t aux32 = q2[2] | (q2[3] << 16);
    const float d = (float) x[ibs].d * (0.5f + (aux32 >> 28)) * 0.25f;
    const uint8_t signs = ksigns_iq2xs[(aux32 >> 7 * il) & 127];
    for (int j = 0; j < 8; ++j) y[j] = cvt<dst_t>(d * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f));
}
template<typename dst_t>
__device__ void dq_iq2_xs(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_iq2_xs* x = (const block_iq2_xs*) vx;
    const int64_t il = tid / 8, ib = tid % 8;
    dst_t* y = yy + 32 * ib + 8 * il;
    const uint16_t* q2 = x[ibs].qs + 4 * ib;
    const uint8_t* grid = (const uint8_t*) (iq2xs_grid + (q2[il] & 511));
    const float d = (float) x[ibs].d * (0.5f + ((x[ibs].scales[ib] >> 4 * (il / 2)) & 0xf)) * 0.25f;
    const uint8_t signs = ksigns_iq2xs[q2[il] >> 9];
    for (int j = 0; j < 8; ++j) y[j] = cvt<dst_t>(d * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f));
}
template<typename dst_t>
__device__ void dq_iq2_s(const void* vx, int64_t ibs, dst_t* yy, int tid, const uint64_t* codebook = iq2s_grid) {
    const block_iq2_s* x = (const block_iq2_s*) vx;
    const int64_t il = tid / 8, ib = tid % 8;
    dst_t* y = yy + 32 * ib + 8 * il;
    const uint64_t grid = codebook[x[ibs].qs[4 * ib + il] | ((x[ibs].qh[ib] << (8 - 2 * il)) & 0x300)];
    const float d = (float) x[ibs].d * (0.5f + ((x[ibs].scales[ib] >> 4 * (il / 2)) & 0xf)) * 0.25f;
    const uint8_t signs = x[ibs].qs[QK_K / 8 + 4 * ib + il];
    for (int j = 0; j < 8; ++j)
        y[j] = cvt<dst_t>(d * (uint8_t) (grid >> (8 * j)) * (signs & kmask_iq2xs[j] ? -1.f : 1.f));
}
template<typename dst_t>
__device__ void dq_iq3_xxs(const void* vx, int64_t ibs, dst_t* yy, int tid, const uint32_t* codebook = iq3xxs_grid) {
    const block_iq3_xxs* x = (const block_iq3_xxs*) vx;
    const int64_t il = tid / 8, ib = tid % 8;
    dst_t* y = yy + 32 * ib + 8 * il;
    const uint8_t* q3 = x[ibs].qs + 8 * ib;
    const uint16_t* gas = (const uint16_t*) (x[ibs].qs + QK_K / 4) + 2 * ib;
    const uint32_t grid1 = codebook[q3[2 * il + 0]];
    const uint32_t grid2 = codebook[q3[2 * il + 1]];
    const uint32_t aux32 = gas[0] | (gas[1] << 16);
    const float d = (float) x[ibs].d * (0.5f + (aux32 >> 28)) * 0.5f;
    const uint8_t signs = ksigns_iq2xs[(aux32 >> 7 * il) & 127];
    for (int j = 0; j < 4; ++j) {
        y[j + 0] = cvt<dst_t>(d * (uint8_t) (grid1 >> (8 * j)) * (signs & kmask_iq2xs[j + 0] ? -1.f : 1.f));
        y[j + 4] = cvt<dst_t>(d * (uint8_t) (grid2 >> (8 * j)) * (signs & kmask_iq2xs[j + 4] ? -1.f : 1.f));
    }
}
template<typename dst_t>
__device__ void dq_iq3_s(const void* vx, int64_t ibs, dst_t* yy, int tid, const uint32_t* codebook = iq3s_grid) {
    const block_iq3_s* x = (const block_iq3_s*) vx;
    const int64_t il = tid / 8, ib = tid % 8;
    dst_t* y = yy + 32 * ib + 8 * il;
    const uint8_t* qs = x[ibs].qs + 8 * ib;
    const uint32_t grid1 = codebook[qs[2 * il + 0] | ((x[ibs].qh[ib] << (8 - 2 * il)) & 256)];
    const uint32_t grid2 = codebook[qs[2 * il + 1] | ((x[ibs].qh[ib] << (7 - 2 * il)) & 256)];
    const float d = (float) x[ibs].d * (1 + 2 * ((x[ibs].scales[ib / 2] >> 4 * (ib % 2)) & 0xf));
    const uint8_t signs = x[ibs].signs[4 * ib + il];
    for (int j = 0; j < 4; ++j) {
        y[j + 0] = cvt<dst_t>(d * (uint8_t) (grid1 >> (8 * j)) * (signs & kmask_iq2xs[j + 0] ? -1.f : 1.f));
        y[j + 4] = cvt<dst_t>(d * (uint8_t) (grid2 >> (8 * j)) * (signs & kmask_iq2xs[j + 4] ? -1.f : 1.f));
    }
}
// One 128-value half of an IQ3_S superblock: `h` (0 or 1) selects the sub-blocks ib = 4*h .. 4*h + 3, whose
// values land at the chunk-local positions 0 .. 127 (a WK-128 chunk's own column space, not the superblock's
// 256).  `sub` in 0..15 picks the (il, ib&3) pair that dq_iq3_s reads from a lane's tid, so a warp's lanes
// 0..15 and 16..31 decode two rows at once and a lane still decodes the eight values per row that dq_iq3_s
// gives each of its 32.  d, qs, qh, scales and signs stay indexed by the superblock's sub-block ib, and the
// float d and the sign application are dq_iq3_s's own expressions.
template<typename dst_t>
__device__ void dq_iq3_s_half(const void* vx, int64_t ibs, int h, int sub, dst_t* yy, const uint32_t* codebook = iq3s_grid) {
    const block_iq3_s* x = (const block_iq3_s*) vx;
    const int il = sub >> 2, ib4 = sub & 3, ib = 4 * h + ib4;
    dst_t* y = yy + 32 * ib4 + 8 * il;
    const uint8_t* qs = x[ibs].qs + 8 * ib;
    const uint32_t grid1 = codebook[qs[2 * il + 0] | ((x[ibs].qh[ib] << (8 - 2 * il)) & 256)];
    const uint32_t grid2 = codebook[qs[2 * il + 1] | ((x[ibs].qh[ib] << (7 - 2 * il)) & 256)];
    const float d = (float) x[ibs].d * (1 + 2 * ((x[ibs].scales[ib / 2] >> 4 * (ib % 2)) & 0xf));
    const uint8_t signs = x[ibs].signs[4 * ib + il];
    if constexpr (std::is_same_v<dst_t, __half>) {
        // the eight values are contiguous and eight-aligned: four aligned half2 stores, not eight
#pragma unroll
        for (int j = 0; j < 4; j += 2) {
            const float l0 = d * (float) (uint8_t) (grid1 >> (8 * j)) * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
            const float l1 = d * (float) (uint8_t) (grid1 >> (8 * j + 8)) * (signs & kmask_iq2xs[j + 1] ? -1.f : 1.f);
            const float h0 = d * (float) (uint8_t) (grid2 >> (8 * j)) * (signs & kmask_iq2xs[j + 4] ? -1.f : 1.f);
            const float h1 = d * (float) (uint8_t) (grid2 >> (8 * j + 8)) * (signs & kmask_iq2xs[j + 5] ? -1.f : 1.f);
            *reinterpret_cast<__half2*>(y + j) = __floats2half2_rn(l0, l1);
            *reinterpret_cast<__half2*>(y + j + 4) = __floats2half2_rn(h0, h1);
        }
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            y[j + 0] = cvt<dst_t>(d * (float) (uint8_t) (grid1 >> (8 * j)) * (signs & kmask_iq2xs[j] ? -1.f : 1.f));
            y[j + 4] = cvt<dst_t>(d * (float) (uint8_t) (grid2 >> (8 * j)) * (signs & kmask_iq2xs[j + 4] ? -1.f : 1.f));
        }
    }
}
// The same 128-value half for IQ3_XXS: `h` and `sub` give the sub-block ib = 4*h + (sub & 3) and the value group
// il = sub >> 2 exactly as dq_iq3_s_half, and the codebook, the four-bit gas scale (aux32 bits 28..31) and the
// seven-bit sign group (bits 7*il .. 7*il + 6) are dq_iq3_xxs's own expressions.  Its grid1 holds y[0..3] and
// grid2 y[4..7], so the half path splits the same way dq_iq3_s_half's does.
template<typename dst_t>
__device__ void dq_iq3_xxs_half(const void* vx, int64_t ibs, int h, int sub, dst_t* yy, const uint32_t* codebook = iq3xxs_grid) {
    const block_iq3_xxs* x = (const block_iq3_xxs*) vx;
    const int il = sub >> 2, ib4 = sub & 3, ib = 4 * h + ib4;
    dst_t* y = yy + 32 * ib4 + 8 * il;
    const uint8_t* q3 = x[ibs].qs + 8 * ib;
    const uint16_t* gas = (const uint16_t*) (x[ibs].qs + QK_K / 4) + 2 * ib;
    const uint32_t grid1 = codebook[q3[2 * il + 0]];
    const uint32_t grid2 = codebook[q3[2 * il + 1]];
    const uint32_t aux32 = gas[0] | (gas[1] << 16);
    const float d = (float) x[ibs].d * (0.5f + (aux32 >> 28)) * 0.5f;
    const uint8_t signs = ksigns_iq2xs[(aux32 >> 7 * il) & 127];
    if constexpr (std::is_same_v<dst_t, __half>) {
        // the eight values are contiguous and eight-aligned: four aligned half2 stores, not eight
#pragma unroll
        for (int j = 0; j < 4; j += 2) {
            const float l0 = d * (float) (uint8_t) (grid1 >> (8 * j)) * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
            const float l1 = d * (float) (uint8_t) (grid1 >> (8 * j + 8)) * (signs & kmask_iq2xs[j + 1] ? -1.f : 1.f);
            const float h0 = d * (float) (uint8_t) (grid2 >> (8 * j)) * (signs & kmask_iq2xs[j + 4] ? -1.f : 1.f);
            const float h1 = d * (float) (uint8_t) (grid2 >> (8 * j + 8)) * (signs & kmask_iq2xs[j + 5] ? -1.f : 1.f);
            *reinterpret_cast<__half2*>(y + j) = __floats2half2_rn(l0, l1);
            *reinterpret_cast<__half2*>(y + j + 4) = __floats2half2_rn(h0, h1);
        }
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            y[j + 0] = cvt<dst_t>(d * (uint8_t) (grid1 >> (8 * j)) * (signs & kmask_iq2xs[j + 0] ? -1.f : 1.f));
            y[j + 4] = cvt<dst_t>(d * (uint8_t) (grid2 >> (8 * j)) * (signs & kmask_iq2xs[j + 4] ? -1.f : 1.f));
        }
    }
}
// And the same 128-value half for IQ2_S: `h`, `sub`, `il`, `ib4` and the output mapping are dq_iq3_s_half's, while
// the 1024-entry 64-bit grid, the nibble scale (bits 0..3 for il 0/1, 4..7 for il 2/3) and the sign byte at
// qs[QK_K/8 + 4*ib + il] are dq_iq2_s's own expressions.  Its eight values are one contiguous group, so the half
// path is four half2 stores with nothing split between two grids.
template<typename dst_t>
__device__ void dq_iq2_s_half(const void* vx, int64_t ibs, int h, int sub, dst_t* yy, const uint64_t* codebook = iq2s_grid) {
    const block_iq2_s* x = (const block_iq2_s*) vx;
    const int il = sub >> 2, ib4 = sub & 3, ib = 4 * h + ib4;
    dst_t* y = yy + 32 * ib4 + 8 * il;
    const uint64_t grid = codebook[x[ibs].qs[4 * ib + il] | ((x[ibs].qh[ib] << (8 - 2 * il)) & 0x300)];
    const float d = (float) x[ibs].d * (0.5f + ((x[ibs].scales[ib] >> 4 * (il / 2)) & 0xf)) * 0.25f;
    const uint8_t signs = x[ibs].qs[QK_K / 8 + 4 * ib + il];
    if constexpr (std::is_same_v<dst_t, __half>) {
        // the eight values are contiguous and eight-aligned: four aligned half2 stores, not eight
#pragma unroll
        for (int j = 0; j < 8; j += 2) {
            const float l0 = d * (float) (uint8_t) (grid >> (8 * j)) * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
            const float l1 = d * (float) (uint8_t) (grid >> (8 * j + 8)) * (signs & kmask_iq2xs[j + 1] ? -1.f : 1.f);
            *reinterpret_cast<__half2*>(y + j) = __floats2half2_rn(l0, l1);
        }
    } else {
#pragma unroll
        for (int j = 0; j < 8; ++j)
            y[j] = cvt<dst_t>(d * (uint8_t) (grid >> (8 * j)) * (signs & kmask_iq2xs[j] ? -1.f : 1.f));
    }
}
template<typename dst_t>
__device__ void dq_iq1_s(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_iq1_s* x = (const block_iq1_s*) vx;
    const int64_t il = tid / 8, ib = tid % 8;
    dst_t* y = yy + 32 * ib + 8 * il;
    const float delta = x[ibs].qh[ib] & 0x8000 ? -1 - IQ1S_DELTA : -1 + IQ1S_DELTA;
    const float d = (float) x[ibs].d * (2 * ((x[ibs].qh[ib] >> 12) & 7) + 1);
    uint32_t grid32[2];
    const int8_t* q = (const int8_t*) grid32;
    grid32[0] = iq1s_grid_gpu[x[ibs].qs[4 * ib + il] | (((x[ibs].qh[ib] >> 3 * il) & 7) << 8)];
    grid32[1] = (grid32[0] >> 4) & 0x0f0f0f0f;
    grid32[0] &= 0x0f0f0f0f;
    for (int j = 0; j < 8; ++j) y[j] = cvt<dst_t>(d * (q[j] + delta));
}
template<typename dst_t>
__device__ void dq_iq1_m(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_iq1_m* x = (const block_iq1_m*) vx;
    const int64_t il = tid / 8, ib = tid % 8;
    dst_t* y = yy + 32 * ib + 8 * il;
    const uint16_t* sc = (const uint16_t*) x[ibs].scales;
    iq1m_scale_t scale;
    scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
    const int64_t ib16 = 2 * ib + il / 2;
    const float d = (float) scale.f16 * (2 * ((sc[ib16 / 4] >> 3 * (ib16 % 4)) & 0x7) + 1);
    const float delta = x[ibs].qh[2 * ib + il / 2] & (0x08 << 4 * (il % 2)) ? -1 - IQ1M_DELTA : -1 + IQ1M_DELTA;
    uint32_t grid32[2];
    const int8_t* q = (const int8_t*) grid32;
    grid32[0] = iq1s_grid_gpu[x[ibs].qs[4 * ib + il] | (((x[ibs].qh[2 * ib + il / 2] >> 4 * (il % 2)) & 7) << 8)];
    grid32[1] = (grid32[0] >> 4) & 0x0f0f0f0f;
    grid32[0] &= 0x0f0f0f0f;
    for (int j = 0; j < 8; ++j) y[j] = cvt<dst_t>(d * (q[j] + delta));
}
template<typename dst_t>
__device__ void dq_iq4_nl(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_iq4_nl* x = (const block_iq4_nl*) vx + ibs * (QK_K / QK4_NL);
    const int64_t il = tid / 8, ib = tid % 8;
    dst_t* y = yy + 32 * ib + 4 * il;
    const uint8_t* q4 = x[ib].qs + 4 * il;
    const float d = (float) x[ib].d;
    for (int j = 0; j < 4; ++j) {
        y[j + 0] = cvt<dst_t>(d * kvalues_iq4nl[q4[j] & 0xf]);
        y[j + 16] = cvt<dst_t>(d * kvalues_iq4nl[q4[j] >> 4]);
    }
}
// Q3_K (the Q2_0 file's token_embd): llama.cpp's dequantize_block_q3_K, its 64 threads folded onto 32
template<typename dst_t>
__device__ void dq_q3_k(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_q3_K* x = (const block_q3_K*) vx + ibs;
    for (int tt = tid; tt < 64; tt += 32) {
        const int r = tt / 4, t2 = r / 2, is0 = r % 2;
        const int l0 = 16 * is0 + 4 * (tt % 4);
        const int n = t2 / 4, j = t2 - 4 * n;
        const uint8_t m = (uint8_t) (1 << (4 * n + j));
        const int is = 8 * n + 2 * j + is0;
        const int shift = 2 * j;
        const int8_t us = is < 4  ? (int8_t) ((x->scales[is - 0] & 0xF) | (((x->scales[is + 8] >> 0) & 3) << 4)) :
                          is < 8  ? (int8_t) ((x->scales[is - 0] & 0xF) | (((x->scales[is + 4] >> 2) & 3) << 4)) :
                          is < 12 ? (int8_t) ((x->scales[is - 8] >> 4) | (((x->scales[is + 0] >> 4) & 3) << 4)) :
                                    (int8_t) ((x->scales[is - 8] >> 4) | (((x->scales[is - 4] >> 6) & 3) << 4));
        const float dl = (float) x->d * (us - 32);
        dst_t* y = yy + 128 * n + 32 * j;
        const uint8_t* q = x->qs + 32 * n;
        const uint8_t* hm = x->hmask;
        for (int l = l0; l < l0 + 4; ++l) y[l] = cvt<dst_t>(dl * ((int8_t) ((q[l] >> shift) & 3) - ((hm[l] & m) ? 0 : 4)));
    }
}
template<typename dst_t>
__device__ void dq_iq4_xs(const void* vx, int64_t ibs, dst_t* yy, int tid, const int8_t* codebook = kvalues_iq4nl) {
    const block_iq4_xs* x = (const block_iq4_xs*) vx + ibs;
    const int il = tid / 8, ib = tid % 8;
    dst_t* y = yy + 32 * ib + 4 * il;
    const uint8_t* q4 = x->qs + 16 * ib + 4 * il;
    const float d = (float) x->d * ((((x->scales_l[ib / 2] >> 4 * (ib % 2)) & 0xf) | (((x->scales_h >> 2 * ib) & 3) << 4)) - 32);
    for (int j = 0; j < 4; ++j) {
        y[j + 0] = cvt<dst_t>(d * codebook[q4[j] & 0xf]);
        y[j + 16] = cvt<dst_t>(d * codebook[q4[j] >> 4]);
    }
}
template<typename dst_t>
__device__ void dq_q2_0(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    // one "superblock" = 256 values = 4 blocks of 64; thread tid writes 8 values
    const block_q2_0* x = (const block_q2_0*) vx + ibs * 4;
    const int b = tid / 8, part = tid % 8;          // block 0..3, 8 values each
    const float d = (float) x[b].d;
    for (int j = 0; j < 8; ++j) {
        const int i = part * 8 + j;
        const int code = (x[b].qs[i / 4] >> ((i % 4) * 2)) & 3;
        yy[b * 64 + i] = cvt<dst_t>(d * (float) (code - 1));
    }
}

// Q5_0 (llama.cpp's dequantize_q5_0): 8 blocks of 32 per "superblock" of 256, laid out like dq_iq4_nl
template<typename dst_t>
__device__ void dq_q5_0(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_q5_0* x = (const block_q5_0*) vx + ibs * (QK_K / QK5_0);
    const int64_t il = tid / 8, ib = tid % 8;
    dst_t* y = yy + 32 * ib + 4 * il;
    const uint8_t* qs = x[ib].qs + 4 * il;
    const uint32_t qh = (uint32_t) x[ib].qh[0] | ((uint32_t) x[ib].qh[1] << 8) | ((uint32_t) x[ib].qh[2] << 16) |
                        ((uint32_t) x[ib].qh[3] << 24);
    const float d = (float) x[ib].d;
    for (int j = 0; j < 4; ++j) {
        const int k = 4 * (int) il + j;
        const int x0 = (qs[j] & 0xf) | (((qh >> k) << 4) & 0x10);
        const int x1 = (qs[j] >> 4) | ((qh >> (k + 12)) & 0x10);
        y[j + 0] = cvt<dst_t>((x0 - 16) * d);
        y[j + 16] = cvt<dst_t>((x1 - 16) * d);
    }
}

// ---- the K-quants and Q8_0, for the token embedding only (NativeEmbed: unsloth's Qwen4 UD-IQ3_S, UD-IQ4_XS and
// UD-Q4_K_M store token_embd in Q5_K).  llama.cpp's dequantize.cuh arithmetic, refolded onto this file's
// 32 threads per 256-value superblock.  embed_supported() admits them; iq_supported() - and with it every MMVQ,
// FP16 and grouped-expert path that keys on it - does not change.
__device__ __forceinline__ void scale_min_k4(int j, const uint8_t* q, int& d, int& m) {
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else { d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}
// Q4_K: thread (il, ir) = (tid/8, tid%8) writes 4 low nibbles at 64 il + 4 ir and 4 high ones 32 further
template<typename dst_t>
__device__ void dq_q4_k(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_q4_K* x = (const block_q4_K*) vx + ibs;
    const int il = tid / 8, ir = tid % 8;
    const float dall = __low2float(x->dm), dmin = __high2float(x->dm);
    int sc, m;
    scale_min_k4(2 * il + 0, x->scales, sc, m);
    const float d1 = dall * sc, m1 = dmin * m;
    scale_min_k4(2 * il + 1, x->scales, sc, m);
    const float d2 = dall * sc, m2 = dmin * m;
    const uint8_t* q = x->qs + 32 * il + 4 * ir;
    dst_t* y = yy + 64 * il + 4 * ir;
    for (int l = 0; l < 4; ++l) {
        y[l + 0] = cvt<dst_t>(d1 * (q[l] & 0xF) - m1);
        y[l + 32] = cvt<dst_t>(d2 * (q[l] >> 4) - m2);
    }
}
// Q5_K: llama.cpp's 64-thread form (il, ir) = (t/16, t%16), two values each, run as t = tid and tid + 32
template<typename dst_t>
__device__ void dq_q5_k(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_q5_K* x = (const block_q5_K*) vx + ibs;
    const float dall = __low2float(x->dm), dmin = __high2float(x->dm);
    for (int t = tid; t < 64; t += 32) {
        const int il = t / 16, ir = t % 16;
        int sc, m;
        scale_min_k4(2 * il + 0, x->scales, sc, m);
        const float d1 = dall * sc, m1 = dmin * m;
        scale_min_k4(2 * il + 1, x->scales, sc, m);
        const float d2 = dall * sc, m2 = dmin * m;
        const uint8_t* ql = x->qs + 32 * il + 2 * ir;
        const uint8_t* qh = x->qh + 2 * ir;
        dst_t* y = yy + 64 * il + 2 * ir;
        const uint8_t hm1 = (uint8_t) (1 << (2 * il)), hm2 = (uint8_t) (hm1 << 1);
        for (int l = 0; l < 2; ++l) {
            y[l + 0] = cvt<dst_t>(d1 * ((ql[l] & 0xF) + ((qh[l] & hm1) ? 16 : 0)) - m1);
            y[l + 32] = cvt<dst_t>(d2 * ((ql[l] >> 4) + ((qh[l] & hm2) ? 16 : 0)) - m2);
        }
    }
}
// Q6_K: llama.cpp's 64-thread form (ip, il) = (t/32, t%32), four values each, run as t = tid and tid + 32
template<typename dst_t>
__device__ void dq_q6_k(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_q6_K* x = (const block_q6_K*) vx + ibs;
    const float d = __half2float(x->d);
    for (int ip = 0; ip < 2; ++ip) {
        const int il = tid, is = 8 * ip + il / 16;
        const uint8_t* ql = x->ql + 64 * ip + il;
        const uint8_t qh = x->qh[32 * ip + il];
        const int8_t* sc = x->scales + is;
        dst_t* y = yy + 128 * ip + il;
        y[0] = cvt<dst_t>(d * sc[0] * ((int8_t) ((ql[0] & 0xF) | (((qh >> 0) & 3) << 4)) - 32));
        y[32] = cvt<dst_t>(d * sc[2] * ((int8_t) ((ql[32] & 0xF) | (((qh >> 2) & 3) << 4)) - 32));
        y[64] = cvt<dst_t>(d * sc[4] * ((int8_t) ((ql[0] >> 4) | (((qh >> 4) & 3) << 4)) - 32));
        y[96] = cvt<dst_t>(d * sc[6] * ((int8_t) ((ql[32] >> 4) | (((qh >> 6) & 3) << 4)) - 32));
    }
}
// Q8_0: 8 blocks of 32 per superblock; thread tid writes 8 values of block tid/4
template<typename dst_t>
__device__ void dq_q8_0(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_q8_0* x = (const block_q8_0*) vx + ibs * (QK_K / QK8_0) + tid / 4;
    const float d = __half2float(x->d);
    const int j0 = 8 * (tid % 4);
    dst_t* y = yy + 32 * (tid / 4) + j0;
    for (int j = 0; j < 8; ++j) y[j] = cvt<dst_t>(d * x->qs[j0 + j]);
}

// Q4_0 / Q4_1 / Q5_1 / MXFP4 (eight 32-value blocks a superblock) and Q2_K: ggml-quants.c's dequantize_row_* and
// dequantize.cuh's arithmetic, so unsloth's quants that keep experts in them dequantize for the FP16 / prompt paths
template<typename dst_t>
__device__ void dq_q4_01(const void* vx, int64_t ibs, dst_t* yy, int tid, bool q41) {
    const int ib = tid / 4, il = tid % 4;
    const uint8_t* blk = (const uint8_t*) vx + (ibs * 8 + ib) * (q41 ? 20 : 18);
    const float d = __half2float(*(const __half*) blk), m = q41 ? __half2float(*(const __half*) (blk + 2)) : -8.0f * d;
    const uint8_t* qs = blk + (q41 ? 4 : 2) + 4 * il;
    dst_t* y = yy + 32 * ib + 4 * il;
    for (int j = 0; j < 4; ++j) {
        y[j] = cvt<dst_t>((qs[j] & 0xF) * d + m);
        y[j + 16] = cvt<dst_t>((qs[j] >> 4) * d + m);
    }
}
template<typename dst_t>
__device__ void dq_q5_1(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_q5_1* x = (const block_q5_1*) vx + ibs * (QK_K / QK5_1);
    const int64_t il = tid / 8, ib = tid % 8;
    dst_t* y = yy + 32 * ib + 4 * il;
    const uint8_t* qs = x[ib].qs + 4 * il;
    const uint32_t qh = (uint32_t) x[ib].qh[0] | ((uint32_t) x[ib].qh[1] << 8) | ((uint32_t) x[ib].qh[2] << 16) |
                        ((uint32_t) x[ib].qh[3] << 24);
    const float2 dm = __half22float2(x[ib].dm);
    for (int j = 0; j < 4; ++j) {
        const int k = 4 * (int) il + j;
        const int x0 = (qs[j] & 0xf) | (((qh >> k) << 4) & 0x10);
        const int x1 = (qs[j] >> 4) | ((qh >> (k + 12)) & 0x10);
        y[j + 0] = cvt<dst_t>(x0 * dm.x + dm.y);
        y[j + 16] = cvt<dst_t>(x1 * dm.x + dm.y);
    }
}
template<typename dst_t>
__device__ void dq_mxfp4(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const int ib = tid / 4, il = tid % 4;
    const block_mxfp4* x = (const block_mxfp4*) vx + ibs * 8 + ib;
    const float d = e8m0_to_fp32_half(x->e);
    const uint8_t* qs = x->qs + 4 * il;
    dst_t* y = yy + 32 * ib + 4 * il;
    for (int j = 0; j < 4; ++j) {
        y[j] = cvt<dst_t>(kvalues_mxfp4[qs[j] & 0xF] * d);
        y[j + 16] = cvt<dst_t>(kvalues_mxfp4[qs[j] >> 4] * d);
    }
}
template<typename dst_t>
__device__ void dq_q2_k(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_q2_K* x = (const block_q2_K*) vx + ibs;
    const float2 dm = __half22float2(x->dm);
    for (int tt = tid; tt < 64; tt += 32) {
        const int n = tt / 32, l = tt - 32 * n, is = 8 * n + l / 16;
        const uint8_t q = x->qs[32 * n + l];
        dst_t* y = yy + 128 * n;
        for (int k = 0; k < 4; ++k) {
            const uint8_t sc = x->scales[is + 2 * k];
            y[l + 32 * k] = cvt<dst_t>(dm.x * (sc & 0xF) * ((q >> (2 * k)) & 3) - dm.y * (sc >> 4));
        }
    }
}

// BF16 (30): no blocks, so a "superblock" is 256 values - 8 a thread.  Only a token embedding is BF16 here
// (ISTA-DASLab's Qwen4 GSQ-RCO GGUFs keep token_embd unquantized); exact, as BF16 is the high half of an FP32.
template<typename dst_t>
__device__ void dq_bf16(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const uint16_t* x = (const uint16_t*) vx + ibs * QK_K + 8 * tid;
    dst_t* y = yy + 8 * tid;
    for (int j = 0; j < 8; ++j) y[j] = cvt<dst_t>(__uint_as_float((uint32_t) x[j] << 16));
}

template<typename dst_t>
__device__ __forceinline__ void dq_dispatch(int ty, const void* vx, int64_t ibs, dst_t* y, int tid) {
    switch (ty) {
        case 6: dq_q5_0(vx, ibs, y, tid); break;
        case 2: dq_q4_01(vx, ibs, y, tid, false); break;
        case 3: dq_q4_01(vx, ibs, y, tid, true); break;
        case 7: dq_q5_1(vx, ibs, y, tid); break;
        case 10: dq_q2_k(vx, ibs, y, tid); break;
        case 39: dq_mxfp4(vx, ibs, y, tid); break;
        case 16: dq_iq2_xxs(vx, ibs, y, tid); break;
        case 17: dq_iq2_xs(vx, ibs, y, tid); break;
        case 18: dq_iq3_xxs(vx, ibs, y, tid); break;
        case 20: dq_iq4_nl(vx, ibs, y, tid); break;
        case 21: dq_iq3_s(vx, ibs, y, tid); break;
        case 22: dq_iq2_s(vx, ibs, y, tid); break;
        case 29: dq_iq1_m(vx, ibs, y, tid); break;
        case 19: dq_iq1_s(vx, ibs, y, tid); break;
        case 23: dq_iq4_xs(vx, ibs, y, tid); break;
        case 11: dq_q3_k(vx, ibs, y, tid); break;
        case 42: dq_q2_0(vx, ibs, y, tid); break;
        case 12: dq_q4_k(vx, ibs, y, tid); break;   // (embed_supported only)
        case 13: dq_q5_k(vx, ibs, y, tid); break;
        case 14: dq_q6_k(vx, ibs, y, tid); break;
        case 8: dq_q8_0(vx, ibs, y, tid); break;
        case 30: dq_bf16(vx, ibs, y, tid); break;   // (embed_supported only)
        default: break;
    }
}

// flat: superblock i -> y + 256 i
template<typename dst_t>
__global__ void dequant_flat_kernel(int ty, const void* __restrict__ vx, dst_t* __restrict__ y) {
    STRATA_PDL_ENTRY();
    const int64_t i = blockIdx.x;
    dq_dispatch<dst_t>(ty, vx, i, y + i * QK_K, threadIdx.x);
}
// gate/up: superblock i of a role matrix (n_embd/256 per row) -> interleaved row 2r + parity
__global__ void dequant_gu_kernel(int ty, const void* __restrict__ gate, const void* __restrict__ up, int64_t per_row,
                                  __half* __restrict__ y) {
    STRATA_PDL_ENTRY();
    const int64_t i = blockIdx.x;
    const int parity = blockIdx.y;
    const int64_t r = i / per_row, c = i % per_row;
    dq_dispatch<__half>(ty, parity ? up : gate, i, y + ((2 * r + parity) * per_row + c) * QK_K, threadIdx.x);
}

// dequant_gu_kernel for a mixed layer: the gate blocks by tg, the up blocks by tu (the same interleaved rows)
__global__ void dequant_gu2_kernel(int tg, int tu, const void* __restrict__ gate, const void* __restrict__ up,
                                   int64_t per_row, __half* __restrict__ y) {
    STRATA_PDL_ENTRY();
    const int64_t i = blockIdx.x;
    const int parity = blockIdx.y;
    const int64_t r = i / per_row, c = i % per_row;
    dq_dispatch<__half>(parity ? tu : tg, parity ? up : gate, i, y + ((2 * r + parity) * per_row + c) * QK_K,
                        threadIdx.x);
}

bool is_iq(int t) { return t == 16 || t == 17 || t == 18 || t == 19 || t == 20 || t == 21 || t == 22 || t == 23 || t == 29 || t == 42 || t == 11; }

}  // namespace

bool iq_supported(int t) noexcept { return is_iq(t); }
// iq_dequant_f16 / dq_dispatch's other formats (the plain ones, Q2_K, MXFP4): not i-quants, so iq_supported() and the
// paths keyed on it stay as they were; dequant_f16 routes these here
bool iq_dequant_plain(int t) noexcept { return t == 2 || t == 3 || t == 6 || t == 7 || t == 8 || t == 10 || t == 39 || t == 30; }
bool embed_supported(int t) noexcept { return is_iq(t) || t == 8 || t == 12 || t == 13 || t == 14 || t == 30 || iq_dequant_plain(t); }

size_t iq_row_bytes(int t, int64_t n) noexcept {
    switch (t) {
        case 2: return (size_t) (n / 32) * sizeof(block_q4_0);
        case 3: return (size_t) (n / 32) * sizeof(block_q4_1);
        case 6: return (size_t) (n / 32) * sizeof(block_q5_0);
        case 7: return (size_t) (n / 32) * sizeof(block_q5_1);
        case 8: return (size_t) (n / 32) * sizeof(block_q8_0);
        case 12: return (size_t) (n / 256) * sizeof(block_q4_K);
        case 13: return (size_t) (n / 256) * sizeof(block_q5_K);
        case 14: return (size_t) (n / 256) * sizeof(block_q6_K);
        case 16: return (size_t) (n / 256) * sizeof(block_iq2_xxs);
        case 17: return (size_t) (n / 256) * sizeof(block_iq2_xs);
        case 18: return (size_t) (n / 256) * sizeof(block_iq3_xxs);
        case 20: return (size_t) (n / 32) * sizeof(block_iq4_nl);
        case 21: return (size_t) (n / 256) * sizeof(block_iq3_s);
        case 22: return (size_t) (n / 256) * sizeof(block_iq2_s);
        case 29: return (size_t) (n / 256) * sizeof(block_iq1_m);
        case 19: return (size_t) (n / 256) * sizeof(block_iq1_s);
        case 23: return (size_t) (n / 256) * sizeof(block_iq4_xs);
        case 10: return (size_t) (n / 256) * sizeof(block_q2_K);   // native_expert_layout's Q2_K rows
        case 11: return (size_t) (n / 256) * sizeof(block_q3_K);
        case 39: return (size_t) (n / 32) * sizeof(block_mxfp4);
        case 42: return (size_t) (n / 64) * sizeof(block_q2_0);
        case 30: return (size_t) n * 2;   // BF16
        case 144: case 145: case 146: case 147: case 148: case 149: case 150: case 151: return tq_row_bytes(t, n);
        default: return 0;
    }
}

void quantize_q8_1_rows(const float* x, int64_t n_rows, int64_t n_cols, void* y, void* stream) {
    const long long n = (long long) n_rows * n_cols;
    if (n <= 0) return;
    strata::kernels::pdl::launch(quantize_q8_1_kernel, (unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream, x, (block_q8_1*) y, n);
    check("quantize_q8_1_rows");
}

void iq_mmvq(int t, const void* w, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    const dim3 grid((unsigned) ((n_out + 3) / 4)), block(32, 4);
    const size_t rb = iq_row_bytes(t, n_in);
    cudaStream_t s = (cudaStream_t) stream;
    const auto* W = (const uint8_t*) w;
    const auto* X = (const block_q8_1*) x_q8_1;
    switch (t) {
        case 16: launch_mmvq<16>(W, rb, X, y, n_in, n_out, ncols, grid, block, s); break;
        case 17: launch_mmvq<17>(W, rb, X, y, n_in, n_out, ncols, grid, block, s); break;
        case 18: launch_mmvq<18>(W, rb, X, y, n_in, n_out, ncols, grid, block, s); break;
        case 20: launch_mmvq<20>(W, rb, X, y, n_in, n_out, ncols, grid, block, s); break;
        case 21: launch_mmvq<21>(W, rb, X, y, n_in, n_out, ncols, grid, block, s); break;
        case 22: launch_mmvq<22>(W, rb, X, y, n_in, n_out, ncols, grid, block, s); break;
        case 23: launch_mmvq<23>(W, rb, X, y, n_in, n_out, ncols, grid, block, s); break;
        case 29: launch_mmvq<29>(W, rb, X, y, n_in, n_out, ncols, grid, block, s); break;
        case 19: launch_mmvq<19>(W, rb, X, y, n_in, n_out, ncols, grid, block, s); break;
        case 10: launch_mmvq<10>(W, rb, X, y, n_in, n_out, ncols, grid, block, s); break;
        case 39: launch_mmvq<39>(W, rb, X, y, n_in, n_out, ncols, grid, block, s); break;
        case 42: launch_mmvq<42>(W, rb, X, y, n_in, n_out, ncols, grid, block, s); break;
        case 13: launch_mmvq<13>(W, rb, X, y, n_in, n_out, ncols, grid, block, s); break;
        // (the plain formats: native_mmvq has its own kernels for them; these are the grouped experts' dots, here so
        // tests/plain_fmt_dot_test.cu can check them against native_mmvq's)
        case 2: launch_mmvq<2>(W, rb, X, y, n_in, n_out, ncols, grid, block, s); break;
        case 3: launch_mmvq<3>(W, rb, X, y, n_in, n_out, ncols, grid, block, s); break;
        case 6: launch_mmvq<6>(W, rb, X, y, n_in, n_out, ncols, grid, block, s); break;
        case 7: launch_mmvq<7>(W, rb, X, y, n_in, n_out, ncols, grid, block, s); break;
        case 8: launch_mmvq<8>(W, rb, X, y, n_in, n_out, ncols, grid, block, s); break;
        case 30: launch_mmvq<30>(W, rb, X, y, n_in, n_out, ncols, grid, block, s); break;
        case 144: launch_mmvq<144>(W, rb, X, y, n_in, n_out, ncols, grid, block, s); break;
        case 145: launch_mmvq<145>(W, rb, X, y, n_in, n_out, ncols, grid, block, s); break;
        case 146: launch_mmvq<146>(W, rb, X, y, n_in, n_out, ncols, grid, block, s); break;
        case 147: launch_mmvq<147>(W, rb, X, y, n_in, n_out, ncols, grid, block, s); break;
        case 148: launch_mmvq<148>(W, rb, X, y, n_in, n_out, ncols, grid, block, s); break;
        case 149: launch_mmvq<149>(W, rb, X, y, n_in, n_out, ncols, grid, block, s); break;
        case 150: launch_mmvq<150>(W, rb, X, y, n_in, n_out, ncols, grid, block, s); break;
        case 151: launch_mmvq<151>(W, rb, X, y, n_in, n_out, ncols, grid, block, s); break;
        default: std::fprintf(stderr, "iq_mmvq: type %d is not supported\n", t); std::exit(1);
    }
    check("iq_mmvq");
}

bool iq_mmvq_experts(int t, const void* const* w, int n, const void* x_q8_1, int x_stride_blocks, float* y, int n_in,
                     int n_out, void* stream) {
    if (n <= 0) return true;
    if (n > 16) return false;
    MvPtrs P{};
    for (int i = 0; i < n; ++i) P.p[i] = (const uint8_t*) w[i];
    const dim3 grid((unsigned) ((n_out + 3) / 4), (unsigned) n), block(32, 4);
    const size_t rb = iq_row_bytes(t, n_in);
    cudaStream_t s = (cudaStream_t) stream;
    const auto* X = (const block_q8_1*) x_q8_1;
    switch (t) {
#define MVE(T) case T: strata::kernels::pdl::launch(mmvq_experts_kernel<T>, grid, block, 0, s, P, rb, X, x_stride_blocks, y, n_in, n_out); break;
        MVE(16) MVE(17) MVE(18) MVE(19) MVE(20) MVE(21) MVE(22) MVE(23) MVE(29) MVE(10) MVE(39) MVE(42) MVE(13)
        MVE(2) MVE(3) MVE(6) MVE(7) MVE(8) MVE(144) MVE(145) MVE(146) MVE(150) MVE(151)
#undef MVE
        default: return false;
    }
    check("iq_mmvq_experts");
    return true;
}

bool tq_supported(int t) noexcept { return tq_type(t); }

void tq_to_q8_0(int t, const void* w, void* dst, int64_t n, void* stream) {
    if (n % 128 != 0 || !tq_supported(t)) { std::fprintf(stderr, "tq_to_q8_0: bad arguments\n"); std::exit(1); }
    const unsigned grid = (unsigned) ((n / 16 + 255) / 256);
    cudaStream_t s = (cudaStream_t) stream;
    switch (t) {
#define TQ8(T) case T: strata::kernels::pdl::launch(tq_to_q8_0_kernel<T>, grid, 256, 0, s, (const uint8_t*) w, (block_q8_0*) dst, n); break;
        TQ8(144) TQ8(145) TQ8(146) TQ8(147) TQ8(148) TQ8(149) TQ8(150) TQ8(151)
#undef TQ8
    }
    check("tq_to_q8_0");
}

void rotate128(float* x, const float* signs, int n, int rows, void* stream) {
    if (n % 128 != 0 || rows < 1) { std::fprintf(stderr, "rotate128: bad arguments\n"); std::exit(1); }
    const unsigned grid = (unsigned) (((int64_t) n * rows / 128 + 7) / 8);
    strata::kernels::pdl::launch(rotate128_kernel, grid, 256, 0, (cudaStream_t) stream, x, signs, n, rows);
    check("rotate128");
}

void rotate_quantize_q8_1_rows(const float* x, const float* signs, int64_t n_rows, int64_t n_cols, void* y, void* stream) {
    if (n_rows <= 0) return;
    if (signs == nullptr) { quantize_q8_1_rows(x, n_rows, n_cols, y, stream); return; }
    if (n_cols % 128 != 0) { std::fprintf(stderr, "rotate_quantize_q8_1_rows: bad arguments\n"); std::exit(1); }
    const long long pieces = (long long) n_rows * (n_cols / 128);
    strata::kernels::pdl::launch(rotate_quantize_q8_1_kernel, (unsigned) ((pieces + 7) / 8), 256, 0, (cudaStream_t) stream, x, signs,
                                 (block_q8_1*) y, (int) (n_cols / 128), pieces);
    check("rotate_quantize_q8_1_rows");
}

const float* rotation_signs(const float* host, int64_t n) {
    const auto must = [](cudaError_t e) {
        if (e != cudaSuccess) { std::fprintf(stderr, "rotation_signs: %s\n", cudaGetErrorString(e)); std::exit(1); }
    };
    if (host == nullptr) return nullptr;
    static std::mutex lock;
    static std::map<std::pair<int, const float*>, const float*> kept;
    int dev = 0;
    must(cudaGetDevice(&dev));
    const std::lock_guard<std::mutex> hold(lock);
    const float*& d = kept[{dev, host}];
    if (d == nullptr) {
        void* p = nullptr;
        must(cudaMalloc(&p, (size_t) n * sizeof(float)));
        must(cudaMemcpy(p, host, (size_t) n * sizeof(float), cudaMemcpyHostToDevice));
        d = (const float*) p;
    }
    return d;
}

void iq_dequant_f16(int t, const void* src, int64_t n, uint16_t* dst, void* stream) {
    // (+ Q5_0: a routed down matrix of unsloth's Qwen3.8 UD-IQ2_XS; iq_supported() stays the i-quant set)
    if (n % 256 != 0 || !(is_iq(t) || t == 6 || iq_dequant_plain(t))) { std::fprintf(stderr, "iq_dequant_f16: bad arguments\n"); std::exit(1); }
    strata::kernels::pdl::launch(dequant_flat_kernel<__half>, (unsigned) (n / 256), 32, 0, (cudaStream_t) stream, t, src, (__half*) dst);
    check("iq_dequant_f16");
}

namespace {
__global__ void embed_rows_kernel(int ty, const uint8_t* __restrict__ table, size_t row_bytes,
                                  const int32_t* __restrict__ tokens, int64_t n_embd, float* __restrict__ y) {
    STRATA_PDL_ENTRY();
    const int t = blockIdx.y;
    const int64_t b = blockIdx.x;
    const uint8_t* row = table + (size_t) tokens[t] * row_bytes;
    dq_dispatch<float>(ty, row, b, y + (size_t) t * n_embd + b * QK_K, threadIdx.x);
}
}  // namespace

void iq_embed_rows(int t, const void* table, size_t row_bytes, const int32_t* tokens, int64_t n_tok, int64_t n_embd,
                   float* out, void* stream) {
    if (n_tok <= 0) return;
    if (n_embd % 256 != 0 || !embed_supported(t)) { std::fprintf(stderr, "iq_embed_rows: bad arguments\n"); std::exit(1); }
    strata::kernels::pdl::launch(embed_rows_kernel, dim3((unsigned) (n_embd / 256), (unsigned) n_tok), 32, 0, (cudaStream_t) stream, t, (const uint8_t*) table, row_bytes, tokens, n_embd, out);
    check("iq_embed_rows");
}

void iq_dequant_f32(int t, const void* src, int64_t n, float* dst, void* stream) {
    if (n % 256 != 0 || !embed_supported(t)) { std::fprintf(stderr, "iq_dequant_f32: bad arguments\n"); std::exit(1); }
    strata::kernels::pdl::launch(dequant_flat_kernel<float>, (unsigned) (n / 256), 32, 0, (cudaStream_t) stream, t, src, dst);
    check("iq_dequant_f32");
}

void iq_dequant_gu_f16(int t, const void* gate, const void* up, int64_t n_ff, int64_t n_embd, uint16_t* dst, void* stream) {
    const int64_t per_row = n_embd / 256;
    strata::kernels::pdl::launch(dequant_gu_kernel, dim3((unsigned) (n_ff * per_row), 2), 32, 0, (cudaStream_t) stream, t, gate, up, per_row,
                                                                                           (__half*) dst);
    check("iq_dequant_gu_f16");
}

NativeExpertLayout native_expert_layout(int gu_type, int d_type, int64_t n_embd, int64_t n_ff) {
    NativeExpertLayout L;
    L.gu_type = gu_type;
    L.d_type = d_type;
    L.n_embd = n_embd;
    L.n_ff = n_ff;
    L.gu_row = iq_row_bytes(gu_type, n_embd);
    L.d_row = iq_row_bytes(d_type, n_ff);
    L.up_off = (size_t) n_ff * L.gu_row;
    L.down_off = 2 * L.up_off;
    L.bytes = L.down_off + (size_t) n_embd * L.d_row;
    L.u_type = gu_type;
    L.u_row = L.gu_row;
    return L;
}

NativeExpertLayout native_expert_layout(int gu_type, int up_type, int d_type, int64_t n_embd, int64_t n_ff) {
    NativeExpertLayout L = native_expert_layout(gu_type, d_type, n_embd, n_ff);
    if (up_type == gu_type || up_type < 0) return L;
    L.u_type = up_type;
    L.u_row = iq_row_bytes(up_type, n_embd);
    L.down_off = L.up_off + (size_t) n_ff * L.u_row;
    L.bytes = L.down_off + (size_t) n_embd * L.d_row;
    return L;
}

void iq_dequant_gu_f16_mixed(int gate_type, int up_type, const void* gate, const void* up, int64_t n_ff,
                             int64_t n_embd, uint16_t* dst, void* stream) {
    if (up_type == gate_type) {
        iq_dequant_gu_f16(gate_type, gate, up, n_ff, n_embd, dst, stream);
        return;
    }
    const int64_t per_row = n_embd / 256;
    strata::kernels::pdl::launch(dequant_gu2_kernel, dim3((unsigned) (n_ff * per_row), 2), 32, 0, (cudaStream_t) stream, gate_type, up_type, gate, up, per_row, (__half*) dst);
    check("iq_dequant_gu_f16_mixed");
}

// MANTISSA_HIT_GY=n: the grouped kernels' block rows (default 24, Basalt's; 0: one a possible group, as before)
static int hit_grid_rows() {
    static const int n = [] {
        const char* e = std::getenv("MANTISSA_HIT_GY");
        const int v = e != nullptr && *e != '\0' ? std::atoi(e) : 24;
        return v <= 0 ? (1 << 30) : v;
    }();
    return n;
}

// MANTISSA_EXPERT_FUSE=0: swiglu and the q8_1 quantize as two kernels over every possible entry again (A/B runs)
static bool expert_fuse() {
    static const bool on = [] { const char* e = std::getenv("MANTISSA_EXPERT_FUSE"); return !(e && e[0] == '0'); }();
    return on;
}

// The down rows that take two a warp (row_dot_h16): 16 calls a row.  MANTISSA_DOWN_H16=0: a warp a row (A/B runs).
static int down_calls(int t, int64_t n_ff) {
    switch (t) {
        case 2: case 3: case 6: case 7: case 20: case 39: return (int) (n_ff / 32) * 2;
        case 8: case 30: return (int) (n_ff / 32) * 4;
        case 42: return (int) (n_ff / 64) * 2;
        case 144: case 145: case 146: case 147: case 148: case 149: case 150: case 151: return (int) (n_ff / 128) * 8;
        case 10: case 11: case 12: case 13: return (int) (n_ff / 256) * 16;
        case 14: return (int) (n_ff / 256) * 32;
        default: return (int) (n_ff / 256) * 8;   // the i-quants 16..23, 29
    }
}
static bool down_h16(const NativeExpertLayout& L) {
    static const bool on = [] { const char* e = std::getenv("MANTISSA_DOWN_H16"); return !(e && e[0] == '0'); }();
    return on && L.n_ff % 256 == 0 && down_calls(L.d_type, L.n_ff) == 16;
}

// MANTISSA_HIT_MULTI=0: a group's entries one at a time again (each re-reading the weight row), for A/B runs
static bool hit_multi() {
    static const bool on = [] {
        const char* e = std::getenv("MANTISSA_HIT_MULTI");
        return !(e && e[0] == '0');
    }();
    return on;
}

size_t native_expert_scratch_bytes(int64_t cap, int64_t n_ff) {
    const size_t f = (size_t) cap * (size_t) n_ff * sizeof(float);
    return 3 * ((f + 255) & ~(size_t) 255) + (((size_t) cap * (size_t) (n_ff / 32) * sizeof(block_q8_1) + 255) & ~(size_t) 255);
}

bool native_expert_grouped(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start,
                           const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups,
                           int64_t cap_entries, const void* x_q8_1, void* scratch, float* out, void* stream,
                           float swiglu_limit, bool gelu, const unsigned long long* grp_dptr) {
    // a type with no kernel below (the two switches' cases) is refused before any launch and reported by
    // the caller; it stopped the process (std::exit) when the K-quants were missing
    // (Q4_0 / Q4_1 / Q5_0 / Q5_1 / Q8_0 / MXFP4: the plain formats of unsloth's larger quants, since 2026-12-09)
    const auto has_kernel = [](int t) {
        return (t >= 10 && t <= 14) || (t >= 16 && t <= 23) || t == 29 || t == 42 || t == 2 || t == 3 || t == 6 ||
               t == 7 || t == 8 || t == 39 || t == 30 || tq_type(t);
    };
    if (!has_kernel(L.gu_type) || !has_kernel(L.d_type)) {
        std::fprintf(stderr, "native_expert_grouped: no kernel for gate/up type %d, down type %d\n", L.gu_type, L.d_type);
        return false;
    }
    if (L.h_signs != nullptr && L.n_ff % 128 != 0) {
        std::fprintf(stderr, "native_expert_grouped: rotated down rows of %lld values\n", (long long) L.n_ff);
        return false;
    }
    if (cap_groups <= 0 || cap_entries <= 0) return true;
    cudaStream_t s = (cudaStream_t) stream;
    const int wide = hit_multi() ? 1 : 0;
    const size_t f = (size_t) cap_entries * (size_t) L.n_ff * sizeof(float), fa = (f + 255) & ~(size_t) 255;
    float* gate = (float*) scratch;
    float* up = (float*) ((uint8_t*) scratch + fa);
    float* h = (float*) ((uint8_t*) scratch + 2 * fa);
    block_q8_1* hq = (block_q8_1*) ((uint8_t*) scratch + 3 * fa);
    const auto* X = (const block_q8_1*) x_q8_1;
    // block rows: at most hit_grid_rows() (the kernels stride over the groups past it), where every possible group had
    // its own (cap_groups: a verify window's 64, most of them empty, each block row cap x (2 n_ff + n_embd) / 8 blocks
    // that started only to return)
    const int64_t gy = std::min<int64_t>(cap_groups, (int64_t) hit_grid_rows());
    const dim3 ggu((unsigned) ((2 * L.n_ff + GU_ROWS - 1) / GU_ROWS), (unsigned) gy);
    if (L.u_type >= 0 && L.u_type != L.gu_type) {
        // a mixed layer: the gate rows by their type, the up rows by theirs (two launches, the same products)
        const dim3 gh((unsigned) ((L.n_ff + GU_ROWS - 1) / GU_ROWS), (unsigned) gy);
        if (!has_kernel(L.u_type) || L.gu_type == 42 || L.u_type == 42 ||
            !launch_gu_half<false>(L.gu_type, gh, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, wide) ||
            !launch_gu_half<true>(L.u_type, gh, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, up, wide)) {
            std::fprintf(stderr, "native_expert_grouped: no kernel for gate type %d with up type %d\n", L.gu_type,
                         L.u_type);
            return false;
        }
    } else switch (L.gu_type) {
        case 16: strata::kernels::pdl::launch(native_gu_kernel<16>, ggu, 256, 0, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up, wide); break;
        case 17: strata::kernels::pdl::launch(native_gu_kernel<17>, ggu, 256, 0, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up, wide); break;
        case 18: strata::kernels::pdl::launch(native_gu_kernel<18>, ggu, 256, 0, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up, wide); break;
        case 21: strata::kernels::pdl::launch(native_gu_kernel<21>, ggu, 256, 0, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up, wide); break;
        case 22: strata::kernels::pdl::launch(native_gu_kernel<22>, ggu, 256, 0, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up, wide); break;
        case 23: strata::kernels::pdl::launch(native_gu_kernel<23>, ggu, 256, 0, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up, wide); break;
        case 29: strata::kernels::pdl::launch(native_gu_kernel<29>, ggu, 256, 0, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up, wide); break;
        case 19: strata::kernels::pdl::launch(native_gu_kernel<19>, ggu, 256, 0, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up, wide); break;
        case 42: strata::kernels::pdl::launch(native_gu_kernel<42>, ggu, 256, 0, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up, wide); break;
        case 10: strata::kernels::pdl::launch(native_gu_kernel<10>, ggu, 256, 0, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up, wide); break;
        case 11: strata::kernels::pdl::launch(native_gu_kernel<11>, ggu, 256, 0, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up, wide); break;
        case 12: strata::kernels::pdl::launch(native_gu_kernel<12>, ggu, 256, 0, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up, wide); break;
        case 13: strata::kernels::pdl::launch(native_gu_kernel<13>, ggu, 256, 0, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up, wide); break;
        case 14: strata::kernels::pdl::launch(native_gu_kernel<14>, ggu, 256, 0, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up, wide); break;
        case 20: strata::kernels::pdl::launch(native_gu_kernel<20>, ggu, 256, 0, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up, wide); break;
        case 2: strata::kernels::pdl::launch(native_gu_kernel<2>, ggu, 256, 0, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up, wide); break;
        case 3: strata::kernels::pdl::launch(native_gu_kernel<3>, ggu, 256, 0, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up, wide); break;
        case 6: strata::kernels::pdl::launch(native_gu_kernel<6>, ggu, 256, 0, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up, wide); break;
        case 7: strata::kernels::pdl::launch(native_gu_kernel<7>, ggu, 256, 0, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up, wide); break;
        case 8: strata::kernels::pdl::launch(native_gu_kernel<8>, ggu, 256, 0, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up, wide); break;
        case 39: strata::kernels::pdl::launch(native_gu_kernel<39>, ggu, 256, 0, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up, wide); break;
        case 30: strata::kernels::pdl::launch(native_gu_kernel<30>, ggu, 256, 0, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up, wide); break;
        case 144: strata::kernels::pdl::launch(native_gu_kernel<144>, ggu, 256, 0, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up, wide); break;
        case 145: strata::kernels::pdl::launch(native_gu_kernel<145>, ggu, 256, 0, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up, wide); break;
        case 146: strata::kernels::pdl::launch(native_gu_kernel<146>, ggu, 256, 0, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up, wide); break;
        case 147: strata::kernels::pdl::launch(native_gu_kernel<147>, ggu, 256, 0, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up, wide); break;
        case 148: strata::kernels::pdl::launch(native_gu_kernel<148>, ggu, 256, 0, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up, wide); break;
        case 149: strata::kernels::pdl::launch(native_gu_kernel<149>, ggu, 256, 0, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up, wide); break;
        case 150: strata::kernels::pdl::launch(native_gu_kernel<150>, ggu, 256, 0, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up, wide); break;
        case 151: strata::kernels::pdl::launch(native_gu_kernel<151>, ggu, 256, 0, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up, wide); break;
        default: std::fprintf(stderr, "native_expert_grouped: gate/up type %d\n", L.gu_type); return false;
    }
    check("native_expert_grouped/gu");
    const long long nh = (long long) cap_entries * L.n_ff;
    if (L.h_signs != nullptr) {   // (Gyro: the down rows want h rotated)
        strata::kernels::pdl::launch(swiglu_rotate_q8_1_entries_kernel, (unsigned) ((nh + 1023) / 1024), 256, 0, s, gate, up, L.h_signs, hq,
                                     swiglu_limit, grp_start, n_groups, (int) L.n_ff, nh, gelu ? 1 : 0);
    } else if (expert_fuse() && L.n_ff % 32 == 0) {
        strata::kernels::pdl::launch(swiglu_q8_1_entries_kernel, (unsigned) ((nh + 255) / 256), 256, 0, s, gate, up, hq,
                                     swiglu_limit, grp_start, n_groups, (int) L.n_ff, nh, gelu ? 1 : 0);
    } else {
        strata::kernels::pdl::launch(swiglu_entries_kernel, (unsigned) ((nh + 255) / 256), 256, 0, s, gate, up, h, swiglu_limit, nh, gelu ? 1 : 0);
        strata::kernels::pdl::launch(quantize_q8_1_kernel, (unsigned) ((nh + 255) / 256), 256, 0, s, h, hq, nh);
    }
    const int h16 = down_h16(L) ? 1 : 0;
    const dim3 gd((unsigned) (h16 ? (L.n_embd + 15) / 16 : (L.n_embd + 7) / 8), (unsigned) gy);
    switch (L.d_type) {
        case 6: strata::kernels::pdl::launch(native_down_kernel<6>, gd, 256, 0, s, grp_ptr, grp_dptr, grp_start, n_groups, ent_dst, hq, L, out, wide, h16); break;
        case 2: strata::kernels::pdl::launch(native_down_kernel<2>, gd, 256, 0, s, grp_ptr, grp_dptr, grp_start, n_groups, ent_dst, hq, L, out, wide, h16); break;
        case 3: strata::kernels::pdl::launch(native_down_kernel<3>, gd, 256, 0, s, grp_ptr, grp_dptr, grp_start, n_groups, ent_dst, hq, L, out, wide, h16); break;
        case 7: strata::kernels::pdl::launch(native_down_kernel<7>, gd, 256, 0, s, grp_ptr, grp_dptr, grp_start, n_groups, ent_dst, hq, L, out, wide, h16); break;
        case 8: strata::kernels::pdl::launch(native_down_kernel<8>, gd, 256, 0, s, grp_ptr, grp_dptr, grp_start, n_groups, ent_dst, hq, L, out, wide, h16); break;
        case 39: strata::kernels::pdl::launch(native_down_kernel<39>, gd, 256, 0, s, grp_ptr, grp_dptr, grp_start, n_groups, ent_dst, hq, L, out, wide, h16); break;
        case 30: strata::kernels::pdl::launch(native_down_kernel<30>, gd, 256, 0, s, grp_ptr, grp_dptr, grp_start, n_groups, ent_dst, hq, L, out, wide, h16); break;
        case 18: strata::kernels::pdl::launch(native_down_kernel<18>, gd, 256, 0, s, grp_ptr, grp_dptr, grp_start, n_groups, ent_dst, hq, L, out, wide, h16); break;
        case 20: strata::kernels::pdl::launch(native_down_kernel<20>, gd, 256, 0, s, grp_ptr, grp_dptr, grp_start, n_groups, ent_dst, hq, L, out, wide, h16); break;
        case 23: strata::kernels::pdl::launch(native_down_kernel<23>, gd, 256, 0, s, grp_ptr, grp_dptr, grp_start, n_groups, ent_dst, hq, L, out, wide, h16); break;
        case 42: strata::kernels::pdl::launch(native_down_kernel<42>, gd, 256, 0, s, grp_ptr, grp_dptr, grp_start, n_groups, ent_dst, hq, L, out, wide, h16); break;
        case 10: strata::kernels::pdl::launch(native_down_kernel<10>, gd, 256, 0, s, grp_ptr, grp_dptr, grp_start, n_groups, ent_dst, hq, L, out, wide, h16); break;
        case 11: strata::kernels::pdl::launch(native_down_kernel<11>, gd, 256, 0, s, grp_ptr, grp_dptr, grp_start, n_groups, ent_dst, hq, L, out, wide, h16); break;
        case 12: strata::kernels::pdl::launch(native_down_kernel<12>, gd, 256, 0, s, grp_ptr, grp_dptr, grp_start, n_groups, ent_dst, hq, L, out, wide, h16); break;
        case 13: strata::kernels::pdl::launch(native_down_kernel<13>, gd, 256, 0, s, grp_ptr, grp_dptr, grp_start, n_groups, ent_dst, hq, L, out, wide, h16); break;
        case 14: strata::kernels::pdl::launch(native_down_kernel<14>, gd, 256, 0, s, grp_ptr, grp_dptr, grp_start, n_groups, ent_dst, hq, L, out, wide, h16); break;
        case 16: strata::kernels::pdl::launch(native_down_kernel<16>, gd, 256, 0, s, grp_ptr, grp_dptr, grp_start, n_groups, ent_dst, hq, L, out, wide, h16); break;
        case 17: strata::kernels::pdl::launch(native_down_kernel<17>, gd, 256, 0, s, grp_ptr, grp_dptr, grp_start, n_groups, ent_dst, hq, L, out, wide, h16); break;
        case 19: strata::kernels::pdl::launch(native_down_kernel<19>, gd, 256, 0, s, grp_ptr, grp_dptr, grp_start, n_groups, ent_dst, hq, L, out, wide, h16); break;
        case 21: strata::kernels::pdl::launch(native_down_kernel<21>, gd, 256, 0, s, grp_ptr, grp_dptr, grp_start, n_groups, ent_dst, hq, L, out, wide, h16); break;
        case 22: strata::kernels::pdl::launch(native_down_kernel<22>, gd, 256, 0, s, grp_ptr, grp_dptr, grp_start, n_groups, ent_dst, hq, L, out, wide, h16); break;
        case 29: strata::kernels::pdl::launch(native_down_kernel<29>, gd, 256, 0, s, grp_ptr, grp_dptr, grp_start, n_groups, ent_dst, hq, L, out, wide, h16); break;
        case 144: strata::kernels::pdl::launch(native_down_kernel<144>, gd, 256, 0, s, grp_ptr, grp_dptr, grp_start, n_groups, ent_dst, hq, L, out, wide, h16); break;
        case 145: strata::kernels::pdl::launch(native_down_kernel<145>, gd, 256, 0, s, grp_ptr, grp_dptr, grp_start, n_groups, ent_dst, hq, L, out, wide, h16); break;
        case 146: strata::kernels::pdl::launch(native_down_kernel<146>, gd, 256, 0, s, grp_ptr, grp_dptr, grp_start, n_groups, ent_dst, hq, L, out, wide, h16); break;
        case 147: strata::kernels::pdl::launch(native_down_kernel<147>, gd, 256, 0, s, grp_ptr, grp_dptr, grp_start, n_groups, ent_dst, hq, L, out, wide, h16); break;
        case 148: strata::kernels::pdl::launch(native_down_kernel<148>, gd, 256, 0, s, grp_ptr, grp_dptr, grp_start, n_groups, ent_dst, hq, L, out, wide, h16); break;
        case 149: strata::kernels::pdl::launch(native_down_kernel<149>, gd, 256, 0, s, grp_ptr, grp_dptr, grp_start, n_groups, ent_dst, hq, L, out, wide, h16); break;
        case 150: strata::kernels::pdl::launch(native_down_kernel<150>, gd, 256, 0, s, grp_ptr, grp_dptr, grp_start, n_groups, ent_dst, hq, L, out, wide, h16); break;
        case 151: strata::kernels::pdl::launch(native_down_kernel<151>, gd, 256, 0, s, grp_ptr, grp_dptr, grp_start, n_groups, ent_dst, hq, L, out, wide, h16); break;
        default: std::fprintf(stderr, "native_expert_grouped: down type %d\n", L.d_type); return false;
    }
    check("native_expert_grouped/down");
    return true;   // launched
}
}  // namespace strata::kernels

// ---- Volta prompt experts (MANTISSA_PF_WMMA): a group's experts as one launch of FP16 tensor-core tiles, the weights
// dequantized into shared memory by dq_dispatch (the FP16 path's own formulas), the activations FP16, FP32 sums.
// Replaces MMQ's dp4a products on sm_70, and the FP16 path's dequantize-to-global + one cuBLAS call per expert.
#include <mma.h>
namespace strata::kernels {
namespace {
constexpr int WG_BM = 64, WG_BN = 128, WG_THREADS = 256, WG_XK = 128, WG_MT = 4;
// The static codebook a TY carries (the kernel's `codebook`), which counts toward the block's shared memory.
__host__ __device__ constexpr size_t wg_codebook_words(int ty) {
    return (size_t) (ty == 22 ? 1024 : ty == 21 ? 256 : ty == 18 ? 128 : 2);
}
__host__ __device__ constexpr size_t gemm_iq_f16_grouped_smem(int wk, int xk = WG_XK) {
    return (size_t) WG_BN * (wk + 8) * 2 + (size_t) WG_BM * (xk + 8) * 2;
}
// A block covers 128 weight rows of one expert and up to MT * WG_BM token rows.
// Each weight chunk is decoded once into shared memory; activations use a BM x XK tile.
// Eight warps use 32 x 32 m-tiles and FP32 accumulators for MT m-tiles.
// DEC selects the decoder: 0 dq_dispatch (WK 256) or, for TY 18/21/22 at WK 128, dq_iq3_xxs_half / dq_iq3_s_half /
// dq_iq2_s_half, 1 Q2_0 (64 values), 2 IQ4_NL (32 values).  Two tile shapes: the wide one (MT = WG_MT = 4, 256 token
// rows, one block per SM) and the small one (MT = 2, 128 token rows, 43 KiB of weight tile at XK 64 or 39 KiB at
// XK 32, plus the static codebook under 48 KiB, so two blocks fit one V100 SM).  The launcher picks the shape from
// the launch's largest expert; both are exact and differ only in how many token rows share one weight decode.
// Optional ids gather input rows.  With a weight table (wsrc 1 = gate/up, 2 = down) expert e's matrix is the
// table's device pointer; otherwise experts are contiguous with expert_bytes stride.
template<int WK, int DEC, int TY = 0, int XK = WG_XK, int MT = WG_MT>
__global__ void __launch_bounds__(WG_THREADS, MT == 2 ? 2 : 1) gemm_iq_f16_grouped_kernel(
        int ty, const uint8_t* __restrict__ W, size_t expert_bytes, size_t row_bytes, int K,
        const __half* __restrict__ X, int ldx, const int32_t* __restrict__ bounds, const int32_t* __restrict__ ids,
        int ch_per_e, float* __restrict__ Y, int ldy, int wsrc, GroupedWeightTable tbl) {
    STRATA_PDL_ENTRY();
    static_assert(gemm_iq_f16_grouped_smem(WK, XK) >= (size_t) WG_BM * (WG_BN + 4) * sizeof(float));
    static_assert(DEC != 2 || WK == 128, "IQ4_NL decodes one 128-value chunk per k0 step");
    static_assert(MT != 2 || (WK == 128 && (XK == 64 || (TY == 22 && XK == 32))),
                  "the two-m-tile tiles are the 128-value chunks; only IQ2_S's 8 KiB codebook needs XK 32");
    static_assert(MT != 2 || wg_codebook_words(TY) * sizeof(uint64_t) + gemm_iq_f16_grouped_smem(WK, XK) <= 48 * 1024,
                  "a small tile's static codebook and dynamic tiles must fit 48 KiB so two blocks fit one SM");
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    using namespace nvcuda;
    constexpr int LDW = WK + 8, LDX = XK + 8;
    extern __shared__ __align__(16) unsigned char wg_smem[];
    __half* sw = reinterpret_cast<__half*>(wg_smem);            // [BN][LDW]
    __half* sx = sw + WG_BN * LDW;                              // [BM][LDX]
    const int e = blockIdx.y / ch_per_e, ch = blockIdx.y % ch_per_e;
    const int c0 = bounds[e] + ch * MT * WG_BM, r1 = bounds[e + 1];
    if (c0 >= r1) return;
    const int crow = min(MT * WG_BM, r1 - c0);
    const int nmt = (crow + WG_BM - 1) / WG_BM;
    const int n0 = blockIdx.x * WG_BN;
    const uint8_t* we = wsrc == 0 ? W + (size_t) e * expert_bytes
                                  : (const uint8_t*) (wsrc == 1 ? tbl.gu[e] : tbl.dn[e]);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = warp >> 2, wn = warp & 3;                     // rows wm*32, cols wn*32 of an m-tile
    __shared__ uint64_t codebook[wg_codebook_words(TY)];
    auto* grid32 = reinterpret_cast<uint32_t*>(codebook);
    auto* grid8 = reinterpret_cast<int8_t*>(codebook);
    if constexpr (DEC == 0 && TY != 0) {
        if constexpr (TY == 22) {
            for (int i = tid; i < 1024; i += WG_THREADS) codebook[i] = iq2s_grid[i];
        } else if constexpr (TY == 21) {
            for (int i = tid; i < 512; i += WG_THREADS) grid32[i] = iq3s_grid[i];
        } else if constexpr (TY == 18) {
            for (int i = tid; i < 256; i += WG_THREADS) grid32[i] = iq3xxs_grid[i];
        } else if (tid < 16) grid8[tid] = kvalues_iq4nl[tid];
        __syncthreads();
    } else if constexpr (DEC == 2) {
        if (tid < 16) grid8[tid] = kvalues_iq4nl[tid];
        __syncthreads();
    }
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[MT][2][2];
#pragma unroll
    for (int t = 0; t < MT; ++t)
#pragma unroll
        for (int a = 0; a < 2; ++a)
#pragma unroll
            for (int b = 0; b < 2; ++b) wmma::fill_fragment(acc[t][a][b], 0.0f);
    // the activation tiles in order (k0, m-tile, half): the next one's XQ uint4 per thread are loaded into registers
    // while the current one is multiplied (the first before the weights' dequantization)
    constexpr int XQ = WG_BM * (XK / 8) / WG_THREADS;
    const int nx = WK / XK, per_k = nmt * nx, total = (K / WK) * per_k;
    uint4 xr[XQ];
    auto load_x = [&](int it) {
        const int kb = it / per_k, rem = it % per_k, t = rem / nx, xh = rem % nx;
        const int rows = min(WG_BM, crow - t * WG_BM);
#pragma unroll
        for (int q = 0; q < XQ; ++q) {
            const int i = tid + q * WG_THREADS, r = i / (XK / 8), c = (i % (XK / 8)) * 8;
            const int row = c0 + t * WG_BM + r;                  // the output row; ids gathers its input row
            xr[q] = r < rows ? *reinterpret_cast<const uint4*>(X + (size_t) (ids ? ids[row] : row) * ldx + kb * WK +
                                                              xh * XK + c)
                             : make_uint4(0, 0, 0, 0);
        }
    };
    load_x(0);
    int it = 0;
    for (int k0 = 0; k0 < K; k0 += WK) {
        if constexpr (DEC == 0) {
            if constexpr (WK == 128 && (TY == 18 || TY == 21 || TY == 22)) {
                // The small tile: a WK-128 chunk is one 128-value half of an IQ3_XXS / IQ3_S / IQ2_S superblock,
                // its sub-blocks ib = 4*kh .. 4*kh + 3 landing at columns 0 .. 127, sixteen lanes to a row and two
                // rows per warp, so a lane decodes the same eight values per half as the 256-value decoders below
                // give it per superblock.  The wide tile keeps those decoders.
                const int kh = (k0 % 256) / 128, sub = lane & 15, rr = lane >> 4;
                for (int r = 2 * warp + rr; r < WG_BN; r += 2 * (WG_THREADS / 32)) {
                    const uint8_t* wr = we + (size_t) (n0 + r) * row_bytes;
                    auto* out = sw + r * LDW;
                    if constexpr (TY == 18) dq_iq3_xxs_half(wr, k0 / 256, kh, sub, out, grid32);
                    else if constexpr (TY == 21) dq_iq3_s_half(wr, k0 / 256, kh, sub, out, grid32);
                    else dq_iq2_s_half(wr, k0 / 256, kh, sub, out, codebook);
                }
            } else {
                for (int r = warp; r < WG_BN; r += WG_THREADS / 32) {
                    const auto* wr = we + (size_t) (n0 + r) * row_bytes;
                    auto* out = sw + r * LDW;
                    if constexpr (TY == 22) dq_iq2_s(wr, k0 / 256, out, lane, codebook);
                    else if constexpr (TY == 21) dq_iq3_s(wr, k0 / 256, out, lane, grid32);
                    else if constexpr (TY == 18) dq_iq3_xxs(wr, k0 / 256, out, lane, grid32);
                    else if constexpr (TY == 23) dq_iq4_xs(wr, k0 / 256, out, lane, grid8);
                    else dq_dispatch<__half>(ty, wr, k0 / 256, out, lane);
                }
            }
        } else if constexpr (DEC == 1) {
            const int r = tid >> 1, blk = tid & 1;               // one thread per (row, 64-value block)
            const block_q2_0* b = reinterpret_cast<const block_q2_0*>(we + (size_t) (n0 + r) * row_bytes) + k0 / 64 + blk;
            // Codes select {-d, signed zero, d, 2*d}. Pack two exact FP16 weights with
            // a byte permutation instead of repeated integer-to-float conversions.
            const uint32_t d = __half_as_ushort(b->d);
            const uint32_t z = __half_as_ushort(__hmul(b->d, __float2half(0.0f)));
            const uint32_t twice = __half_as_ushort(__hadd(b->d, b->d));
            const uint32_t table01 = (d ^ 0x8000u) | (z << 16);
            const uint32_t table23 = d | (twice << 16);
            uint4 q4;
            memcpy(&q4, b->qs, 16);
            const uint8_t* qb = reinterpret_cast<const uint8_t*>(&q4);
            __half* o = sw + r * LDW + blk * 64;
#pragma unroll
            for (int c = 0; c < 16; ++c) {
#pragma unroll
                for (int pair = 0; pair < 2; ++pair) {
                    const unsigned q = qb[c] >> (4 * pair);
                    const unsigned a = (q & 3u) << 1, b = ((q >> 2) & 3u) << 1;
                    const unsigned selector = 0x1010u | a | (a << 4) | (b << 8) | (b << 12);
                    *reinterpret_cast<uint32_t*>(o + 4 * c + 2 * pair) = __byte_perm(table01, table23, selector);
                }
            }
        } else {
            const int r = tid >> 1, h = tid & 1;                 // one thread per (row, 64-value half of the chunk)
            const block_iq4_nl* b = reinterpret_cast<const block_iq4_nl*>(we + (size_t) (n0 + r) * row_bytes) + k0 / 32 + 2 * h;
            __half* o = sw + r * LDW + h * 64;
#pragma unroll
            for (int blk = 0; blk < 2; ++blk) {
                const __half2 d = __halves2half2(b[blk].d, b[blk].d);
                const uint8_t* qs = b[blk].qs;
#pragma unroll
                for (int j = 0; j < 16; j += 2) {
                    uint16_t q;
                    memcpy(&q, qs + j, sizeof(q));
                    const __half2 lo = __floats2half2_rn((float) grid8[q & 0xf], (float) grid8[(q >> 8) & 0xf]);
                    const __half2 hi = __floats2half2_rn((float) grid8[(q >> 4) & 0xf], (float) grid8[q >> 12]);
                    *reinterpret_cast<__half2*>(o + 32 * blk + j) = __hmul2(d, lo);
                    *reinterpret_cast<__half2*>(o + 32 * blk + 16 + j) = __hmul2(d, hi);
                }
            }
        }
#pragma unroll
        for (int t = 0; t < MT; ++t) {
            if (t >= nmt) break;
#pragma unroll 1
            for (int xh = 0; xh < WK / XK; ++xh, ++it) {
                __syncthreads();                                 // the previous X tile is consumed (and W is written)
#pragma unroll
                for (int q = 0; q < XQ; ++q) {
                    const int i = tid + q * WG_THREADS, r = i / (XK / 8), c = (i % (XK / 8)) * 8;
                    *reinterpret_cast<uint4*>(sx + r * LDX + c) = xr[q];
                }
                __syncthreads();
                if (it + 1 < total) load_x(it + 1);
#pragma unroll
                for (int kk = 0; kk < XK; kk += 16) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a[2];
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b[2];
#pragma unroll
                    for (int f = 0; f < 2; ++f) {
                        wmma::load_matrix_sync(a[f], sx + (wm * 32 + f * 16) * LDX + kk, LDX);
                        wmma::load_matrix_sync(b[f], sw + (wn * 32 + f * 16) * LDW + xh * XK + kk, LDW);
                    }
#pragma unroll
                    for (int fa = 0; fa < 2; ++fa)
#pragma unroll
                        for (int fb = 0; fb < 2; ++fb) wmma::mma_sync(acc[t][fa][fb], a[fa], b[fb], acc[t][fa][fb]);
                }
            }
        }
        __syncthreads();                                         // W is consumed before the next chunk
    }
    float* so = reinterpret_cast<float*>(wg_smem);               // [BM][BN + 4] per m-tile
    constexpr int LDO = WG_BN + 4;
#pragma unroll
    for (int t = 0; t < MT; ++t) {
        if (t >= nmt) break;
        const int rows = min(WG_BM, crow - t * WG_BM);
#pragma unroll
        for (int fa = 0; fa < 2; ++fa)
#pragma unroll
            for (int fb = 0; fb < 2; ++fb)
                wmma::store_matrix_sync(so + (wm * 32 + fa * 16) * LDO + wn * 32 + fb * 16, acc[t][fa][fb], LDO, wmma::mem_row_major);
        __syncthreads();
        for (int i = tid; i < rows * (WG_BN / 4); i += WG_THREADS) {
            const int r = i / (WG_BN / 4), c = (i % (WG_BN / 4)) * 4;
            *reinterpret_cast<float4*>(Y + (size_t) (c0 + t * WG_BM + r) * ldy + n0 + c) = *reinterpret_cast<const float4*>(so + r * LDO + c);
        }
        __syncthreads();
    }
#endif
}

// The FP16 tensor cores need sm_70+, and the dynamic-shared-memory attribute is per device (a two-GPU process must
// raise it on each card): cache, per device, which instantiations the attribute was accepted for.  A 128 x 264-half
// weight tile is 83 KiB, past the 64 KiB a Turing card allows and within Volta's / Ampere's opt-in limit.  The bits:
// 1 queried, 2 the WK-256 gate/up kernels, 4 the WK-128 Q2_0 kernel, 8 the wide WK-128 IQ4_NL kernel,
// 16 the small IQ3_S tile, 32 the small IQ4_NL tile, 64 the small IQ3_XXS tile, 128 the small IQ2_S tile.  Each
// tile shape has its own bit: a device that refuses one attribute must keep that shape on the MMQ path rather than
// launch a kernel whose tile was never attributed.
unsigned gemm_iq_f16_grouped_caps(int dev) {
    static thread_local unsigned per_dev[64];   // per-thread: two prefill objects may first touch one device at once
    if (dev < 0 || dev >= 64) return 0;
    if (!(per_dev[dev] & 1u)) {
        unsigned caps = 1u;                      // queried
        int major = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && major >= 7) {
            const bool gu = cudaFuncSetAttribute(gemm_iq_f16_grouped_kernel<256, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) gemm_iq_f16_grouped_smem(256)) == cudaSuccess;
            const bool g18 = cudaFuncSetAttribute(gemm_iq_f16_grouped_kernel<256, 0, 18>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) gemm_iq_f16_grouped_smem(256)) == cudaSuccess;
            const bool g21 = cudaFuncSetAttribute(gemm_iq_f16_grouped_kernel<256, 0, 21>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) gemm_iq_f16_grouped_smem(256)) == cudaSuccess;
            const bool g22 = cudaFuncSetAttribute(gemm_iq_f16_grouped_kernel<256, 0, 22>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) gemm_iq_f16_grouped_smem(256)) == cudaSuccess;
            const bool g23 = cudaFuncSetAttribute(gemm_iq_f16_grouped_kernel<256, 0, 23>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) gemm_iq_f16_grouped_smem(256)) == cudaSuccess;
            const bool d1 = cudaFuncSetAttribute(gemm_iq_f16_grouped_kernel<128, 1, 0, 64, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) gemm_iq_f16_grouped_smem(128, 64)) == cudaSuccess;
            const bool d2 = cudaFuncSetAttribute(gemm_iq_f16_grouped_kernel<128, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) gemm_iq_f16_grouped_smem(128)) == cudaSuccess;
            const bool d21 = cudaFuncSetAttribute(gemm_iq_f16_grouped_kernel<128, 0, 21, 64, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) gemm_iq_f16_grouped_smem(128, 64)) == cudaSuccess;
            const bool d2s = cudaFuncSetAttribute(gemm_iq_f16_grouped_kernel<128, 2, 0, 64, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) gemm_iq_f16_grouped_smem(128, 64)) == cudaSuccess;
            const bool d18 = cudaFuncSetAttribute(gemm_iq_f16_grouped_kernel<128, 0, 18, 64, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) gemm_iq_f16_grouped_smem(128, 64)) == cudaSuccess;
            const bool d22 = cudaFuncSetAttribute(gemm_iq_f16_grouped_kernel<128, 0, 22, 32, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) gemm_iq_f16_grouped_smem(128, 32)) == cudaSuccess;
            if (!gu || !g18 || !g21 || !g22 || !g23 || !d1 || !d2 || !d21 || !d2s || !d18 || !d22) (void) cudaGetLastError();
            caps |= ((gu && g18 && g21 && g22 && g23) ? 2u : 0u) | (d1 ? 4u : 0u) | (d2 ? 8u : 0u) |
                    (d21 ? 16u : 0u) | (d2s ? 32u : 0u) | (d18 ? 64u : 0u) | (d22 ? 128u : 0u);
        }
        per_dev[dev] = caps;
    }
    return per_dev[dev];
}
}  // namespace

bool gemm_iq_f16_grouped_supported(int dev) { return (gemm_iq_f16_grouped_caps(dev) & 2u) != 0; }

bool gemm_iq_f16_grouped(int ty, const void* W, size_t expert_bytes, int n_out, int K, const void* X, int ldx,
                         const int32_t* bounds, int n_experts, int max_rows, float* Y, int ldy, void* stream,
                         const int32_t* ids, const GroupedWeightTable* indirect, bool down) {
    if (n_out <= 0 || K <= 0 || n_out % WG_BN != 0 || n_experts <= 0 || max_rows <= 0) return false;
    if (indirect != nullptr && n_experts > indirect->n) return false;   // the table must cover the whole launch
    if (ldx < K || ldx % 8 != 0 || ldy < n_out || ldy % 4 != 0) return false;   // uint4 loads / float4 stores
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    // The IQ gate/up formats and IQ4_NL use 128-row tiles for short groups and 256-row tiles for wide groups.
    // The weight chunk is 128 values for IQ4_NL and Q2_0, and 128 (short) or 256 (wide) for IQ3_XXS / IQ3_S / IQ2_S.
    const int dec = ty == 42 ? 1 : ty == 20 ? 2 : 0;
    // A gate/up superblock is 256 values, so its K must split into whole 256-value chunks; the Q2_0 and IQ4_NL
    // kernels work on 64- and 32-value blocks, so a 640-column down product splits into whole 128-value chunks.
    if (dec == 0 ? (K % 256 != 0 || !is_iq(ty)) : K % 128 != 0) return false;
    const unsigned caps = gemm_iq_f16_grouped_caps(dev);
    // The small tile decodes a weight chunk once per 128 token rows but hides the decode behind two blocks per
    // SM, which wins while the group's largest expert holds at most one chunk; past that the wide tile's half as
    // frequent weight decode pays for its single block.  Both tiles are exact: only the chunking differs.
    const bool small = max_rows <= 2 * WG_BM && (dec == 2 || (dec == 0 && (ty == 18 || ty == 21 || ty == 22)));
    const unsigned need = small ? (dec == 2 ? 32u : ty == 22 ? 128u : ty == 18 ? 64u : 16u)
                                : dec == 0 ? 2u : dec == 1 ? 4u : 8u;
    if (!(caps & need)) return false;
    const size_t row_bytes = iq_row_bytes(ty, K);
    const int mt = small || dec == 1 ? 2 : WG_MT;
    const int chunks = (max_rows + mt * WG_BM - 1) / (mt * WG_BM);
    const dim3 grid((unsigned) (n_out / WG_BN), (unsigned) (n_experts * chunks));
    cudaStream_t s = (cudaStream_t) stream;
    const uint8_t* w = (const uint8_t*) W;
    const __half* x = (const __half*) X;
    const int wsrc = indirect == nullptr ? 0 : (down ? 2 : 1);
    const GroupedWeightTable tbl = indirect != nullptr ? *indirect : GroupedWeightTable{};
    if (dec == 0 && small && ty == 18)
        strata::kernels::pdl::launch(gemm_iq_f16_grouped_kernel<128, 0, 18, 64, 2>, grid, WG_THREADS, gemm_iq_f16_grouped_smem(128, 64), s, ty, w, expert_bytes, row_bytes, K, x, ldx, bounds, ids, chunks, Y, ldy, wsrc, tbl);
    else if (dec == 0 && small && ty == 21)
        strata::kernels::pdl::launch(gemm_iq_f16_grouped_kernel<128, 0, 21, 64, 2>, grid, WG_THREADS, gemm_iq_f16_grouped_smem(128, 64), s, ty, w, expert_bytes, row_bytes, K, x, ldx, bounds, ids, chunks, Y, ldy, wsrc, tbl);
    else if (dec == 0 && small && ty == 22)
        strata::kernels::pdl::launch(gemm_iq_f16_grouped_kernel<128, 0, 22, 32, 2>, grid, WG_THREADS, gemm_iq_f16_grouped_smem(128, 32), s, ty, w, expert_bytes, row_bytes, K, x, ldx, bounds, ids, chunks, Y, ldy, wsrc, tbl);
    else if (dec == 0 && ty == 18)
        strata::kernels::pdl::launch(gemm_iq_f16_grouped_kernel<256, 0, 18>, grid, WG_THREADS, gemm_iq_f16_grouped_smem(256), s, ty, w, expert_bytes, row_bytes, K, x, ldx, bounds, ids, chunks, Y, ldy, wsrc, tbl);
    else if (dec == 0 && ty == 21)
        strata::kernels::pdl::launch(gemm_iq_f16_grouped_kernel<256, 0, 21>, grid, WG_THREADS, gemm_iq_f16_grouped_smem(256), s, ty, w, expert_bytes, row_bytes, K, x, ldx, bounds, ids, chunks, Y, ldy, wsrc, tbl);
    else if (dec == 0 && ty == 22)
        strata::kernels::pdl::launch(gemm_iq_f16_grouped_kernel<256, 0, 22>, grid, WG_THREADS, gemm_iq_f16_grouped_smem(256), s, ty, w, expert_bytes, row_bytes, K, x, ldx, bounds, ids, chunks, Y, ldy, wsrc, tbl);
    else if (dec == 0 && ty == 23)
        strata::kernels::pdl::launch(gemm_iq_f16_grouped_kernel<256, 0, 23>, grid, WG_THREADS, gemm_iq_f16_grouped_smem(256), s, ty, w, expert_bytes, row_bytes, K, x, ldx, bounds, ids, chunks, Y, ldy, wsrc, tbl);
    else if (dec == 0)
        strata::kernels::pdl::launch(gemm_iq_f16_grouped_kernel<256, 0>, grid, WG_THREADS, gemm_iq_f16_grouped_smem(256), s, ty, w, expert_bytes, row_bytes, K, x, ldx, bounds, ids, chunks, Y, ldy, wsrc, tbl);
    else if (dec == 1)
        strata::kernels::pdl::launch(gemm_iq_f16_grouped_kernel<128, 1, 0, 64, 2>, grid, WG_THREADS, gemm_iq_f16_grouped_smem(128, 64), s, ty, w, expert_bytes, row_bytes, K, x, ldx, bounds, ids, chunks, Y, ldy, wsrc, tbl);
    else if (small)
        strata::kernels::pdl::launch(gemm_iq_f16_grouped_kernel<128, 2, 0, 64, 2>, grid, WG_THREADS, gemm_iq_f16_grouped_smem(128, 64), s, ty, w, expert_bytes, row_bytes, K, x, ldx, bounds, ids, chunks, Y, ldy, wsrc, tbl);
    else
        strata::kernels::pdl::launch(gemm_iq_f16_grouped_kernel<128, 2>, grid, WG_THREADS, gemm_iq_f16_grouped_smem(128), s, ty, w, expert_bytes, row_bytes, K, x, ldx, bounds, ids, chunks, Y, ldy, wsrc, tbl);
    return cudaGetLastError() == cudaSuccess;
}
}  // namespace strata::kernels
