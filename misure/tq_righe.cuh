// tq_righe.cuh - other kernels for Gyro's experts (TQ2_T, 144): the codebook in the block's shared memory, more rows a block.
// Included by iq_kernels.cu in the engine prova_perno2.py builds (MANTISSA_TQ picks one) and by tq_banco.cu.  The same bits as
// native_gu_kernel<144> and native_down_kernel<144>.
#pragma once

__device__ __forceinline__ const uint16_t* stage_lut(uint32_t* buf) {   // 4 KB: a uint4 a thread
    ((uint4*) buf)[threadIdx.x] = ((const uint4*) tq_lut_i8)[threadIdx.x];
    __syncthreads();
    return (const uint16_t*) buf;
}

struct TqW { int v[4]; float dw; };
// tq_lane<144> with the codebook at lut; SHF: the byte before a lane's four comes from its neighbour, not from memory
template<bool SHF>
__device__ __forceinline__ TqW tq_load(const uint8_t* row, int kbx, int l, int lane, const uint16_t* lut) {
    const uint8_t* b = row + (size_t) kbx * 34;
    const uint16_t* qs = (const uint16_t*) (b + 2);
    const uint32_t v = qs[2 * l] | (uint32_t) qs[2 * l + 1] << 16;
    const uint32_t before = SHF ? __shfl_sync(0xffffffffu, v, (lane & ~7) | ((lane + 7) & 7)) >> 24 : b[2 + ((4 * l + 31) & 31)];
    const uint32_t st[4] = {before << 8 | (v & 0xFF), (v & 0xFF) << 8 | (v >> 8 & 0xFF), (v & 0xFF00) | (v >> 16 & 0xFF),
                            (v >> 8 & 0xFF00) | v >> 24};
    TqW r;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t x = (st[j] & 0x7FFFu) * 0x9E3779B1u;
        r.v[j] = (int) ((uint32_t) lut[x >> 21] | (uint32_t) lut[(x >> 10) & 2047u] << 16);
    }
    r.dw = __half2float(*(const __half*) b) * TQ_LUT_I8_SCALE;
    return r;
}
template<int NC, bool SHF>
__device__ __forceinline__ void tq_row(const uint8_t* row, const block_q8_1* const* xs, int nb, int lane, float* s, const uint16_t* lut) {
#pragma unroll
    for (int c = 0; c < NC; ++c) s[c] = 0.0f;
    for (int k = lane; k < nb * 8; k += 32) {
        const int kbx = k >> 3, l = k & 7;
        const TqW w = tq_load<SHF>(row, kbx, l, lane, lut);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const block_q8_1* y = xs[c] + (size_t) kbx * 4 + l / 2;
            int sumi = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) sumi = ggml_cuda_dp4a(w.v[j], get_int_b4(y->qs, 4 * (l & 1) + j), sumi);
            s[c] += w.dw * __low2float(y->ds) * (float) sumi;
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) s[c] = warp_sum(s[c]);
}
// entries e .. e1 of a group against one row; DOWN: the entry's own rows of hq, written to its ent_dst
template<int NC, bool SHF, bool DOWN>
__device__ __forceinline__ int tq_entries(const uint8_t* wr, const block_q8_1* xq, int xb, int nb, int lane, const int32_t* ent, int e,
                                          int e1, float* dst, int64_t n, int r, const uint16_t* lut) {
    for (; e + NC <= e1; e += NC) {
        const block_q8_1* xs[NC];
        float s[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) xs[c] = xq + (size_t) (DOWN ? e + c : ent[e + c]) * xb;
        tq_row<NC, SHF>(wr, xs, nb, lane, s, lut);
        if (lane == 0) {
#pragma unroll
            for (int c = 0; c < NC; ++c) dst[(size_t) (DOWN ? ent[e + c] : e + c) * n + r] = s[c];
        }
    }
    return e;
}
// RS rows a warp, one after the other: a block pays its 4 KB once for 8 RS rows of each of its groups
template<int RS, bool SHF, bool SHARED, bool DOWN>
__global__ void __launch_bounds__(256) tq_rows_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                                                      const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent,
                                                      const block_q8_1* __restrict__ xq, NativeExpertLayout L, float* __restrict__ out,
                                                      float* __restrict__ up) {
    const int ng = *n_groups;
    if ((int) blockIdx.y >= ng) return;
    __shared__ alignas(16) uint32_t buf[SHARED ? 1024 : 4];
    const uint16_t* lut = SHARED ? stage_lut(buf) : tq_lut_i8;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int n_in = (int) (DOWN ? L.n_ff : L.n_embd), n_out = (int) (DOWN ? L.n_embd : 2 * L.n_ff), nb = n_in / 128, xb = n_in / 32;
    for (int g = blockIdx.y; g < ng; g += gridDim.y)
        for (int q = 0; q < RS; ++q) {
            const int row = (blockIdx.x * RS + q) * 8 + warp;
            if (row >= n_out) break;
            const bool is_up = !DOWN && row >= L.n_ff;
            const int r = is_up ? row - (int) L.n_ff : row;
            const uint8_t* wr = (const uint8_t*) grp_ptr[g] + (DOWN ? L.down_off + (size_t) r * L.d_row
                                                                    : (is_up ? L.up_off : 0) + (size_t) r * L.gu_row);
            float* dst = is_up ? up : out;
            const int64_t n = DOWN ? L.n_embd : L.n_ff;
            const int e1 = grp_start[g + 1];
            int e = tq_entries<4, SHF, DOWN>(wr, xq, xb, nb, lane, ent, grp_start[g], e1, dst, n, r, lut);
            if (e + 3 == e1) e = tq_entries<3, SHF, DOWN>(wr, xq, xb, nb, lane, ent, e, e1, dst, n, r, lut);
            e = tq_entries<2, SHF, DOWN>(wr, xq, xb, nb, lane, ent, e, e1, dst, n, r, lut);
            tq_entries<1, SHF, DOWN>(wr, xq, xb, nb, lane, ent, e, e1, dst, n, r, lut);
        }
}
template<int RS, bool SHF, bool SHARED, bool DOWN>
void launch(const NativeExpertLayout& L, const unsigned long long* p, const int32_t* st, const int32_t* ng, const int32_t* ent,
            const block_q8_1* x, float* out, float* up, int gy, cudaStream_t s) {
    const int rows = (int) (DOWN ? L.n_embd : 2 * L.n_ff);
    tq_rows_kernel<RS, SHF, SHARED, DOWN><<<dim3((rows + 8 * RS - 1) / (8 * RS), gy), 256, 0, s>>>(p, st, ng, ent, x, L, out, up);
}

// v: rows a warp takes (1, 2, 4, 8), + 10 with the neighbour's byte by a shuffle
template<bool DOWN>
void launch_v(int v, const NativeExpertLayout& L, const unsigned long long* p, const int32_t* st, const int32_t* ng, const int32_t* ent,
              const block_q8_1* x, float* out, float* up, int gy, cudaStream_t s) {
    switch (v) {
        case 1: launch<1, false, true, DOWN>(L, p, st, ng, ent, x, out, up, gy, s); break;
        case 2: launch<2, false, true, DOWN>(L, p, st, ng, ent, x, out, up, gy, s); break;
        case 8: launch<8, false, true, DOWN>(L, p, st, ng, ent, x, out, up, gy, s); break;
        case 11: launch<1, true, true, DOWN>(L, p, st, ng, ent, x, out, up, gy, s); break;
        case 14: launch<4, true, true, DOWN>(L, p, st, ng, ent, x, out, up, gy, s); break;
        default: launch<4, false, true, DOWN>(L, p, st, ng, ent, x, out, up, gy, s);
    }
}
