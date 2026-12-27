// tq_righe.cuh - Gyro's experts (TQ2_T, 144) with an entry's activations in registers: they are the same for every row of a warp,
// and one of a lane's nine loads in four words.  Included by tq_banco.cu alone.  The same bits as tq2t_rows_kernel.
#pragma once

struct TqRaw { uint32_t v, before; float dw; };
__device__ __forceinline__ TqRaw tq_raw(const uint8_t* wr, int kbx, int l) {
    const uint8_t* block = wr + (size_t) kbx * 34;
    const uint8_t* qs8 = block + 2;
    return {((const uint16_t*) qs8)[2 * l] | (uint32_t) ((const uint16_t*) qs8)[2 * l + 1] << 16, qs8[(4 * l + 31) & 31],
            __half2float(*(const __half*) block) * TQ_LUT_I8_SCALE};
}
__device__ __forceinline__ int4 tq_decode(const TqRaw& r, const uint16_t* lut) {
    const uint32_t v = r.v;
    const uint32_t st[4] = {r.before << 8 | (v & 0xFF), (v & 0xFF) << 8 | (v >> 8 & 0xFF), (v & 0xFF00) | (v >> 16 & 0xFF), (v >> 8 & 0xFF00) | v >> 24};
    int w[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t x = (st[j] & 0x7FFFu) * 0x9E3779B1u;
        w[j] = (int) ((uint32_t) lut[x >> 21] | (uint32_t) lut[(x >> 10) & 2047u] << 16);
    }
    return make_int4(w[0], w[1], w[2], w[3]);
}

// RS rows of a warp, WARPS apart from row0 on, against NC entries from e on.  AHEAD: a row's loads all go out before the first is used
template<int NC, int RS, bool AHEAD, int WARPS, bool DOWN>
__device__ __forceinline__ void tq_held(const NativeExpertLayout& L, const uint8_t* blob, int row0, int n_out, const block_q8_1* xq, int lane,
                                        const int32_t* ent, int e, float* out, float* up, const uint16_t* lut) {
    constexpr int IT = DOWN ? 1 : 4;                       // 512 or 2048 values a row, 16 a lane
    const int l = lane & 7, xb = 16 * IT;
    int4 a[IT][NC];
    float d[IT][NC];
#pragma unroll
    for (int i = 0; i < IT; ++i)
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const block_q8_1* y = xq + (size_t) (DOWN ? e + c : ent[e + c]) * xb + (size_t) (4 * i + (lane >> 3)) * 4 + l / 2;
            const int* q = (const int*) y->qs + 4 * (l & 1);
            a[i][c] = make_int4(q[0], q[1], q[2], q[3]);
            d[i][c] = __low2float(y->ds);
        }
    const int64_t n = DOWN ? L.n_embd : L.n_ff;
    for (int q = 0; q < RS; ++q) {
        const int row = row0 + q * WARPS;
        if (row >= n_out) return;
        const bool is_up = !DOWN && row >= L.n_ff;
        const int r = is_up ? row - (int) L.n_ff : row;
        const uint8_t* wr = blob + (DOWN ? L.down_off + (size_t) r * L.d_row : (is_up ? L.up_off : 0) + (size_t) r * L.gu_row);
        float s[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) s[c] = 0.0f;
        TqRaw raw[IT];
        if (AHEAD)
#pragma unroll
            for (int i = 0; i < IT; ++i) raw[i] = tq_raw(wr, 4 * i + (lane >> 3), l);
#pragma unroll
        for (int i = 0; i < IT; ++i) {
            if (!AHEAD) raw[i] = tq_raw(wr, 4 * i + (lane >> 3), l);
            const int4 w = tq_decode(raw[i], lut);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                int sum = ggml_cuda_dp4a(w.x, a[i][c].x, 0);
                sum = ggml_cuda_dp4a(w.y, a[i][c].y, sum);
                sum = ggml_cuda_dp4a(w.z, a[i][c].z, sum);
                sum = ggml_cuda_dp4a(w.w, a[i][c].w, sum);
                s[c] += raw[i].dw * d[i][c] * (float) sum;
            }
        }
        float* dst = is_up ? up : out;
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            s[c] = warp_sum(s[c]);
            if (lane == 0) dst[(size_t) (DOWN ? ent[e + c] : e + c) * n + r] = s[c];
        }
    }
}

template<int RS, bool AHEAD, int WARPS, bool DOWN>
__global__ void __launch_bounds__(WARPS * 32) tq_tenute_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                                                               const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent,
                                                               const block_q8_1* __restrict__ xq, NativeExpertLayout L, float* __restrict__ out,
                                                               float* __restrict__ up) {
    const int ng = *n_groups;
    if ((int) blockIdx.y >= ng) return;
    __shared__ uint4 buf[256];
    for (int i = threadIdx.x; i < 256; i += WARPS * 32) buf[i] = ((const uint4*) tq_lut_i8)[i];
    __syncthreads();
    const uint16_t* lut = (const uint16_t*) buf;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int n_out = (int) (DOWN ? L.n_embd : 2 * L.n_ff), row0 = blockIdx.x * WARPS * RS + warp;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const uint8_t* blob = (const uint8_t*) grp_ptr[g];
        const int e1 = grp_start[g + 1];
        int e = grp_start[g];
        for (; e + 2 <= e1; e += 2) tq_held<2, RS, AHEAD, WARPS, DOWN>(L, blob, row0, n_out, xq, lane, ent, e, out, up, lut);
        if (e < e1) tq_held<1, RS, AHEAD, WARPS, DOWN>(L, blob, row0, n_out, xq, lane, ent, e, out, up, lut);
    }
}
template<int RS, bool AHEAD, int WARPS, bool DOWN>
void tenute(const NativeExpertLayout& L, const unsigned long long* p, const int32_t* st, const int32_t* ng, const int32_t* ent, const block_q8_1* x,
            float* out, float* up, int gy, cudaStream_t s) {
    const int rows = (int) (DOWN ? L.n_embd : 2 * L.n_ff);
    tq_tenute_kernel<RS, AHEAD, WARPS, DOWN><<<dim3((rows + WARPS * RS - 1) / (WARPS * RS), gy), WARPS * 32, 0, s>>>(p, st, ng, ent, x, L, out, up);
}
