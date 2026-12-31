// include/strata/kernels/q8_1.cuh - native_quantize_q8_1's int8 copy of a row, made by the kernel that computes the row: the
// matrix after it waits for one launch, not two.  The same bits.
#pragma once

#include <cuda_fp16.h>

#include <cfloat>
#include <cstddef>
#include <cstdint>

namespace strata::kernels {

struct alignas(4) Q8_1Row { __half2 ds; int8_t q[32]; };   // 32 values: their scale and sum, their codes

// n values of a row that native_mmvq and native_expert_grouped read as Q8_1
constexpr bool q8_1_fits(int n) { return n > 0 && n % 32 == 0; }
constexpr size_t q8_1_at(size_t n) { return n / 32 * sizeof(Q8_1Row); }   // (bytes of n values)

#if defined(__CUDACC__)
// (native_mmvq.cu is compiled with --use_fast_math: its division, whatever this file's flags)
__device__ __forceinline__ float q8_1_div(float a, float b) {
    float r;
    asm("div.approx.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}
// The 32 lanes of a warp hold a block's values, lane i the i-th
__device__ __forceinline__ void q8_1_put(float x, Q8_1Row* y) {
    const int lane = threadIdx.x & 31;
    float top = fabsf(x), sum = x;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, o));
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
    }
    const float d = fminf(q8_1_div(top, 127.0f), 65504.0f);
    y->q[lane] = top < FLT_MIN ? (int8_t) 0 : (int8_t) fmaxf(-127.0f, fminf(127.0f, roundf(q8_1_div(x, d))));
    if (lane == 0) y->ds = __floats2half2_rn(d, fmaxf(-65504.0f, fminf(65504.0f, sum)));
}
#endif

}  // namespace strata::kernels
