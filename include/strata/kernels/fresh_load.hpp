// include/strata/kernels/fresh_load.hpp - device loads of memory another block, device or the host writes, and the
// device's clock in ns.
//
// CUDA has cache-hint loads for this (__ldcg: past L1, from L2; __ldcv: not cached, fetched again) and a nanosecond
// %globaltimer.
#pragma once

#if defined(__CUDACC__)

#include <cstdint>

namespace strata::kernels {


// written by another block of this kernel or an earlier one: past L1 (CUDA __ldcg, kept in L2)
__device__ __forceinline__ float ld_l2(const float* p) {
    return __ldcg(p);
}

// written by another device or the host (pinned or peer memory): never from a stale cache line (CUDA __ldcv)
__device__ __forceinline__ float4 ld_fresh_v(const float4* p) {
    return __ldcv(p);
}

// the device's clock in ns: NVIDIA's %globaltimer
__device__ __forceinline__ unsigned long long clock_ns() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

}  // namespace strata::kernels

#endif  // defined(__CUDACC__)
