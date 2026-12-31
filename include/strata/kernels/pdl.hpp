// include/strata/kernels/pdl.hpp - programmatic dependent launch (PDL) for the decode window's chain of small kernels.
//
// A Qwen4 verify window is about a thousand short kernels in a row (per layer: the hyper-connection read, the q8
// quantize and GEMVs of the mixer, the router, the shared expert, the experts, the combine). Each one waits for the
// one before it to finish and flush before its blocks are even scheduled, and on a laptop GPU that gap is a few
// microseconds a kernel, all of it on the window's critical path (the CPU lane cannot start a layer's missing experts
// before the GPU has routed it). With PDL the next kernel is launched while the one before it finishes and waits in
// `griddepcontrol.wait` for its results, so the launch and the block start overlap the tail of the kernel before.
//
// PDL needs compute capability 9.0 or newer, so among consumer cards only the RTX 50 series (12.0) has it, where it is on
// for the engine that asks (wanted(): Qwen4's, measured; the others launch these kernels as before).
// On an RTX 5070 Laptop (WDDM) Qwen4 35B A3B's rounds take 2-3% less with it; when the CPU's workers spun between two
// layers the card had too little power left for it to show.  MANTISSA_PDL=1 turns it on on any 9.0+ card, =0 off; without
// it every GPU runs the same launches as before (triple chevrons, no attribute).
//
// The contract: a kernel launched with pdl::launch starts with STRATA_PDL_ENTRY(), before its first read or write of
// global memory. griddepcontrol.wait returns only once every grid it depends on has COMPLETED and its writes are
// visible, so the kernel sees exactly what it saw before; launch_dependents right after only lets the next kernel's
// blocks be scheduled early (they wait in turn). A kernel launched the ordinary way runs the two instructions as no-ops,
// and below sm_90 they are not compiled at all. tools/check_pdl.py checks the contract on every pdl::launch.
// A kernel whose code was built for an architecture below sm_90 (a PTX JIT from compute_89 on an RTX 50) has no
// wait compiled in, so pdl::launch looks at the kernel's own PTX version and launches it the ordinary way then.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <utility>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define STRATA_PDL_ENTRY()                                                                                            \
    do {                                                                                                              \
        asm volatile("griddepcontrol.wait;" ::: "memory");                                                           \
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");                                              \
    } while (0)
#else
#define STRATA_PDL_ENTRY() \
    do {                   \
    } while (0)
#endif

// A kernel whose first reads are weights, which nothing writes, starts with STRATA_PDL_WEIGHTS_FIRST() instead: it starts
// their loads and only then comes STRATA_PDL_ENTRY(), so they cross from the VRAM while the kernel before it still runs.
//
// The order of the two instructions matters to the compiler, not only to the card.  A load through __ldg or through a
// `const __restrict__` pointer (LDG.CONSTANT) is one nothing writes, to ptxas, and it moves it across griddepcontrol.wait (ACQBULK)
// both ways; launch_dependents (PREEXIT) is what no load crosses.  With launch_dependents first, a kernel read its number of
// groups before the wait, still the one of the layer before, and the engine wrote broken text; and with the wait first, weights
// loaded with __ldg above it were loaded after it all the same.  So: the wait, then launch_dependents, and the weights
// before them with pdl::early() (tools/check_pdl_sass.py looks at the code ptxas wrote).
#define STRATA_PDL_WEIGHTS_FIRST() \
    do {                           \
    } while (0)

namespace strata::kernels::pdl {

/// The engine wants it on the cards it was measured on; called by its main, before the first launch.
void wanted();

/// Whether the current device launches with PDL (decided once per device: wanted(), compute capability, runtime and driver
/// 12.3 or newer for PDL inside graph capture, MANTISSA_PDL).
bool enabled();

/// Whether this kernel's code was compiled for sm_90 or newer, so STRATA_PDL_ENTRY() is in it (cached per kernel).
bool compiled_with_wait(const void* kernel);

/// The kernels launched with PDL so far in this process (a check that the path is taken, for the logs and tests).
long long launches();
void count_launch();

#if defined(__CUDACC__)
/// A load that stays before STRATA_PDL_ENTRY() when it is written there; for what no kernel just before this one writes.
__device__ __forceinline__ uint16_t early(const uint16_t* p) {
    uint16_t v;
    asm volatile("ld.global.u16 %0, [%1];" : "=h"(v) : "l"(p));
    return v;
}
__device__ __forceinline__ float early(const float* p) {
    float v;
    asm volatile("ld.global.f32 %0, [%1];" : "=f"(v) : "l"(p));
    return v;
}
__device__ __forceinline__ uint2 early(const uint2* p) {
    uint2 v;
    asm volatile("ld.global.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}
__device__ __forceinline__ uint4 early(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

/// Before STRATA_PDL_ENTRY(): `bytes` of weights from p on into the L2, a word of each 32-byte sector, over a block of
/// `threads` threads.  A prefetch, not a load: nothing waits for it, and a sector does not come up to the block's own cache only
/// to come again when the product reads it.  On an RTX 5070 Laptop, against loads thrown away, a pass took 6-7% less on
/// GLM-4.7-Flash and 4-5% less on Gemma 4 26B-A4B with its drafter.  Without PDL compiled in it does nothing.
__device__ __forceinline__ void ahead(const void* p, size_t bytes, int thread, int threads) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    const uintptr_t end = (uintptr_t) p + bytes;
    for (uintptr_t a = ((uintptr_t) p & ~(uintptr_t) 31) + (uintptr_t) thread * 32; a < end; a += (uintptr_t) threads * 32)
        asm volatile("prefetch.global.L2 [%0];" :: "l"(a));
#else
    (void) p; (void) bytes; (void) thread; (void) threads;
#endif
}

/// kernel<<<grid, block, smem, stream>>>(args...), with the PDL attribute where enabled() and the kernel has the wait.
template <class... P, class... A>
inline void launch(void (*kernel)(P...), dim3 grid, dim3 block, size_t smem, cudaStream_t stream, A&&... args) {
    if (enabled() && compiled_with_wait((const void*) kernel)) {
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = grid;
        cfg.blockDim = block;
        cfg.dynamicSmemBytes = smem;
        cfg.stream = stream;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
        cudaLaunchKernelEx(&cfg, kernel, std::forward<A>(args)...);
        count_launch();
        return;
    }
    kernel<<<grid, block, smem, stream>>>(std::forward<A>(args)...);
}
#endif

}  // namespace strata::kernels::pdl
