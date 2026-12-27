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
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");                                              \
        asm volatile("griddepcontrol.wait;" ::: "memory");                                                           \
    } while (0)
#else
#define STRATA_PDL_ENTRY() \
    do {                   \
    } while (0)
#endif

// A kernel whose first reads are weights, which nothing writes, starts with STRATA_PDL_WEIGHTS_FIRST() instead: it starts
// their loads and only then comes STRATA_PDL_ENTRY(), so they cross from the VRAM while the kernels before it still
// run.  STRATA_PDL_ENTRY() lets the next kernel in before its own wait: that one waits for this whole grid, so for
// everything this grid waits for, and a kernel some places ahead starts its loads that much earlier.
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
/// Before STRATA_PDL_ENTRY(): `bytes` of weights from p on into the L2, a word of each 32-byte sector, over a block of
/// `threads` threads.  For what is about a sector a thread: each further one waits for the one before.  Without PDL compiled in it does nothing.
__device__ __forceinline__ void ahead(const void* p, size_t bytes, int thread, int threads) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    const uintptr_t end = (uintptr_t) p + bytes;
    for (uintptr_t a = ((uintptr_t) p & ~(uintptr_t) 31) + (uintptr_t) thread * 32; a < end; a += (uintptr_t) threads * 32)
        (void) *(const volatile uint32_t*) a;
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
