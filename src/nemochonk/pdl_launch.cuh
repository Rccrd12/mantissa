// pdl_launch.cuh - programmatic dependent launch (the RTX 50 series): a kernel may start while the one before it ends, and
// waits for it before it reads or writes anything that kernel, or one after it, may touch.
//
// A kernel launched with pdl_go waits before its first read of what another kernel writes (pdl_enter, pdl_wait); launched the
// usual way the same instructions do nothing.  A step of a token is a thousand kernels, most of a few microseconds.
#pragma once

#include <utility>

namespace nemo {

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
// the kernel before is done: this one goes on, and the next may be placed on the GPU.  Always in this order: a kernel that lets
// the next in before its own wait puts three in a row on the GPU, and NVIDIA's own checker of schedules refuses it (CuTe's
// Programmatic Dependent Launch page); Qwen4's engine wrote broken text with it
__device__ __forceinline__ void pdl_enter() {
    pdl_wait();
    pdl_trigger();
}

#if defined(__CUDACC__)
inline bool g_pdl = false, g_pdl_all = false;   // the products with the matrices on the GPU; a step's other kernels too (trunk_init)
inline bool g_pdl_join = false;                 // the next kernel waits for another stream's too: launched the usual way

template <class... P, class... A>
void pdl_go_if(bool on, void (*kernel)(P...), dim3 blocks, int threads, size_t shared, cudaStream_t s, A&&... a) {
    if (std::exchange(g_pdl_join, false) || !on) {
        kernel<<<blocks, threads, shared, s>>>(static_cast<P>(a)...);
        return;
    }
    cudaLaunchConfig_t c = {};
    c.gridDim = blocks;
    c.blockDim = dim3((unsigned) threads);
    c.dynamicSmemBytes = shared;
    c.stream = s;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    c.attrs = at;
    c.numAttrs = 1;
    cudaLaunchKernelEx(&c, kernel, static_cast<P>(a)...);
}
template <class... P, class... A>
void pdl_go(void (*kernel)(P...), dim3 blocks, int threads, size_t shared, cudaStream_t s, A&&... a) {
    pdl_go_if(g_pdl_all, kernel, blocks, threads, shared, s, a...);
}
#endif

}  // namespace nemo
