// src/kernels/cuda/read_ahead.cu - see read_ahead.hpp.
#include "strata/kernels/read_ahead.hpp"

#include "strata/kernels/pdl.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

constexpr int kThreads = 128;
constexpr int kEach = (int) (kReadAheadChunk / 32 / kThreads);   // 32-byte sectors a thread
static_assert(kEach * kThreads * 32 == (int) kReadAheadChunk, "a chunk is whole sectors of every thread");

/// One word of every 32-byte sector of a chunk (the L2 fetches by sectors).
__device__ __forceinline__ void read_chunk(const uint8_t* c, int t) {
#pragma unroll
    for (int j = 0; j < kEach; ++j) (void) *(const volatile uint32_t*) (c + (size_t) (t + kThreads * j) * 32);
}

__global__ void read_all_kernel(const uint8_t* p, uint32_t n) { STRATA_PDL_ENTRY();
    for (uint32_t k = blockIdx.x; k < n; k += gridDim.x) read_chunk(p + (size_t) k * kReadAheadChunk, (int) threadIdx.x);
}

__global__ void wait_read_kernel(const volatile uint32_t* flag, uint32_t value, ReadAhead a) { STRATA_PDL_ENTRY();
    if (blockIdx.x == 0) {   // the wait itself
        if (threadIdx.x != 0) return;
        a.next_cursor[0] = 0;
        a.next_done[0] = 0;
        a.next_done[1] = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
        while (*flag < value) {}
#else
        while (*flag < value) __nanosleep(100);
#endif
        *(volatile uint32_t*) a.done = 1;
        __threadfence_system();
        return;
    }
    __shared__ uint32_t k;
    for (;;) {
        if (threadIdx.x == 0) k = *(volatile uint32_t*) a.done != 0 ? a.n : atomicAdd(a.cursor, 1);
        __syncthreads();
        const uint32_t mine = k;
        if (mine >= a.n) return;
        read_chunk((const uint8_t*) (uintptr_t) a.chunks[mine], (int) threadIdx.x);
        __syncthreads();
    }
}

int sm_count() {
    int dev = 0, n = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
    return n > 0 ? n : 16;
}

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace

void read_ahead(const void* p, size_t bytes, void* stream) {
    const uint32_t n = (uint32_t) (bytes / kReadAheadChunk);
    if (n == 0) return;
    static const int sms = sm_count();
    strata::kernels::pdl::launch(read_all_kernel, (unsigned) sms * 2, kThreads, 0, (cudaStream_t) stream, (const uint8_t*) p, n);
    check("read_ahead");
}

void wait_flag_read_ahead(const uint32_t* flag, uint32_t value, const ReadAhead& a, int blocks, void* stream) {
    strata::kernels::pdl::launch(wait_read_kernel, (unsigned) (1 + blocks), kThreads, 0, (cudaStream_t) stream, flag, value, a);
    check("wait_flag_read_ahead");
}

}  // namespace strata::kernels
