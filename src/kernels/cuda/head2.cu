// src/kernels/cuda/head2.cu - see include/strata/kernels/head2.hpp.
#include "strata/kernels/head2.hpp"
#include "strata/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>

#include "head2.cuh"

namespace strata::kernels {
namespace {

int sms() {
    static const int n = [] {
        int dev = 0, v = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev);
        return v;
    }();
    return n;
}

void check(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    std::fprintf(stderr, "mantissa head2: %s: %s\n", what, cudaGetErrorString(e));
    std::abort();
}

// as many blocks as the card holds at once
template <class F>
int grid(F* kernel, size_t smem, int tiles) {
    int occ = 0;
    if (smem > 48 * 1024) check(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem), "shared memory");
    check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kernel, kH2Threads, smem), "occupancy");
    return std::min(std::max(occ, 1) * sms(), (tiles + 7) / 8);
}

template <int NC>
void rough(const void* w, const void* x, float* y, int n_out, const float* bias, void* counts, cudaStream_t s) {
    const size_t smem = (size_t) NC * (128 * 16 + 128 * 8 + kH2Bins * 2);
    const int g = grid(head2_rough_kernel<NC>, smem, n_out / 32);
    pdl::launch(head2_rough_kernel<NC>, dim3((unsigned) g), dim3(kH2Threads), smem, s, (const uint4*) w, (const H2Block*) x, y,
                n_out, bias, (uint32_t*) counts);
}

}  // namespace

bool head2_supported(int type, int n_in, int n_out, const void* w) noexcept {
    return type == 14 && n_in == 2048 && n_out >= 32 && n_out % 32 == 0 && ((uintptr_t) w & 15) == 0;
}

size_t head2_count_bytes() { return (size_t) (kHead2MaxCols * kH2Bins + 4) * 4; }

void head2_layout(const void* src, void* dst, int n_out, void* stream) {
    check(cudaFuncSetAttribute(head2_layout_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kH2Tile), "shared memory");
    head2_layout_kernel<<<n_out / 32, kH2Threads, kH2Tile, (cudaStream_t) stream>>>((const uint4*) src, (uint4*) dst);
    check(cudaGetLastError(), "the layout");
}

void head2_logits(const void* w, const void* x, float* y, int n_out, int n_tok, const float* bias, int want, void* counts,
                  void* stream) {
    const cudaStream_t s = (cudaStream_t) stream;
    switch (n_tok) {
        case 1: rough<1>(w, x, y, n_out, bias, counts, s); break;
        case 2: rough<2>(w, x, y, n_out, bias, counts, s); break;
        case 3: rough<3>(w, x, y, n_out, bias, counts, s); break;
        case 4: rough<4>(w, x, y, n_out, bias, counts, s); break;
        case 5: rough<5>(w, x, y, n_out, bias, counts, s); break;
        case 6: rough<6>(w, x, y, n_out, bias, counts, s); break;
        case 7: rough<7>(w, x, y, n_out, bias, counts, s); break;
        case 8: rough<8>(w, x, y, n_out, bias, counts, s); break;
        default: std::fprintf(stderr, "mantissa head2: %d tokens\n", n_tok); std::abort();
    }
    const int g = grid(head2_exact_kernel, 0, n_out / 32);
    pdl::launch(head2_exact_kernel, dim3((unsigned) g), dim3(kH2Threads), 0, s, (const uint4*) w, (const H2Block*) x, y, n_out,
                n_tok, bias, std::min(want, n_out), (uint32_t*) counts);
    check(cudaPeekAtLastError(), "launch");
}

void head2_check(const float* y, const float* exact, int n_out, int n_tok, const float* bias, unsigned long long* out,
                 void* stream) {
    pdl::launch(head2_check_kernel, dim3((unsigned) n_tok), dim3(1024), 0, (cudaStream_t) stream, y, exact, n_out, bias, out);
}

}  // namespace strata::kernels
