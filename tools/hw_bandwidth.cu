// tools/hw_bandwidth.cu - what this PC's hardware allows a mixture-of-experts decode: the GPU's memory bandwidth (a
// device-to-device copy), PCIe host-to-device from pinned memory (how the experts missing from VRAM are copied) and the
// RAM's bandwidth with every CPU thread copying (how the CPU reads the experts it computes).  .github/gpu-job.sh's
// part pctune prints it beside the decode speed: a speed far under what these allow is Mantissa's to find, not the PC's.
//
//     nvcc -O2 -std=c++17 tools/hw_bandwidth.cu -o hw_bandwidth -lpthread && ./hw_bandwidth
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e_)); return 1; } } while (0)

static double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main() {
    const size_t gpu_bytes = (size_t) 512 << 20, h2d_bytes = (size_t) 512 << 20, ram_bytes = (size_t) 1024 << 20;
    cudaDeviceProp p{};
    CK(cudaGetDeviceProperties(&p, 0));
    size_t free_b = 0, total_b = 0;
    CK(cudaMemGetInfo(&free_b, &total_b));
    std::printf("gpu: %s, sm_%d%d, %.1f GiB (%.1f free)\n", p.name, p.major, p.minor, total_b / 1073741824.0,
                free_b / 1073741824.0);

    // the GPU's memory: a copy reads and writes every byte
    void *a = nullptr, *b = nullptr;
    CK(cudaMalloc(&a, gpu_bytes));
    CK(cudaMalloc(&b, gpu_bytes));
    CK(cudaMemset(a, 1, gpu_bytes));
    CK(cudaMemcpy(b, a, gpu_bytes, cudaMemcpyDeviceToDevice));
    CK(cudaDeviceSynchronize());
    double best = 1e9;
    for (int i = 0; i < 10; ++i) {
        const double t0 = now();
        CK(cudaMemcpy(b, a, gpu_bytes, cudaMemcpyDeviceToDevice));
        CK(cudaDeviceSynchronize());
        best = std::min(best, now() - t0);
    }
    std::printf("gpu_mem_gbs: %.0f\n", 2.0 * gpu_bytes / best / 1e9);
    CK(cudaFree(b));

    // PCIe, host to device, from pinned memory
    void* h = nullptr;
    CK(cudaMallocHost(&h, h2d_bytes));
    std::memset(h, 1, h2d_bytes);
    CK(cudaMemcpy(a, h, h2d_bytes, cudaMemcpyHostToDevice));
    best = 1e9;
    for (int i = 0; i < 8; ++i) {
        const double t0 = now();
        CK(cudaMemcpy(a, h, h2d_bytes, cudaMemcpyHostToDevice));
        best = std::min(best, now() - t0);
    }
    std::printf("pcie_h2d_gbs: %.1f\n", h2d_bytes / best / 1e9);
    CK(cudaFreeHost(h));
    CK(cudaFree(a));

    // the RAM, every thread copying its own part (read + write)
    const int nt = std::max(1u, std::thread::hardware_concurrency());
    std::vector<char> src(ram_bytes, 1), dst(ram_bytes, 0);
    best = 1e9;
    for (int i = 0; i < 6; ++i) {
        const double t0 = now();
        std::vector<std::thread> th;
        const size_t part = ram_bytes / nt;
        for (int t = 0; t < nt; ++t)
            th.emplace_back([&, t] { std::memcpy(dst.data() + t * part, src.data() + t * part, part); });
        for (auto& x : th) x.join();
        best = std::min(best, now() - t0);
    }
    std::printf("ram_gbs: %.0f (%d threads)\n", 2.0 * ram_bytes / best / 1e9, nt);
    return 0;
}
