// tools/experts_link_bench.cu - how fast the GPU gets experts from pinned RAM: copied (DMA) or read by a kernel straight
// through the link, alone and beside work of its own in the same CUDA graph.  Says whether the experts missing from the
// VRAM are worth sharing between the CPU and the GPU, and how much RAM the system lets a program pin.
//
//     nvcc -O3 -std=c++20 -arch=native tools/experts_link_bench.cu -o experts_link_bench && ./experts_link_bench [GiB, 12]
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#if defined(_WIN32)
#define NOMINMAX
#include <windows.h>
static double free_gb() { MEMORYSTATUSEX m; m.dwLength = sizeof m; GlobalMemoryStatusEx(&m); return m.ullAvailPhys / 1e9; }
#else
#include <unistd.h>
static double free_gb() { return (double) sysconf(_SC_AVPHYS_PAGES) * sysconf(_SC_PAGESIZE) / 1e9; }
#endif
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); std::exit(1); } } while (0)
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

constexpr size_t EXP = 1441792;   // an expert, 1.375 MiB
constexpr int NP = 16;
struct Pick { const uint4* p[NP]; };

// reads n experts, and writes them to VRAM where to isn't nullptr: 16 bytes a thread, 512 in a row a warp
__global__ void k_read(const Pick* pk, int n, uint4* to, unsigned* out) {
    const size_t W = EXP / 16, w = (size_t) blockIdx.x * blockDim.x + threadIdx.x, step = (size_t) gridDim.x * blockDim.x;
    unsigned a = 0;
    for (size_t i = w; i < W * n; i += step) {
        const int e = (int) (i / W);
        const uint4 v = pk->p[e][i - e * W];
        if (to) to[i] = v;
        a ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (a == 0x12345678u) *out = a;
}
// work in VRAM alone: reads len words of 16 bytes
__global__ void k_vram(const uint4* p, size_t len, unsigned* out) {
    unsigned a = 0;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < len; i += (size_t) gridDim.x * blockDim.x) {
        const uint4 v = p[i];
        a ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (a == 0x12345678u) *out = a;
}

int main(int argc, char** argv) {
    const double want = argc > 1 ? std::atof(argv[1]) : 12.0;
    cudaDeviceProp pr;
    CK(cudaGetDeviceProperties(&pr, 0));
    std::printf("%s, %d SM, %.1f GB of RAM free\n", pr.name, pr.multiProcessorCount, free_gb());
    // 1. how much RAM can be pinned (1 GiB at a time, leaving 5 GB free)
    std::vector<unsigned char*> pin;
    double t = now();
    while (pin.size() < want && free_gb() > 6.0) {
        void* p = nullptr;
        if (cudaHostAlloc(&p, (size_t) 1 << 30, cudaHostAllocMapped) != cudaSuccess) { (void) cudaGetLastError(); std::printf("refused at %zu GiB\n", pin.size()); break; }
        std::memset(p, (int) pin.size() + 1, (size_t) 1 << 30);
        pin.push_back((unsigned char*) p);
    }
    std::printf("%zu GiB pinned in %.1f s, %.1f GB of RAM free\n", pin.size(), now() - t, free_gb());
    if (pin.size() < 2) return 1;
    unsigned rng = 1;
    const auto rnd = [&] { rng = rng * 1664525u + 1013904223u; return rng >> 8; };
    const auto some = [&] { return pin[rnd() % pin.size()] + (size_t) (rnd() % (((size_t) 1 << 30) / EXP)) * EXP; };

    cudaStream_t s, s2;
    CK(cudaStreamCreate(&s));
    CK(cudaStreamCreate(&s2));
    unsigned char* vr;
    const size_t VR = (size_t) 512 << 20;
    CK(cudaMalloc(&vr, VR));
    CK(cudaMemset(vr, 7, VR));
    unsigned* out;
    CK(cudaMalloc(&out, 64));
    Pick *h, *d;
    CK(cudaHostAlloc((void**) &h, sizeof(Pick), cudaHostAllocMapped));
    CK(cudaMalloc(&d, sizeof(Pick)));
    const auto picks = [&] { for (int i = 0; i < NP; ++i) h->p[i] = (const uint4*) some(); CK(cudaMemcpy(d, h, sizeof(Pick), cudaMemcpyHostToDevice)); };
    const auto med = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2] * 1e6; };
    const int REP = 60;
    // 2. copies
    for (int n : {1, 2, 4, 8}) {
        std::vector<double> v;
        for (int r = 0; r < REP; ++r) {
            picks();
            const double t0 = now();
            for (int i = 0; i < n; ++i) CK(cudaMemcpyAsync(vr + i * EXP, h->p[i], EXP, cudaMemcpyHostToDevice, s));
            CK(cudaStreamSynchronize(s));
            v.push_back(now() - t0);
        }
        std::printf("copy (DMA)              %d experts: %6.0f us, %5.1f GB/s\n", n, med(v), n * EXP / med(v) / 1e3);
    }
    // 3. a kernel that reads the RAM, writing to VRAM or not
    for (int wr = 0; wr < 2; ++wr)
        for (int blocks : {8, 32, 128, 512})
            for (int n : {1, 2, 4, 8}) {
                std::vector<double> v;
                for (int r = 0; r < REP; ++r) {
                    picks();
                    const double t0 = now();
                    k_read<<<blocks, 256, 0, s>>>(d, n, wr ? (uint4*) vr : nullptr, out);
                    CK(cudaStreamSynchronize(s));
                    v.push_back(now() - t0);
                }
                std::printf("kernel %s %3d blocks, %d experts: %6.0f us, %5.1f GB/s\n", wr ? "copies" : "reads ", blocks, n, med(v), n * EXP / med(v) / 1e3);
            }
    // 4. in a graph: the VRAM's work alone, the read alone, one after the other, on two branches
    const size_t LEN = (size_t) (16u << 20) / 16;   // 16 MB a kernel, some 50 us
    const auto vram = [&](cudaStream_t q) { for (int i = 0; i < 6; ++i) k_vram<<<256, 256, 0, q>>>((const uint4*) (vr + ((size_t) (64 + 16 * i) << 20)), LEN, out + 1); };
    for (int blocks : {8, 32}) {
        const auto link = [&](cudaStream_t q) { k_read<<<blocks, 256, 0, q>>>(d, 3, (uint4*) vr, out); };
        for (int kind = 0; kind < 4; ++kind) {
            cudaEvent_t a, b;
            CK(cudaEventCreate(&a));
            CK(cudaEventCreate(&b));
            cudaGraph_t g;
            cudaGraphExec_t ge;
            CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
            k_vram<<<1, 256, 0, s>>>((const uint4*) vr, 256, out + 2);
            if (kind == 0) vram(s);
            if (kind == 1) link(s);
            if (kind == 2) { link(s); vram(s); }
            if (kind == 3) {
                CK(cudaEventRecord(a, s));
                CK(cudaStreamWaitEvent(s2, a, 0));
                link(s2);
                CK(cudaEventRecord(b, s2));
                vram(s);
                CK(cudaStreamWaitEvent(s, b, 0));
            }
            k_vram<<<1, 256, 0, s>>>((const uint4*) vr, 256, out + 2);
            CK(cudaStreamEndCapture(s, &g));
            CK(cudaGraphInstantiate(&ge, g, 0));
            std::vector<double> v;
            for (int r = 0; r < REP; ++r) {
                picks();
                const double t0 = now();
                CK(cudaGraphLaunch(ge, s));
                CK(cudaStreamSynchronize(s));
                v.push_back(now() - t0);
            }
            static const char* what[] = {"VRAM alone (96 MB)", "3 experts read alone", "one after the other", "on two branches"};
            std::printf("graph, read by %d blocks, %-22s %6.0f us\n", blocks, what[kind], med(v));
        }
    }
    // 5. the DMA copy on another stream while the VRAM's work runs
    {
        std::vector<double> v, w;
        for (int r = 0; r < REP; ++r) {
            picks();
            double t0 = now();
            vram(s);
            for (int i = 0; i < 3; ++i) CK(cudaMemcpyAsync(vr + i * EXP, h->p[i], EXP, cudaMemcpyHostToDevice, s2));
            CK(cudaStreamSynchronize(s2));
            w.push_back(now() - t0);
            CK(cudaStreamSynchronize(s));
            v.push_back(now() - t0);
        }
        std::printf("VRAM's work beside a DMA copy of 3 experts: copied at %.0f us, all done at %.0f us\n", med(w), med(v));
    }
    for (auto* p : pin) CK(cudaFreeHost(p));
    return 0;
}
