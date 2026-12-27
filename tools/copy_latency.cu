// How long two experts take from the host's memory to the card while a graph runs, by the way they are copied and with
// other threads reading memory or not.
//     nvcc -O2 -std=c++20 -arch=sm_120 tools/copy_latency.cu -o copy_latency
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <immintrin.h>
#include <thread>
#include <vector>

#define CK(x) do { const cudaError_t e = (x); if (e != cudaSuccess) { std::printf("%s: %s\n", #x, cudaGetErrorString(e)); std::exit(1); } } while (0)
using clk = std::chrono::steady_clock;

struct Mail { alignas(64) uint32_t up; alignas(64) uint32_t seen; };
__global__ void k_up(Mail* mail) { *(volatile uint32_t*) &mail->up = 1u; __threadfence_system(); }
// seen = 1 when every one of the n words is want, 2 after `clocks`
__global__ void k_wait(const uint32_t* word, int n, uint32_t want, long long clocks, Mail* mail) {
    if (threadIdx.x != 0) return;
    const long long t0 = clock64();
    uint32_t r = 1;
    for (int i = 0; i < n; ++i)
        while (((const volatile uint32_t*) word)[i] != want)
            if (clock64() - t0 > clocks) { r = 2; break; }
    *(volatile uint32_t*) &mail->seen = r;
    __threadfence_system();
}
__global__ void k_read(uint4* dst, const uint4* src, uint32_t n) {
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) dst[i] = src[i];
}
__global__ void k_done(uint32_t* word, uint32_t v) { if (threadIdx.x == 0) *word = v; }

int main(int argc, char** argv) {
    constexpr size_t GU = 2560 << 10, DN = 1280 << 10, EX = GU + DN, NE = 512;
    uint8_t *host, *dev;
    uint32_t *got, *tags;
    Mail *mail, *mail_d;
    CK(cudaHostAlloc(&host, NE * EX, 0));
    for (size_t i = 0; i < NE * EX; i += 64) host[i] = (uint8_t) i;
    CK(cudaMalloc(&dev, 8 * EX));
    CK(cudaMalloc(&got, 64));
    CK(cudaHostAlloc(&tags, 64, 0));
    CK(cudaHostAlloc(&mail, sizeof(Mail), cudaHostAllocMapped));
    CK(cudaHostGetDevicePointer((void**) &mail_d, mail, 0));
    cudaStream_t s, cp, cp2;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    CK(cudaStreamCreateWithFlags(&cp, cudaStreamNonBlocking));
    CK(cudaStreamCreateWithFlags(&cp2, cudaStreamNonBlocking));
    cudaEvent_t ev;
    CK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
    const char* const ways[] = {"gate-up, down, tag for each", "gate-up, down for each, one tag", "one copy for each, one tag", "one copy, one tag",
                                "one copy for each, a stream each, tags", "a kernel, 36 blocks", "a kernel, 144 blocks"};
    const int threads = argc > 1 ? std::atoi(argv[1]) : 8;
    uint32_t tag = 1;
    size_t at = 0;
    for (int load = 0; load < 2; ++load) {
        std::atomic<bool> stop{false};
        std::atomic<long long> read{0};
        std::vector<std::thread> th;
        for (int i = 0; load && i < threads; ++i)
            th.emplace_back([&, i] {
                const size_t n = NE * EX / threads;
                __m256i a = _mm256_setzero_si256();
                while (!stop)
                    for (size_t o = i * n; o + 4096 <= (i + 1) * n && !stop; o += 4096) {
                        for (size_t k = 0; k < 4096; k += 32) a = _mm256_xor_si256(a, _mm256_load_si256((const __m256i*) (host + o + k)));
                        read += 4096;
                    }
                volatile int sink = _mm256_extract_epi32(a, 0);
                (void) sink;
            });
        for (int n = 1; n <= 4; n += n == 1 ? 1 : 2)
            for (int way = 0; way < (int) (sizeof ways / sizeof *ways); ++way) {
                std::vector<double> us;
                const auto r0 = read.load();
                const auto w0 = clk::now();
                for (int rep = 0; rep < 60; ++rep) {
                    ++tag;
                    mail->up = mail->seen = 0;
                    at = (at + 37) % (NE - 8);
                    const uint8_t* src = host + at * EX;
                    const bool kern = way >= 5;
                    const int words = way == 0 || way == 4 ? n : 1;
                    const auto word_of = [](uint32_t& x) { return std::atomic_ref<uint32_t>(x).load(std::memory_order_acquire); };
                    cudaGraph_t g;
                    cudaGraphExec_t ex;
                    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
                    k_up<<<1, 1, 0, s>>>(mail_d);
                    if (kern) {
                        k_read<<<way == 5 ? 36 : 144, 256, 0, s>>>((uint4*) dev, (const uint4*) src, (uint32_t) (n * EX / 16));
                        k_done<<<1, 1, 0, s>>>(got, tag);
                    }
                    k_wait<<<1, 32, 0, s>>>(got, words, tag, 50000000ll, mail_d);
                    CK(cudaStreamEndCapture(s, &g));
                    CK(cudaGraphInstantiate(&ex, g, 0));
                    CK(cudaGraphLaunch(ex, s));
                    (void) cudaStreamQuery(s);
                    while (!word_of(mail->up)) {}
                    const auto t0 = clk::now();
                    for (int i = 0; i < 4; ++i) tags[i] = tag;
                    if (!kern) {
                        for (int i = 0; i < n; ++i) {
                            const cudaStream_t c = way == 4 && (i & 1) ? cp2 : cp;
                            if (way <= 1) {
                                CK(cudaMemcpyAsync(dev + i * EX, src + i * EX, GU, cudaMemcpyHostToDevice, c));
                                CK(cudaMemcpyAsync(dev + i * EX + GU, src + i * EX + GU, DN, cudaMemcpyHostToDevice, c));
                            } else if (way != 3) {
                                CK(cudaMemcpyAsync(dev + i * EX, src + i * EX, EX, cudaMemcpyHostToDevice, c));
                            } else if (i == 0) {
                                CK(cudaMemcpyAsync(dev, src, n * EX, cudaMemcpyHostToDevice, c));
                            }
                            if (way == 0 || way == 4 || i == n - 1)
                                CK(cudaMemcpyAsync(got + (words == 1 ? 0 : i), tags + i, 4, cudaMemcpyHostToDevice, c));
                        }
                        CK(cudaEventRecord(ev, cp));
                    }
                    uint32_t seen;
                    while (!(seen = word_of(mail->seen))) if (!kern) (void) cudaEventQuery(ev);
                    if (seen == 1) us.push_back(std::chrono::duration<double, std::micro>(clk::now() - t0).count());
                    CK(cudaDeviceSynchronize());
                    CK(cudaGraphExecDestroy(ex));
                    CK(cudaGraphDestroy(g));
                }
                const double gb = (double) (read.load() - r0) / std::chrono::duration<double>(clk::now() - w0).count() / 1e9;
                std::sort(us.begin(), us.end());
                const double med = us.empty() ? -1 : us[us.size() / 2];
                std::printf("%s, %d experts  %-40s %5.0f us median, %5.0f at best: %4.1f GB/s; the threads %4.1f GB/s\n",
                            load ? "memory busy" : "memory idle", n, ways[way], med, us.empty() ? -1 : us[0], n * EX / med / 1e3, gb);
                std::fflush(stdout);
            }
        stop = true;
        for (auto& t : th) t.join();
    }
}
