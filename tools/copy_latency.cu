// How long a copy the host asks for takes to be seen by a kernel that is already running, by the way it is asked for.
//     nvcc -O2 -std=c++20 -arch=sm_120 tools/copy_latency.cu -o copy_latency
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <thread>
#include <vector>

#define CK(x) do { const cudaError_t e = (x); if (e != cudaSuccess) { std::printf("%s: %s\n", #x, cudaGetErrorString(e)); std::exit(1); } } while (0)
using clk = std::chrono::steady_clock;

struct Mail { alignas(64) uint32_t up; alignas(64) uint32_t seen; };
// up once it runs; seen = 1 when *word is want, 2 after `clocks`
__global__ void k_wait(const uint32_t* word, uint32_t want, long long clocks, Mail* mail) {
    if (threadIdx.x != 0) return;
    __threadfence_system();
    *(volatile uint32_t*) &mail->up = 1u;
    __threadfence_system();
    const long long t0 = clock64();
    uint32_t r = 1;
    while (*(const volatile uint32_t*) word != want)
        if (clock64() - t0 > clocks) { r = 2; break; }
    *(volatile uint32_t*) &mail->seen = r;
    __threadfence_system();
}
__global__ void k_work(float* x, int n) { for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256) x[i] = x[i] * 0.5f + 1.0f; }

int main() {
    constexpr size_t MB4 = 4 << 20;
    uint8_t *host, *dev;
    float* w;
    Mail *mail, *mail_d;
    CK(cudaHostAlloc(&host, 2 * MB4, 0));
    CK(cudaMalloc(&dev, 2 * MB4));
    CK(cudaMalloc(&w, MB4));
    CK(cudaHostAlloc(&mail, sizeof(Mail), cudaHostAllocMapped));
    CK(cudaHostGetDevicePointer((void**) &mail_d, mail, 0));
    cudaStream_t s, cp, hi;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    CK(cudaStreamCreateWithFlags(&cp, cudaStreamNonBlocking));
    CK(cudaStreamCreateWithPriority(&hi, cudaStreamNonBlocking, -5));
    cudaEvent_t ev;
    CK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
    uint32_t tag = 1;
    const char* const ways[] = {"4 MB + a 4 B tag, event query", "4 MB, its last word", "4 MB + a 4 B tag by memcpy2D", "4 MB + 128 KB, its last word",
                                "4 MB, its last word, stream query", "4 MB, its last word, no query", "4 B alone", "128 KB alone",
                                "4 MB + a 4 B tag, high priority", "4 MB, its last word, high priority", "4 MB, its last word, same thread"};
    for (int graph = 0; graph < 3; ++graph)
        for (int way = 0; way < (int) (sizeof ways / sizeof *ways); ++way) {
            std::vector<double> us;
            int lost = 0;
            double after = 0;
            for (int rep = 0; rep < 12; ++rep) {
                ++tag;
                const bool word_in = way == 1 || way == 4 || way == 5 || way == 9 || way == 10;
                uint32_t* const src_tag = (uint32_t*) (host + MB4 + 131072 - 4);   // (a tag's own copy: the end of 128 KB)
                *src_tag = tag;
                *(uint32_t*) (host + MB4 - 4) = tag;
                const uint32_t* word = (const uint32_t*) (word_in ? dev + MB4 - 4 : dev + MB4 + 131072 - 4);
                mail->up = mail->seen = 0;
                const auto body = [&] {   // 0: a kernel, 1: a graph of it, 2: a graph of it among 200 others
                    for (int i = 0; graph == 2 && i < 100; ++i) k_work<<<64, 256, 0, s>>>(w, 1 << 18);
                    k_wait<<<1, 32, 0, s>>>(word, tag, 50000000ll, mail_d);
                    for (int i = 0; graph == 2 && i < 100; ++i) k_work<<<64, 256, 0, s>>>(w, 1 << 18);
                };
                cudaGraph_t g = nullptr;
                cudaGraphExec_t ex = nullptr;
                if (graph) {
                    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
                    body();
                    CK(cudaStreamEndCapture(s, &g));
                    CK(cudaGraphInstantiate(&ex, g, 0));
                }
                const auto word_of = [](uint32_t& x) { return std::atomic_ref<uint32_t>(x).load(std::memory_order_acquire); };
                double got = -1;
                const auto ask = [&] {
                    while (!word_of(mail->up)) {}
                    const cudaStream_t c = way == 8 || way == 9 ? hi : cp;
                    const auto t0 = clk::now();
                    if (way != 6 && way != 7) CK(cudaMemcpyAsync(dev, host, MB4, cudaMemcpyHostToDevice, c));
                    if (way == 0 || way == 6 || way == 8) CK(cudaMemcpyAsync((void*) word, src_tag, 4, cudaMemcpyHostToDevice, c));
                    if (way == 2) CK(cudaMemcpy2DAsync((void*) word, 256, src_tag, 256, 4, 1, cudaMemcpyHostToDevice, c));
                    if (way == 3 || way == 7) CK(cudaMemcpyAsync(dev + MB4, host + MB4, 131072, cudaMemcpyHostToDevice, c));
                    if (way != 4 && way != 5) CK(cudaEventRecord(ev, c));
                    uint32_t seen;
                    while (!(seen = word_of(mail->seen))) {
                        if (way == 4) (void) cudaStreamQuery(c);
                        else if (way != 5) (void) cudaEventQuery(ev);
                    }
                    const double t = std::chrono::duration<double, std::micro>(clk::now() - t0).count();
                    if (seen == 1) got = t;
                };
                const auto go = [&] { if (graph) CK(cudaGraphLaunch(ex, s)); else body(); (void) cudaStreamQuery(s); };
                if (way == 10) {
                    go();
                    ask();
                    CK(cudaStreamSynchronize(s));
                } else {
                    std::thread th([&] { CK(cudaSetDevice(0)); ask(); });
                    go();
                    CK(cudaStreamSynchronize(s));
                    th.join();
                }
                const auto t1 = clk::now();
                CK(cudaDeviceSynchronize());
                after += std::chrono::duration<double, std::micro>(clk::now() - t1).count();
                if (graph) { CK(cudaGraphExecDestroy(ex)); CK(cudaGraphDestroy(g)); }
                if (got >= 0) us.push_back(got); else ++lost;
            }
            double sum = 0, least = 1e30;
            for (double u : us) { sum += u; least = u < least ? u : least; }
            std::printf("%-14s %-36s seen %2d of 12, us %7.0f mean %7.0f least; the device idle %5.0f us later\n",
                        graph == 0 ? "a kernel" : graph == 1 ? "a graph" : "a long graph", ways[way], 12 - lost,
                        us.empty() ? -1.0 : sum / us.size(), us.empty() ? -1.0 : least, after / 12);
            std::fflush(stdout);
        }
}
