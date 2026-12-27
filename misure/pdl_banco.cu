// pdl_banco.cu - may a kernel let the next one in before its own griddepcontrol.wait?  A chain of kernels that each read what
// the one before wrote and what the one before that wrote, in a captured graph, against the same chain launched the ordinary way.
//     pdl_banco [--reps 200]
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

#define CK(x) do { const cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e_)); \
    std::exit(1); } } while (0)

constexpr int N = 1 << 18, Z = 256, T = 256, STEPS = 96;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define LET_IN() asm volatile("griddepcontrol.launch_dependents;" ::: "memory")
#define WAIT() asm volatile("griddepcontrol.wait;" ::: "memory")
#else
#define LET_IN() do {} while (0)
#define WAIT() do {} while (0)
#endif

// FIRST: lets the next kernel in before its wait.  WEIGHTS: reads w before the wait.
template <bool FIRST, bool WEIGHTS>
__global__ void big_kernel(const uint32_t* w, const uint32_t* x, const uint32_t* z, uint32_t* y, int step) {
    const int i = (int) (blockIdx.x * T + threadIdx.x);
    uint32_t ww = 0;
    if (WEIGHTS) ww = w[i];
    if (FIRST) { LET_IN(); WAIT(); } else { WAIT(); LET_IN(); }
    if (!WEIGHTS) ww = w[i];
    uint32_t v = x[(i * 40503 + step * 7919) & (N - 1)] * 3u + z[(i + step) & (Z - 1)] + ww;
    for (int k = 0; k < (step % 5) * 40; ++k) v = v * 1664525u + 1013904223u;   // (some last longer than others)
    y[i] = v;
}

template <bool FIRST>
__global__ void small_kernel(const uint32_t* y, uint32_t* z, int step) {
    if (FIRST) { LET_IN(); WAIT(); } else { WAIT(); LET_IN(); }
    const int t = (int) threadIdx.x;
    z[t] = z[t] * 5u + y[(t * 997 + step * 131) & (N - 1)];
}

template <class... P, class... A>
void launch(bool pdl, void (*k)(P...), int grid, cudaStream_t s, A... a) {
    if (!pdl) { k<<<grid, T, 0, s>>>(a...); return; }
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t c{};
    c.gridDim = grid;
    c.blockDim = T;
    c.stream = s;
    c.attrs = at;
    c.numAttrs = 1;
    CK(cudaLaunchKernelEx(&c, k, a...));
}

template <bool FIRST, bool WEIGHTS>
void chain(bool pdl, const uint32_t* w, uint32_t* a, uint32_t* b, uint32_t* z, cudaStream_t s) {
    for (int k = 0; k < STEPS; ++k) {   // a big one, then none to two small ones
        launch(pdl, big_kernel<FIRST, WEIGHTS>, N / T, s, w, (const uint32_t*) a, (const uint32_t*) z, b, k);
        for (int j = 0; j < k % 3; ++j) launch(pdl, small_kernel<FIRST>, 1, s, (const uint32_t*) b, z, k + j);
        uint32_t* t = a; a = b; b = t;
    }
}

struct Buffers {
    uint32_t *w, *a, *b, *z;
    cudaStream_t s;
    void reset() {
        CK(cudaMemcpyAsync(a, w, N * 4, cudaMemcpyDeviceToDevice, s));
        CK(cudaMemsetAsync(b, 0, N * 4, s));
        CK(cudaMemsetAsync(z, 1, Z * 4, s));
    }
    std::vector<uint32_t> read() {
        std::vector<uint32_t> v((size_t) N + Z);
        CK(cudaMemcpyAsync(v.data(), a, N * 4, cudaMemcpyDeviceToHost, s));
        CK(cudaMemcpyAsync(v.data() + N, z, Z * 4, cudaMemcpyDeviceToHost, s));
        CK(cudaStreamSynchronize(s));
        return v;
    }
};

template <bool FIRST, bool WEIGHTS>
void trial(const char* name, Buffers& m, const std::vector<uint32_t>& want, int reps) {
    cudaGraph_t g;
    cudaGraphExec_t x;
    CK(cudaStreamBeginCapture(m.s, cudaStreamCaptureModeGlobal));
    chain<FIRST, WEIGHTS>(true, m.w, m.a, m.b, m.z, m.s);
    CK(cudaStreamEndCapture(m.s, &g));
    CK(cudaGraphInstantiate(&x, g, 0));
    int wrong[2] = {0, 0};
    long long values = 0;
    for (int graph = 0; graph < 2; ++graph)
        for (int r = 0; r < reps; ++r) {
            m.reset();
            if (graph) CK(cudaGraphLaunch(x, m.s));
            else chain<FIRST, WEIGHTS>(true, m.w, m.a, m.b, m.z, m.s);
            const std::vector<uint32_t> got = m.read();
            long long d = 0;
            for (size_t i = 0; i < got.size(); ++i) d += got[i] != want[i];
            wrong[graph] += d != 0;
            values += d;
        }
    std::printf("%-52s stream: %d of %d chains wrong, graph: %d of %d (%lld values)\n", name, wrong[0], reps, wrong[1], reps, values);
    CK(cudaGraphExecDestroy(x));
    CK(cudaGraphDestroy(g));
}

}  // namespace

int main(int argc, char** argv) {
    int reps = 200;
    for (int i = 1; i + 1 < argc; ++i)
        if (!std::strcmp(argv[i], "--reps")) reps = std::atoi(argv[i + 1]);
    Buffers m;
    CK(cudaStreamCreate(&m.s));
    CK(cudaMalloc((void**) &m.w, N * 4));
    CK(cudaMalloc((void**) &m.a, N * 4));
    CK(cudaMalloc((void**) &m.b, N * 4));
    CK(cudaMalloc((void**) &m.z, Z * 4));
    std::vector<uint32_t> w((size_t) N);
    for (int i = 0; i < N; ++i) w[(size_t) i] = (uint32_t) i * 2654435761u + 12345u;
    CK(cudaMemcpy(m.w, w.data(), N * 4, cudaMemcpyHostToDevice));
    m.reset();
    chain<false, false>(false, m.w, m.a, m.b, m.z, m.s);
    const std::vector<uint32_t> want = m.read();
    static_assert(STEPS % 2 == 0, "the chain ends in a");
    trial<false, false>("wait, then the next one in (today's)", m, want, reps);
    trial<false, true>("weights, wait, then the next one in", m, want, reps);
    trial<true, false>("the next one in, then wait", m, want, reps);
    trial<true, true>("weights, the next one in, then wait", m, want, reps);
    return 0;
}
