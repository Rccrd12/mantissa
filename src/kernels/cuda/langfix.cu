// src/kernels/cuda/langfix.cu - see include/strata/kernels/langfix.hpp.
//
// Adapted from yi-sudo's Basalt port of qwen4-langfix (https://github.com/yi-sudo/qwen4-langfix-basalt,
// src/models/qwen4exp/kernels/langfix.cu), Copyright 2026 yi-sudo, licensed under the Apache License 2.0
// (third_party/licenses/qwen4-langfix-APACHE-2.0.txt).  Changes: Mantissa's names, the reader shared with the host
// reference (langfix.hpp), MANTISSA_LANGFIX in place of BASALT_LANGFIX, no debug counts.
#include "strata/kernels/langfix.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <cstdlib>
#include <mutex>

namespace strata::kernels {
namespace {

constexpr int kMaxLang = kLangfixMaxLang;
constexpr int kProbeThreads = 256;  // 8 warps, each a language at a time
constexpr int kApplyThreads = 256;  // one token row of A per thread
constexpr int kRowsPerBlock = 8;    // the scored rows one apply block corrects

struct HostState {
    bool tried = false, ok = false;
    std::string err;
    LangfixTables t;
};
HostState g_host;
std::mutex g_mu;

constexpr int kDevices = 64;
struct DevTables {
    float *D = nullptr, *b = nullptr, *A = nullptr;
};
DevTables g_dev[kDevices];

int cur_device() {
    int d = 0;
    if (cudaGetDevice(&d) != cudaSuccess || d < 0 || d >= kDevices) d = 0;
    return d;
}

const char* env_path() {
    const char* p = std::getenv("MANTISSA_LANGFIX");
    return (p != nullptr && *p != 0) ? p : nullptr;
}

bool load_host(std::string& err) {
    if (g_host.tried) { err = g_host.err; return g_host.ok; }
    g_host.tried = true;
    const char* path = env_path();
    if (path == nullptr) { g_host.err = err = "langfix: MANTISSA_LANGFIX is not set"; return false; }
    if (!langfix_read(path, g_host.t, g_host.err)) { err = g_host.err; return false; }
    const LangfixTables& t = g_host.t;
    std::string langs;
    for (const std::string& n : t.names) langs += (langs.empty() ? "" : " ") + n;
    if (t.gated())
        std::fprintf(stderr, "mantissa langfix: loaded %s: %d languages (%s), n_embd %d, vocab %d, beta %.3f, gate %.3f..%.3f "
                             "rho %.3f\n", path, t.K, langs.c_str(), t.N, t.V, (double) t.beta, (double) t.gate_t0,
                     (double) t.gate_t1, (double) t.gate_rho);
    else
        std::fprintf(stderr, "mantissa langfix: loaded %s: %d languages (%s), n_embd %d, vocab %d, beta %.3f\n", path, t.K,
                     langs.c_str(), t.N, t.V, (double) t.beta);
    g_host.ok = true;
    return true;
}

// one block per row: z = D . h + b over K languages (a warp per language), then the softmax by one thread.  Row t of
// the scratch holds g * p in [0, kMaxLang) and, in [kMaxLang, 2 kMaxLang), 1 - g for the plausible languages (p_k >=
// min(rho, max p)) and 0 for the rest.  Without the gate (t1 <= t0) g is 1, so the second half is all 0.
__global__ void langfix_probe(const float* __restrict__ h, const float* __restrict__ D, const float* __restrict__ b,
                              float* __restrict__ p, int K, int N, float gate_t0, float gate_t1, float gate_rho) {
    __shared__ float z[kMaxLang];
    const int t = blockIdx.x;
    const float* x = h + (int64_t) t * N;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int k = warp; k < K; k += kProbeThreads / 32) {
        const float* d = D + (int64_t) k * N;
        float s = 0.0f;
        for (int i = lane; i < N; i += 32) s = fmaf(d[i], x[i], s);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (lane == 0) z[k] = s + b[k];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = z[0];
        for (int k = 1; k < K; ++k) m = fmaxf(m, z[k]);
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) { z[k] = expf(z[k] - m); sum += z[k]; }
        const float inv = 1.0f / sum;   // also the top probability: the argmax's z is exp(0)
        const float g = gate_t1 > gate_t0 ? fminf(fmaxf((inv - gate_t0) / (gate_t1 - gate_t0), 0.0f), 1.0f) : 1.0f;
        const float cut = fminf(gate_rho, inv);
        float* row = p + (int64_t) t * 2 * kMaxLang;
        for (int k = 0; k < K; ++k) {
            const float pk = z[k] * inv;
            row[k] = g * pk;
            row[kMaxLang + k] = (g < 1.0f && pk >= cut) ? 1.0f - g : 0.0f;
        }
    }
}

// logits[t][v] += beta * (A[v] . g p[t] + (1 - g) * agreed), kRowsPerBlock rows per block.  agreed is the mildest
// A[v][k] over the plausible languages k, or 0 when no language has A[v][k] >= 0 (a script no probe language uses)
__global__ void langfix_add(const float* __restrict__ A, const float* __restrict__ p, float* __restrict__ logits, int T,
                            int K, int Vc, int64_t ld, float beta) {
    __shared__ float ps[kRowsPerBlock][kMaxLang], qs[kRowsPerBlock][kMaxLang];
    __shared__ float ws[kRowsPerBlock];
    const int t0 = blockIdx.y * kRowsPerBlock;
    const int nt = min(kRowsPerBlock, T - t0);
    for (int i = threadIdx.x; i < kRowsPerBlock * kMaxLang; i += blockDim.x) {
        const int j = i / kMaxLang, k = i % kMaxLang;
        const bool in = j < nt && k < K;
        ps[j][k] = in ? p[(int64_t) (t0 + j) * 2 * kMaxLang + k] : 0.0f;
        qs[j][k] = in ? p[(int64_t) (t0 + j) * 2 * kMaxLang + kMaxLang + k] : 0.0f;
    }
    __syncthreads();
    if (threadIdx.x < kRowsPerBlock) {   // 1 - g of the row (0 when sure, or without the gate)
        float w = 0.0f;
        for (int k = 0; k < K; ++k) w = fmaxf(w, qs[threadIdx.x][k]);
        ws[threadIdx.x] = w;
    }
    __syncthreads();
    const int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= Vc) return;
    float a[kMaxLang];
    const float* ar = A + (int64_t) v * K;
    float amax = -INFINITY;
#pragma unroll
    for (int k = 0; k < kMaxLang; ++k) {
        a[k] = k < K ? ar[k] : 0.0f;
        if (k < K) amax = fmaxf(amax, a[k]);
    }
    for (int j = 0; j < nt; ++j) {
        float c = 0.0f;
#pragma unroll
        for (int k = 0; k < kMaxLang; ++k) c = fmaf(a[k], ps[j][k], c);
        if (ws[j] > 0.0f && amax >= 0.0f) {   // unsure row, a script some language uses: the mildest candidate's penalty
            float m = -INFINITY;
#pragma unroll
            for (int k = 0; k < kMaxLang; ++k)
                if (qs[j][k] > 0.0f) m = fmaxf(m, a[k]);
            c = fmaf(ws[j], m, c);
        }
        logits[(int64_t) (t0 + j) * ld + v] += beta * c;
    }
}

}  // namespace

bool langfix_requested() {
    static const bool on = env_path() != nullptr;
    return on;
}

std::string langfix_path() {
    const char* p = env_path();
    return p ? std::string(p) : std::string();
}

bool langfix_prepare(int64_t n_embd, int64_t n_vocab, std::string& err) {
    std::lock_guard<std::mutex> lock(g_mu);
    if (!load_host(err)) return false;
    const LangfixTables& h = g_host.t;
    if ((int64_t) h.N != n_embd) {
        err = "langfix: the file's n_embd " + std::to_string(h.N) + " is not the head input's " + std::to_string(n_embd) +
              " (a file fitted for another model)";
        return false;
    }
    if ((int64_t) h.V != n_vocab)
        std::fprintf(stderr, "mantissa langfix: the file's vocabulary %d is not the head's %lld: the first %lld rows are "
                             "corrected\n", h.V, (long long) n_vocab, (long long) std::min<int64_t>(h.V, n_vocab));
    const int dev = cur_device();
    DevTables& t = g_dev[dev];
    if (t.D != nullptr) return true;
    if (cudaMalloc(&t.D, h.D.size() * 4) != cudaSuccess || cudaMalloc(&t.b, h.b.size() * 4) != cudaSuccess ||
        cudaMalloc(&t.A, h.A.size() * 4) != cudaSuccess ||
        cudaMemcpy(t.D, h.D.data(), h.D.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(t.b, h.b.data(), h.b.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(t.A, h.A.data(), h.A.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaDeviceSynchronize() != cudaSuccess) {
        cudaGetLastError();
        for (void* q : {(void*) t.D, (void*) t.b, (void*) t.A})
            if (q != nullptr) cudaFree(q);
        t = DevTables{};
        err = "langfix: no VRAM for the tables";
        return false;
    }
    std::fprintf(stderr, "mantissa langfix: tables on device %d (%.1f MiB)\n", dev,
                 (double) (h.D.size() + h.b.size() + h.A.size()) * 4.0 / 1048576.0);
    return true;
}

int64_t langfix_scratch_floats(int max_rows) { return (int64_t) (max_rows > 0 ? max_rows : 1) * 2 * kMaxLang; }

void langfix_apply(const float* h, float* logits, int T, int64_t n_embd, int64_t n_vocab, float* scratch, void* stream) {
    if (T <= 0) return;
    const DevTables& t = g_dev[cur_device()];
    const LangfixTables& host = g_host.t;
    if (t.D == nullptr || host.N != n_embd) {
        static std::atomic<bool> told{false};
        if (!told.exchange(true)) std::fprintf(stderr, "mantissa langfix: apply on a device without the tables: skipped\n");
        return;
    }
    const cudaStream_t s = (cudaStream_t) stream;
    const int Vc = (int) std::min<int64_t>(host.V, n_vocab);
    langfix_probe<<<T, kProbeThreads, 0, s>>>(h, t.D, t.b, scratch, host.K, host.N, host.gate_t0, host.gate_t1,
                                              host.gate_rho);
    const dim3 grid((unsigned) ((Vc + kApplyThreads - 1) / kApplyThreads), (unsigned) ((T + kRowsPerBlock - 1) / kRowsPerBlock));
    langfix_add<<<grid, kApplyThreads, 0, s>>>(t.A, scratch, logits, T, host.K, Vc, n_vocab, host.beta);
}

}  // namespace strata::kernels
