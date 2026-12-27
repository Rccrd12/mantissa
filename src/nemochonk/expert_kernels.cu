// expert_kernels.cu - the launches of expert_kernels.cuh (see expert_kernels.hpp).
#include "expert_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstring>
#include <stdexcept>
#include <string>

#include "expert_kernels.cuh"   // (and trunk_kernels.hpp)

namespace nemo {
namespace {

void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("experts: ") + cudaGetErrorString(e));
}
int multiprocessors() {
    static const int n = [] {
        int d = 0, v = 1;
        check(cudaGetDevice(&d));
        check(cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, d));
        return v;
    }();
    return n;
}

struct Args {
    const unsigned char* const* at;
    size_t off;
    int used, rows;
    const int8_t* q;
    const float2* s;
    int N;
    float* y;
    cudaStream_t st;
};
template <class F, int K, int R, int P, bool OWN>
void launch(const Args& a) {
    // (blocks a multiprocessor, as many as have their registers there, or 99 KB of tables: up to 80 a thread the first
    // product, 64 the second)
    constexpr int W = 8, PER = F::TAB > 4096 || !OWN ? 3 : 4;
    static_assert(F::TAB * 4 * PER <= 99 * 1024);
    k_expert_rows<F, K, R, P, W, OWN><<<dim3(PER * (multiprocessors() - trunk_spared()), a.rows), W * 32, F::TAB * 4, a.st>>>(
        a.at, a.off, a.used, a.q, a.s, trunk_iq_tables(), a.N, a.y);
    check(cudaGetLastError());
}
template <class F>
void launch(const Args& a, int K, bool own) {
    // (768 columns: 3 blocks of an IQ format or 6 of the trellis; 4096: 16 or 32, four at a time)
    if (K == 768 && !own) launch<F, 768, 4, 3, false>(a);
    else if (K == 4096 && own) launch<F, 4096, 1, F::TRELLIS ? 4 : 2, true>(a);
    else throw std::invalid_argument("experts: no kernel for the size");
}

struct Cols {
    const ExpertSet& set;
    const int8_t* q;
    const float2* s;
    const int* pick;
    int N;
    float* y;
    cudaStream_t st;
};
template <class F, int K, int R, int P>
void launch_cols(const Cols& a) {
    constexpr int W = 8, PER = 3;
    k_expert_cols<F, K, R, P, W><<<PER * (multiprocessors() - trunk_spared()), W * 32, F::TAB * 4, a.st>>>(a.set, a.q, a.s, a.pick,
                                                                                                     trunk_iq_tables(), a.N, a.y);
    check(cudaGetLastError());
}
template <class F>
void launch(const Cols& a, int K, bool) {
    if (K == 768) launch_cols<F, 768, 4, 3>(a);
    else if (K == 4096) launch_cols<F, 4096, 1, F::TRELLIS ? 4 : 2>(a);
    else throw std::invalid_argument("experts: no kernel for the size");
}
template <class A>
void launch_type(int type, const A& a, int K, bool own) {
    switch (type) {
        case 16: launch<ExpertIq<16>>(a, K, own); break;
        case 17: launch<ExpertIq<17>>(a, K, own); break;
        case 18: launch<ExpertIq<18>>(a, K, own); break;
        case 19: launch<ExpertIq<19>>(a, K, own); break;
        case 21: launch<ExpertIq<21>>(a, K, own); break;
        case 22: launch<ExpertIq<22>>(a, K, own); break;
        case 29: launch<ExpertIq<29>>(a, K, own); break;
        case 39: launch<ExpertMx>(a, K, own); break;
        case 144: launch<ExpertTq<144>>(a, K, own); break;
        case 145: launch<ExpertTq<145>>(a, K, own); break;
        case 146: launch<ExpertTq<146>>(a, K, own); break;
        case 150: launch<ExpertTq<150>>(a, K, own); break;
        case 151: launch<ExpertTq<151>>(a, K, own); break;
        default: throw std::invalid_argument("experts: no kernel for the type");
    }
}

struct Q8 {
    const ExpertQ8& set;
    uint8_t* y;
    size_t stride;
    int per;
    cudaStream_t st;
};
template <class F>
void launch_q8(const Q8& a) {
    constexpr int W = 8, PER = 4;
    const int blocks = (a.set.n * a.per + W - 1) / W, most = PER * multiprocessors();
    k_expert_q8<F, W><<<blocks < most ? blocks : most, W * 32, F::TAB * 4 + W * Q8_WORDS * 4, a.st>>>(a.set, a.y, a.stride, a.per);
    check(cudaGetLastError());
}

}  // namespace

bool expert_supported(int type, int n_in, int n_out) {
    switch (type) {
        case 16: case 17: case 18: case 19: case 21: case 22: case 29:
            if (!trunk_iq_tables()) return false;
            break;
        case 39: case 144: case 145: case 146: case 150: case 151: break;
        default: return false;
    }
    return (n_in == 768 || n_in == 4096) && n_out > 0 && n_out % 4 == 0;
}

void expert_rows(int type, const unsigned char* const* at, size_t off, int used, int rows, bool own, const void* q, const float* s,
                 int n_in, int n_out, float* y, cudaStream_t st) {
    const Args a{at, off, used, rows, (const int8_t*) q, (const float2*) s, n_out, y, st};
    if (used < 1 || used > EXPERT_PICKS) throw std::invalid_argument("experts: 1 to 16 a row");
    launch_type(type, a, n_in, own);
}

void expert_cols(int type, const unsigned char* const* w, const int* rows, int n, const void* q, const float* s, const int* pick,
                 int n_in, int n_out, float* y, cudaStream_t st) {
    ExpertSet set{};
    int at = 0;
    for (int i = 0; i < n; ++i)
        for (int r = 0; r < rows[i]; r += EXPERT_COLS) {
            if (set.n == EXPERT_SET) throw std::invalid_argument("experts: too many for a launch");
            set.w[set.n] = w[i];
            at += rows[i] - r < EXPERT_COLS ? rows[i] - r : EXPERT_COLS;
            set.first[++set.n] = at;
        }
    if (set.n) launch_type(type, Cols{set, (const int8_t*) q, (const float2*) s, pick, n_out, y, st}, n_in, true);
}

bool expert_q8_supported(int type) { return type == 39 || type == 144 || type == 145 || type == 146 || type == 150 || type == 151; }

void expert_q8(int type, const unsigned char* const* w, int n, long weights, void* y, std::size_t stride, cudaStream_t st) {
    if (n < 1 || n > EXPERT_Q8 || weights % 512 != 0 || stride % 16 != 0 || (uintptr_t) y % 16 != 0)
        throw std::invalid_argument("experts: matrices to write out");
    ExpertQ8 set{};
    set.n = n;
    for (int i = 0; i < n; ++i) set.w[i] = w[i];
    const Q8 a{set, (uint8_t*) y, stride, (int) (weights / 512), st};
    switch (type) {
        case 39: launch_q8<ExpertMx>(a); break;
        case 144: launch_q8<ExpertTq<144>>(a); break;
        case 145: launch_q8<ExpertTq<145>>(a); break;
        case 146: launch_q8<ExpertTq<146>>(a); break;
        case 150: launch_q8<ExpertTq<150>>(a); break;
        case 151: launch_q8<ExpertTq<151>>(a); break;
        default: throw std::invalid_argument("experts: no kernel for the type");
    }
}

void fetch(const void* const* from, void* const* to, int n, std::size_t bytes, int blocks, int deep, cudaStream_t st) {
    if (n < 1 || n > FETCH_SET || bytes % 16 != 0) throw std::invalid_argument("experts: pieces to fetch");
    FetchSet set{};
    set.n = n;
    for (int i = 0; i < n; ++i) {
        set.from[i] = (const uint4*) from[i];
        set.to[i] = (uint4*) to[i];
    }
    const auto kernel = deep == 2 ? k_fetch<2> : deep == 4 ? k_fetch<4> : k_fetch<8>;
    kernel<<<blocks, 1024, 0, st>>>(set, (int) (bytes / 16));
    check(cudaGetLastError());
}

void expert_hidden(const unsigned char* const* at, const float* x, const float* signs, void* q, float* s, int F, int n,
                   cudaStream_t st) {
    if (F % 128 != 0) throw std::invalid_argument("experts: the width");
    k_expert_hidden<<<(n * (F / 128) + 7) / 8, 256, 0, st>>>(at, x, signs, (int8_t*) q, (float2*) s, F, n);
    check(cudaGetLastError());
}

void hidden_mmq(const float* x, const float* signs, void* y, bool sums, int F, int n, cudaStream_t st) {
    if (F % 512 != 0) throw std::invalid_argument("experts: the width");
    (sums ? k_hidden_mmq<true> : k_hidden_mmq<false>)<<<(n * (F / 128) + 7) / 8, 256, 0, st>>>(x, signs, (MmqBlock*) y, F, n);
    check(cudaGetLastError());
}

}  // namespace nemo
