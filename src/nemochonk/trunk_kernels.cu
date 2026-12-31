// trunk_kernels.cu - the launches of trunk_kernels.cuh (see trunk_kernels.hpp).
#include "trunk_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <iterator>
#include <stdexcept>
#include <string>
#include <thread>

#include "trunk_head.cuh"
#include "trunk_iq.cuh"

namespace nemo {
namespace {

bool g_pdl = false;
int g_early = 0;            // trunk_early()
uint32_t* g_iq = nullptr;   // trunk_iq.cuh's tables
int g_sms = 1;              // the card's multiprocessors
int g_spare = 0;            // and those left to others: a block of an IQ product fills one, and would wait for them

void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("trunk products: ") + cudaGetErrorString(e));
}
template <class... P, class... A>
void go_shared(void (*kernel)(P...), int blocks, int threads, size_t shared, cudaStream_t s, A... a) {
    if (!g_pdl) {
        kernel<<<blocks, threads, shared, s>>>(static_cast<P>(a)...);
        check(cudaGetLastError());
        return;
    }
    cudaLaunchConfig_t c = {};
    c.gridDim = dim3((unsigned) blocks);
    c.blockDim = dim3((unsigned) threads);
    c.dynamicSmemBytes = shared;
    c.stream = s;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    c.attrs = at;
    c.numAttrs = 1;
    check(cudaLaunchKernelEx(&c, kernel, static_cast<P>(a)...));
}
template <class... P, class... A>
void go(void (*kernel)(P...), int blocks, int threads, cudaStream_t s, A... a) {
    go_shared(kernel, blocks, threads, 0, s, a...);
}
int blocks_of(int rows, int per) { return (rows + per - 1) / per; }

template <class F, int NC>
void lin(const TrunkMat& w, const TrunkX& x, float* y, cudaStream_t s) {
    constexpr TrunkShape h = NC == 1 ? TrunkShapes<F>::one : TrunkShapes<F>::more;
    go(k_trunk<F, NC, h.R, h.W, h.U>, blocks_of(w.n_out, h.R * h.W), h.W * 32, s, x, (const uint8_t*) w.p, w.n_out, y);
}
template <class F>
void lin_rows(const TrunkMat& w, const TrunkX& x, float* y, int rows, cudaStream_t s) {
    switch (rows) {
        case 1: lin<F, 1>(w, x, y, s); break;
        case 2: lin<F, 2>(w, x, y, s); break;
        case 3: lin<F, 3>(w, x, y, s); break;
        case 4: lin<F, 4>(w, x, y, s); break;
        default: throw std::invalid_argument("trunk products: 1 to 4 rows");
    }
}

// a launch gets 48 KB of shared memory at most unless its kernel asks for more; 99 KB are there since the RTX 30 series
template <class... P>
bool ask_shared(void (*kernel)(P...)) {
    cudaFuncAttributes at = {};
    check(cudaFuncGetAttributes(&at, kernel));
    check(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 99 * 1024 - (int) at.sharedSizeBytes));
    return true;
}
// ---- IQ1_S to IQ3_S: the matrices g of one format
template <class F, int KC, int NC>
void lin_iq(const TrunkX& x, int M, TrunkParts& g, cudaStream_t s) {
    constexpr IqShape h = iq_shape(KC, NC);
    constexpr auto kernel = k_trunk_iq<F, KC, NC, h.R, h.W, h.P, h.PER>;
    static const bool asked = ask_shared(kernel);
    (void) asked;
    int groups = 0;
    for (int i = 0; i < g.n; ++i) groups += g.p[i].end = g.p[i].N / h.R;
    go_shared(kernel, std::min(h.PER * (g_sms - g_spare), blocks_of(groups, h.W)), h.W * 32, F::TAB * 4 + shared_x_bytes(M, x.K), s, x,
              (const uint32_t*) g_iq + F::T0, M, g);
}
template <class F, int KC>
void lin_iq_rows(const TrunkX& x, int M, TrunkParts& g, cudaStream_t s) {
    if (M == 1) lin_iq<F, KC, 1>(x, M, g, s);
    else if (M == 2) lin_iq<F, KC, 2>(x, M, g, s);
    else lin_iq<F, KC, 4>(x, M, g, s);
}
template <int TYPE>
void lin_iq_type(const TrunkX& x, int M, TrunkParts& g, cudaStream_t s) {
    using F = TrunkIq<TYPE>;
    if (x.K == 3072) lin_iq_rows<F, 3072>(x, M, g, s);
    else if (x.K == 4096) lin_iq_rows<F, 4096>(x, M, g, s);
    else lin_iq_rows<F, 0>(x, M, g, s);
}
constexpr int IQ_TYPES[] = {16, 17, 18, 19, 21, 22, 29};
bool is_iq(int type) { return std::find(std::begin(IQ_TYPES), std::end(IQ_TYPES), type) != std::end(IQ_TYPES); }
void lin_iq(int type, const TrunkX& x, int M, TrunkParts& g, cudaStream_t s) {
    if (M < 1 || M > TRUNK_ROWS) throw std::invalid_argument("trunk products: 1 to 4 rows");
    switch (type) {
        case 16: lin_iq_type<16>(x, M, g, s); break;
        case 17: lin_iq_type<17>(x, M, g, s); break;
        case 18: lin_iq_type<18>(x, M, g, s); break;
        case 19: lin_iq_type<19>(x, M, g, s); break;
        case 21: lin_iq_type<21>(x, M, g, s); break;
        case 22: lin_iq_type<22>(x, M, g, s); break;
        case 29: lin_iq_type<29>(x, M, g, s); break;
        default: throw std::invalid_argument("trunk products: no kernel for the type");
    }
}

// ---- the head in two passes
constexpr int HEAD_IN = 3072, HEAD_PER = 3;   // (blocks a multiprocessor: up to 27 KB of shared memory each)
template <class F, int NC>
void head(const TrunkX& x, const uint8_t* w, int N, int want, float* y, uint32_t* counts, cudaStream_t s) {
    const int blocks = std::min(HEAD_PER * (g_sms - g_spare), blocks_of(N, HEAD_ROWS * 8));
    go_shared(k_head_rough<F, NC, HEAD_IN / 256>, blocks, 256, head_shared(NC, HEAD_IN), s, x, w, N, y, counts);
    go(k_head_exact<F, NC, HEAD_IN / 256>, blocks, 256, s, x, w, N, want, y, counts);
}
template <class F>
void head_rows(const TrunkX& x, const uint8_t* w, int N, int want, float* y, int rows, uint32_t* counts, cudaStream_t s) {
    switch (rows) {
        case 1: head<F, 1>(x, w, N, want, y, counts, s); break;
        case 2: head<F, 2>(x, w, N, want, y, counts, s); break;
        case 3: head<F, 3>(x, w, N, want, y, counts, s); break;
        case 4: head<F, 4>(x, w, N, want, y, counts, s); break;
        default: throw std::invalid_argument("trunk products: 1 to 4 rows");
    }
}
template <class F>
std::vector<uint8_t> lay_head(const uint8_t* src, int nsb, size_t tiles, int threads, const int* words) {
    std::vector<uint8_t> out(tiles * head_tile<F>(nsb) * 16);
    std::vector<std::thread> th;
    for (int k = 0; k < threads; ++k)
        th.emplace_back([&, k] {
            for (size_t t = tiles * k / threads; t < tiles * (k + 1) / threads; ++t) lay_head_tile<F>(src, nsb, t, out.data(), words);
        });
    for (auto& t : th) t.join();
    return out;
}

}  // namespace

const uint32_t* trunk_iq_tables() { return g_iq; }
void trunk_spare(int n) { g_spare = std::min(n, g_sms / 2); }
int trunk_spared() { return g_spare; }
int trunk_early() { return g_early; }
void trunk_init(bool pdl, int early) {
    g_pdl = pdl;
    g_early = pdl ? early : 0;
    if (g_iq) return;
    const std::vector<uint32_t> t = iq_tables();
    if (t.size() != IQ_WORDS) throw std::logic_error("trunk products: the tables' size");
    check(cudaMalloc(&g_iq, t.size() * 4));
    check(cudaMemcpy(g_iq, t.data(), t.size() * 4, cudaMemcpyHostToDevice));
    int d = 0;
    check(cudaGetDevice(&d));
    check(cudaDeviceGetAttribute(&g_sms, cudaDevAttrMultiProcessorCount, d));
}

bool trunk_supported(int type, int n_in, int n_out) {
    switch (type) {
        case 6: case 8: case 12: case 13: case 14: case 23: case Q6_K_LAID: break;
        default:
            // (a row of 12288 with its three neighbours is the most a block's shared memory holds)
            if (!is_iq(type) || n_in > 12288 || !g_iq) return false;
    }
    return n_in >= 256 && n_in % 256 == 0 && n_out > 0 && n_out % 4 == 0;
}

void trunk_quant(const float* x, bool relu2, void* q, float* s, int n_in, int rows, cudaStream_t st) {
    const int n = n_in * rows;
    go(k_trunk_quant, blocks_of(n, 1024), 256, st, x, (int8_t*) q, (float2*) s, n, (int) relu2);
}

void trunk_lin(const TrunkMat& w, const void* q, const float* s, float* y, int rows, cudaStream_t st) {
    const TrunkX x{(const int8_t*) q, (const float2*) s, w.n_in, g_early & 1};
    if (is_iq(w.type)) {
        TrunkParts g = {};
        g.n = 1;
        g.p[0] = {(const uint8_t*) w.p, y, w.n_out, w.type, 0};
        lin_iq(w.type, x, rows, g, st);
        return;
    }
    switch (w.type) {
        case 6: lin_rows<TrunkQ50>(w, x, y, rows, st); break;
        case 8: lin_rows<TrunkQ8>(w, x, y, rows, st); break;
        case 12: lin_rows<TrunkQ45<false>>(w, x, y, rows, st); break;
        case 13: lin_rows<TrunkQ45<true>>(w, x, y, rows, st); break;
        case 14: lin_rows<TrunkQ6>(w, x, y, rows, st); break;
        case 23: lin_rows<TrunkIQ4>(w, x, y, rows, st); break;
        case Q6_K_LAID: lin_rows<TrunkQ6Laid>(w, x, y, rows, st); break;
        default: throw std::invalid_argument("trunk products: no kernel for the type");
    }
}

void trunk_lin_many(const TrunkMat* w, float* const* y, int n, const void* q, const float* s, int rows, cudaStream_t st) {
    if (n < 1 || n > TRUNK_MANY) throw std::invalid_argument("trunk products: up to 6 matrices");
    const TrunkX x{(const int8_t*) q, (const float2*) s, w[0].n_in, g_early & 1};
    TrunkParts g = {};
    int end = 0;
    for (int i = 0; i < n; ++i) {
        if (w[i].type == Q6_K_LAID || w[i].n_in != w[0].n_in) throw std::invalid_argument("trunk products: matrices that don't go together");
        if (is_iq(w[i].type)) continue;
        end += blocks_of(w[i].n_out, MANY_R * MANY_W);
        g.p[g.n++] = {(const uint8_t*) w[i].p, y[i], w[i].n_out, w[i].type, end};
    }
    for (const int type : IQ_TYPES) {
        TrunkParts q1 = {};
        for (int i = 0; i < n; ++i)
            if (w[i].type == type) q1.p[q1.n++] = {(const uint8_t*) w[i].p, y[i], w[i].n_out, type, 0};
        if (q1.n > 0) lin_iq(type, x, rows, q1, st);
    }
    if (g.n == 0) return;
    switch (rows) {
        case 1: go(k_trunk_many<1>, end, MANY_W * 32, st, x, g); break;
        case 2: go(k_trunk_many<2>, end, MANY_W * 32, st, x, g); break;
        case 3: go(k_trunk_many<3>, end, MANY_W * 32, st, x, g); break;
        case 4: go(k_trunk_many<4>, end, MANY_W * 32, st, x, g); break;
        default: throw std::invalid_argument("trunk products: 1 to 4 rows");
    }
}

size_t trunk_q6_bytes(int n_in, int n_out) { return TrunkQ6Laid::row_bytes(n_in) * n_out; }
std::vector<uint8_t> trunk_lay_q6(const uint8_t* src, int n_in, int n_out, int threads) {
    const int nsb = n_in / 256;
    const size_t rb = TrunkQ6Laid::row_bytes(n_in);
    std::vector<uint8_t> out(rb * n_out);
    std::vector<std::thread> th;
    for (int k = 0; k < threads; ++k)
        th.emplace_back([&, k] {
            for (size_t r = (size_t) n_out * k / threads; r < (size_t) n_out * (k + 1) / threads; ++r)
                lay_q6_row(src + r * nsb * 210, nsb, out.data() + r * rb);
        });
    for (auto& t : th) t.join();
    return out;
}

int trunk_head_type(int type, int n_in, int n_out) {
    return n_in != HEAD_IN || n_out % HEAD_ROWS != 0 ? -1 : type == HeadQ6::TYPE ? Q6_K_TILES : type == HeadQ5::TYPE ? Q5_K_TILES : -1;
}
size_t trunk_head_counts() { return HEAD_COUNTS * 4; }
void trunk_head(const TrunkMat& w, const void* q, const float* s, int want, float* y, int rows, void* counts, cudaStream_t st) {
    const TrunkX x{(const int8_t*) q, (const float2*) s, w.n_in, g_early & 1};
    const auto run = w.type == Q6_K_TILES ? head_rows<HeadQ6> : head_rows<HeadQ5>;
    run(x, (const uint8_t*) w.p, w.n_out, want, y, rows, (uint32_t*) counts, st);
}
std::vector<uint8_t> trunk_lay_head(const uint8_t* src, int type, int n_in, int n_out, int threads, const int* words) {
    const size_t tiles = (size_t) n_out / HEAD_ROWS;
    return type == HeadQ6::TYPE ? lay_head<HeadQ6>(src, n_in / 256, tiles, threads, words) : lay_head<HeadQ5>(src, n_in / 256, tiles, threads, words);
}
void trunk_head_words(const float* from, const int* words, float* to, int n, int rows, cudaStream_t st) {
    k_head_words<<<dim3((n + 255) / 256, rows), 256, 0, st>>>(from, words, to, n);
}

}  // namespace nemo
