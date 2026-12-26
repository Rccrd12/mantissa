// trunk_kernels.cu - the launches of trunk_kernels.cuh (see trunk_kernels.hpp).
#include "trunk_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>

#include "trunk_kernels.cuh"

namespace nemo {
namespace {

bool g_pdl = false;

void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("trunk products: ") + cudaGetErrorString(e));
}
template <class... P, class... A>
void go(void (*kernel)(P...), int blocks, int threads, cudaStream_t s, A... a) {
    if (!g_pdl) {
        kernel<<<blocks, threads, 0, s>>>(static_cast<P>(a)...);
        check(cudaGetLastError());
        return;
    }
    cudaLaunchConfig_t c = {};
    c.gridDim = dim3((unsigned) blocks);
    c.blockDim = dim3((unsigned) threads);
    c.stream = s;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    c.attrs = at;
    c.numAttrs = 1;
    check(cudaLaunchKernelEx(&c, kernel, static_cast<P>(a)...));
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

}  // namespace

void trunk_init(bool pdl) { g_pdl = pdl; }

bool trunk_supported(int type, int n_in, int n_out) {
    switch (type) {
        case 6: case 8: case 12: case 13: case 14: case 23: case Q6_K_LAID: break;
        default: return false;
    }
    return n_in >= 256 && n_in % 256 == 0 && n_out > 0 && n_out % 4 == 0;
}

void trunk_quant(const float* x, bool relu2, void* q, float* s, int n_in, int rows, cudaStream_t st) {
    const int n = n_in * rows;
    go(k_trunk_quant, blocks_of(n, 1024), 256, st, x, (int8_t*) q, (float2*) s, n, (int) relu2);
}

void trunk_lin(const TrunkMat& w, const void* q, const float* s, float* y, int rows, cudaStream_t st) {
    const TrunkX x{(const int8_t*) q, (const float2*) s, w.n_in};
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
    TrunkParts g = {};
    g.n = n;
    int end = 0;
    for (int i = 0; i < n; ++i) {
        if (w[i].type == Q6_K_LAID || w[i].n_in != w[0].n_in) throw std::invalid_argument("trunk products: matrices that don't go together");
        end += blocks_of(w[i].n_out, MANY_R * MANY_W);
        g.p[i] = {(const uint8_t*) w[i].p, y[i], w[i].n_out, w[i].type, end};
    }
    const TrunkX x{(const int8_t*) q, (const float2*) s, w[0].n_in};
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

}  // namespace nemo
