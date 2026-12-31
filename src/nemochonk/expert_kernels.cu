// expert_kernels.cu - the launches of expert_kernels.cuh (see expert_kernels.hpp).
#include "expert_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstring>
#include <stdexcept>
#include <string>

#include "expert_kernels.cuh"   // (and trunk_kernels.hpp)
#include "dense_tiles.cuh"
#include "expert_tiles.cuh"
#include "iq_tiles.cuh"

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
    bool once;
    int early;
};
// pdl: it may be placed on the GPU while the kernel before it in the stream ends (trunk_kernels.cuh)
template <class... P, class... A>
void go(bool pdl, void (*kernel)(P...), dim3 blocks, int threads, size_t shared, cudaStream_t s, A... a) {
    cudaLaunchConfig_t c = {};
    c.gridDim = blocks;
    c.blockDim = dim3((unsigned) threads);
    c.dynamicSmemBytes = shared;
    c.stream = s;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    c.attrs = at;
    c.numAttrs = pdl;
    check(cudaLaunchKernelEx(&c, kernel, static_cast<P>(a)...));
}
template <class F, int K, int R, int P, bool OWN>
void launch(const Args& a) {
    // (blocks a multiprocessor, as many as have their registers there, or 99 KB of tables: up to 80 a thread the first
    // product, 64 the second)
    constexpr int W = 8, PER = F::TAB > 4096 || !OWN ? 3 : 4;
    static_assert(F::TAB * 4 * PER <= 99 * 1024);
    if (a.once) {
        k_expert_union<F, K, R, P, W, OWN><<<3 * (multiprocessors() - trunk_spared()), W * 32, F::TAB * 4, a.st>>>(
            a.at, a.off, a.used, a.rows, a.q, a.s, trunk_iq_tables(), a.N, a.y);
        return check(cudaGetLastError());
    }
    go(a.early, k_expert_rows<F, K, R, P, W, OWN>, dim3(PER * (multiprocessors() - trunk_spared()), a.rows), W * 32, F::TAB * 4, a.st,
       a.at, a.off, a.used, a.q, a.s, trunk_iq_tables(), a.N, a.y, a.early);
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

struct Tiles {
    const TileSet& set;
    int units;
    const int8_t* q;
    const float* s;
    const int* pick;
    const float* signs;
    void* out;
    float* out_s;
    cudaStream_t st;
};
// (a launch gets 48 KB of shared memory unless its kernel asks for more)
template <class... P>
bool ask_shared(void (*kernel)(P...), int bytes) {
    check(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
    return true;
}
template <class F, int K, int N, bool ACT>
void launch_tiles(const Tiles& a) {
    constexpr auto kernel = k_expert_tiles<F, K, N, ACT>;
    constexpr int shared = EXPERT_TILE_BYTES<F>;
    static const bool asked = ask_shared(kernel, shared);
    (void) asked;
    kernel<<<a.units * (N / TILE_OUT), TILE_WARPS * 32, shared, a.st>>>(a.set, a.q, a.s, a.pick, a.signs, a.out, a.out_s);
    check(cudaGetLastError());
}
template <class F>
void launch_tiles(const Tiles& a, int K) {
    if (K == 768) launch_tiles<F, 768, 4096, true>(a);
    else launch_tiles<F, 4096, 768, false>(a);
}
template <int T, int K, int N, bool ACT>
void launch_iq_tiles(const Tiles& a) {
    constexpr auto kernel = k_expert_iq_tiles<TileIq<T>, K, N, ACT>;
    constexpr int shared = IQ_TILE_BYTES<TileIq<T>>;
    static const bool asked = ask_shared(kernel, shared);
    (void) asked;
    kernel<<<a.units * (N / TILE_OUT), TILE_WARPS * 32, shared, a.st>>>(a.set, a.q, a.s, a.pick, trunk_iq_tables(), a.out, a.out_s);
    check(cudaGetLastError());
}
template <int T>
void launch_iq_tiles(const Tiles& a, int K) {
    if (K == 768) launch_iq_tiles<T, 768, 4096, true>(a);
    else launch_iq_tiles<T, 4096, 768, false>(a);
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
                 int n_in, int n_out, float* y, cudaStream_t st, bool once, bool early) {
    const Args a{at, off, used, rows, (const int8_t*) q, (const float2*) s, n_out, y, st, once && rows > 1 && rows <= EXPERT_ROWS, early && (trunk_early() & 2)};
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

bool tensor_cores() {
    static const bool cores = [] {
        int d = 0, v = 0;
        check(cudaGetDevice(&d));
        check(cudaDeviceGetAttribute(&v, cudaDevAttrComputeCapabilityMajor, d));
        return v >= 8;
    }();
    return cores;
}
bool expert_tiles_supported(int type, int n_in, int n_out) {
    const bool trellis = type == 144 || type == 145 || type == 146 || type == 150 || type == 151,
               iq = (type == 16 || type == 17 || type == 19 || type == 22 || type == 29) && trunk_iq_tables();
    return (trellis || iq) && tensor_cores() && ((n_in == 768 && n_out == 4096) || (n_in == 4096 && n_out == 768));
}

void expert_tiles_quant(const float* x, int rows, int n, void* q, float* s, cudaStream_t st, bool relu2) {
    if (n % 128 != 0) throw std::invalid_argument("experts: the width");
    const int blocks = rows * (n / 128);
    (relu2 ? k_tile_quant<true> : k_tile_quant<false>)<<<(blocks + 7) / 8, 256, 0, st>>>(x, (int8_t*) q, s, blocks);
    check(cudaGetLastError());
}

void expert_tiles(int type, const unsigned char* const* w, const int* rows, int n, const void* q, const float* s, const int* pick,
                  int n_in, int n_out, const float* signs, void* out, float* out_s, cudaStream_t st) {
    if (n < 1 || n > EXPERT_TILES || !expert_tiles_supported(type, n_in, n_out) || (out_s != nullptr) != (n_in == 768) ||
        (signs && type < 144))
        throw std::invalid_argument("experts: no such product on the tensor cores");
    TileSet set{};
    int units = 0, at = 0;
    for (int i = 0; i < n; ++i) {
        set.w[i] = w[i];
        // (alike in rows, whole eights)
        const int parts = expert_tiles_units(rows[i]), eights = (rows[i] + 7) / 8;
        if (units + parts > EXPERT_TILE_UNITS) throw std::invalid_argument("experts: too many rows for a launch");
        for (int p = 0; p < parts; ++p) {
            const int r0 = eights * p / parts * 8, r1 = p + 1 == parts ? rows[i] : eights * (p + 1) / parts * 8;
            set.u[units++] = {i, at + r0, r1 - r0};
        }
        at += rows[i];
    }
    if (units == 0) return;
    const Tiles a{set, units, (const int8_t*) q, s, pick, signs, out, out_s, st};
    switch (type) {
        case 16: launch_iq_tiles<16>(a, n_in); break;
        case 17: launch_iq_tiles<17>(a, n_in); break;
        case 19: launch_iq_tiles<19>(a, n_in); break;
        case 22: launch_iq_tiles<22>(a, n_in); break;
        case 29: launch_iq_tiles<29>(a, n_in); break;
        case 144: launch_tiles<ExpertTq<144>>(a, n_in); break;
        case 145: launch_tiles<ExpertTq<145>>(a, n_in); break;
        case 146: launch_tiles<ExpertTq<146>>(a, n_in); break;
        case 150: launch_tiles<ExpertTq<150>>(a, n_in); break;
        default: launch_tiles<ExpertTq<151>>(a, n_in);
    }
}

bool dense_tiles_supported(int type, int n_in, int n_out) {
    return (type == TileQ4::TYPE || type == TileQ5::TYPE || type == TileQ6::TYPE || type == TileQ8::TYPE ||
            (type == TileIq<29>::TYPE && trunk_iq_tables())) && n_in % 256 == 0 && n_out % TILE_OUT == 0 && tensor_cores();
}

template <class F>
static void launch_dense(const DenseSet& set, int parts, const void* q, const float* s, int K, int T, cudaStream_t st) {
    constexpr auto kernel = k_dense_tiles<F>;
    constexpr int shared = DENSE_TILE_BYTES<F>;
    static const bool asked = ask_shared(kernel, shared);
    (void) asked;
    kernel<<<parts * ((T + F::ROWS - 1) / F::ROWS), TILE_WARPS * 32, shared, st>>>(set, (const int8_t*) q, s, trunk_iq_tables(), K, T);
    check(cudaGetLastError());
}
void dense_tiles(int type, const DenseProduct* m, int n, const void* q, const float* s, int n_in, int rows, cudaStream_t st) {
    if (n < 1 || n > DENSE_TILES || rows < 1) throw std::invalid_argument("products on the tensor cores: how many");
    DenseSet set{};
    int parts = 0;
    for (int i = 0; i < n; ++i) {
        if (!dense_tiles_supported(type, n_in, m[i].n_out)) throw std::invalid_argument("products on the tensor cores: the matrix");
        parts += m[i].n_out / TILE_OUT;
        set.m[i] = {m[i].w, m[i].y, m[i].n_out, parts};
    }
    switch (type) {
        case TileQ4::TYPE: launch_dense<TileQ4>(set, parts, q, s, n_in, rows, st); break;
        case TileQ5::TYPE: launch_dense<TileQ5>(set, parts, q, s, n_in, rows, st); break;
        case TileQ6::TYPE: launch_dense<TileQ6>(set, parts, q, s, n_in, rows, st); break;
        case TileIq<29>::TYPE: launch_dense<TileIq<29>>(set, parts, q, s, n_in, rows, st); break;
        default: launch_dense<TileQ8>(set, parts, q, s, n_in, rows, st);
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
    go(trunk_early() & 2, k_expert_hidden, dim3((n * (F / 128) + 7) / 8), 256, 0, st, at, x, signs, (int8_t*) q, (float2*) s, F, n);
}

void hidden_mmq(const float* x, const float* signs, void* y, bool sums, int F, int n, cudaStream_t st) {
    if (F % 512 != 0) throw std::invalid_argument("experts: the width");
    (sums ? k_hidden_mmq<true> : k_hidden_mmq<false>)<<<(n * (F / 128) + 7) / 8, 256, 0, st>>>(x, signs, (MmqBlock*) y, F, n);
    check(cudaGetLastError());
}

}  // namespace nemo
