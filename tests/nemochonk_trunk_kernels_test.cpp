// nemochonk_trunk_kernels_test.cpp - the products with the matrices that stay on the GPU (src/nemochonk/trunk_kernels.cuh) and
// with a written token's experts (expert_kernels.cuh) on the CPU (cuda_on_cpu.hpp): every format against its dequantizer (src/moe/cpu_lane.cpp's) in double, the same bits for 1 to 4
// rows and alone or with other matrices, every load of weights aligned and inside the matrix.  No GPU needed.
#include "cuda_on_cpu.hpp"

#include <cstdlib>

static const uint8_t *g_lo, *g_hi;   // the matrices in use
static std::atomic<int> g_bad{0};
#define CPU_LOAD_CHECK(p, n) \
    do {                     \
        if ((p) < g_lo || (p) + (n) > g_hi || reinterpret_cast<uintptr_t>(p) % (n)) ++g_bad; \
    } while (0)
#include "expert_kernels.cuh"
#include "dense_tiles.cuh"
#include "expert_tiles.cuh"
#include "iq_tiles.cuh"
#include "trunk_head.cuh"
#include "strata/artifact/hadamard.hpp"
#include "strata/moe/cpu_lane.hpp"
#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

using namespace nemo;
namespace g4cpu = strata::moe::cpu;

static int fails = 0;
#define CHECK(x)                                                              \
    do {                                                                      \
        if (!(x)) { std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #x); ++fails; } \
    } while (0)

static std::mt19937 rng(5);
template <class T> struct Aligned {
    using value_type = T;
    Aligned() = default;
    template <class U> Aligned(const Aligned<U>&) {}
    T* allocate(size_t n) { return static_cast<T*>(::operator new(n * sizeof(T), std::align_val_t(256))); }
    void deallocate(T* p, size_t) { ::operator delete(p, std::align_val_t(256)); }
    template <class U> bool operator==(const Aligned<U>&) const { return true; }
};
template <class T> using Vec = std::vector<T, Aligned<T>>;

static Vec<float> rnd(size_t n) {
    std::normal_distribution<float> d(0.1f, 1.0f);
    Vec<float> v(n);
    for (float& x : v) x = d(rng);
    return v;
}
struct Format { int type, per, bytes; const char* name; };
static const Format FORMATS[] = {{12, 256, 144, "Q4_K"}, {13, 256, 176, "Q5_K"}, {14, 256, 210, "Q6_K"},
                                 {8, 32, 34, "Q8_0"},    {6, 32, 22, "Q5_0"},    {23, 256, 136, "IQ4_XS"}};
static const Format IQ_FORMATS[] = {{16, 256, 66, "IQ2_XXS"}, {17, 256, 74, "IQ2_XS"}, {18, 256, 98, "IQ3_XXS"}, {19, 256, 50, "IQ1_S"},
                                    {21, 256, 110, "IQ3_S"},  {22, 256, 82, "IQ2_S"},  {29, 256, 56, "IQ1_M"}};
static size_t row_bytes(const Format& f, int K) { return (size_t) K / f.per * f.bytes; }
// random codes with halves of a sensible size
static Vec<uint8_t> matrix(const Format& f, int K, int N) {
    Vec<uint8_t> w(row_bytes(f, K) * N);
    for (auto& b : w) b = (uint8_t) rng();
    if (f.type == 8)   // (its codes go from -127 to 127)
        for (auto& b : w) b = b == 128 ? 129 : b;
    const auto half = [&](uint8_t* p) {
        const uint16_t h = (uint16_t) ((rng() & 1) << 15 | (6 + rng() % 4) << 10 | (rng() & 1023));
        std::memcpy(p, &h, 2);
    };
    for (size_t b = 0; b < w.size(); b += f.bytes) {
        if (f.type == 39) {   // (four blocks of 32: a power of two each)
            for (int k = 0; k < 4; ++k) w[b + 17 * k] = (uint8_t) (116 + rng() % 10);
            continue;
        }
        if (f.type == 14) half(&w[b + 208]);
        else if (f.type == 29) {   // (its half in the high nibbles of its last four words)
            uint8_t h[2];
            half(h);
            const int n[4] = {h[0] & 15, h[0] >> 4, h[1] & 15, h[1] >> 4};
            for (int k = 0; k < 4; ++k) w[b + 49 + 2 * k] = (uint8_t) ((w[b + 49 + 2 * k] & 15) | n[k] << 4);
        } else half(&w[b]);
        if (f.type == 12 || f.type == 13) half(&w[b + 2]);
    }
    return w;
}
struct Rounded { Vec<int8_t> q; Vec<float2> s; };
static Rounded rounded(const Vec<float>& x, int relu = 0) {
    Rounded r{Vec<int8_t>(x.size()), Vec<float2>(x.size() / 32)};
    launch(((int) x.size() + 1023) / 1024, 1, 256, [&] { k_trunk_quant(x.data(), r.q.data(), r.s.data(), (int) x.size(), relu); });
    return r;
}
template <class F, int NC, int R, int W, int U>
static Vec<float> product(const Rounded& x, const Vec<uint8_t>& w, int K, int N) {
    Vec<float> y((size_t) NC * N, 1e30f);
    g_lo = w.data();
    g_hi = w.data() + w.size();
    launch((N + R * W - 1) / (R * W), 1, W * 32, [&] { k_trunk<F, NC, R, W, U>(TrunkX{x.q.data(), x.s.data(), K, 1}, w.data(), N, y.data()); });
    return y;
}
template <class F, int NC> static Vec<float> product(const Rounded& x, const Vec<uint8_t>& w, int K, int N) {
    constexpr TrunkShape h = NC == 1 ? TrunkShapes<F>::one : TrunkShapes<F>::more;
    return product<F, NC, h.R, h.W, h.U>(x, w, K, N);
}
static bool same(const Vec<float>& a, const Vec<float>& b, size_t n) { return std::memcmp(a.data(), b.data(), n * 4) == 0; }

// a block of 256 weights in IQ1_S to IQ3_S, as ggml-quants.c's dequantize_row_* read it
static uint32_t rd16(const uint8_t* p) { return p[0] | p[1] << 8; }
static uint32_t rd32(const uint8_t* p) { return rd16(p) | rd16(p + 2) << 16; }
static float rd_half(const uint8_t* p) { return __half2float({(uint16_t) rd16(p)}); }
static void iq_block(int type, const uint8_t* b, float* y) {
    const auto byte = [](uint64_t g, int j) { return (int) (g >> (8 * j) & 255); };
    // weights 8 l .. 8 l + 7 of group i, magnitudes from g, signs from the bits of s
    const auto eight = [&](int i, int l, uint64_t g, uint32_t s, float db) {
        for (int j = 0; j < 8; ++j) y[32 * i + 8 * l + j] = db * (float) byte(g, j) * (s >> j & 1 ? -1.0f : 1.0f);
    };
    const auto one = [&](int i, int l, uint32_t index, bool minus, float db) {
        for (int j = 0; j < 8; ++j) y[32 * i + 8 * l + j] = db * ((float) (int8_t) byte(iq1s_grid[index], j) + (minus ? -IQ1S_DELTA : IQ1S_DELTA));
    };
    const float d = rd_half(b);
    for (int i = 0; i < 8; ++i)
        for (int l = 0; l < 4; ++l) {
            if (type == 16) {
                const uint32_t a = rd32(b + 2 + 8 * i), c = rd32(b + 6 + 8 * i);
                eight(i, l, iq2xxs_grid[a >> (8 * l) & 255], ksigns_iq2xs[c >> (7 * l) & 127], d * (0.5f + (float) (c >> 28)) * 0.25f);
            } else if (type == 17) {
                const uint32_t q = rd16(b + 2 + 2 * (4 * i + l)), sc = b[66 + i] >> (l < 2 ? 0 : 4) & 15;
                eight(i, l, iq2xs_grid[q & 511], ksigns_iq2xs[q >> 9], d * (0.5f + (float) sc) * 0.25f);
            } else if (type == 22) {
                const uint32_t sc = b[74 + i] >> (l < 2 ? 0 : 4) & 15;
                eight(i, l, iq2s_grid[b[2 + 4 * i + l] | (b[66 + i] >> (2 * l) & 3) << 8], b[34 + 4 * i + l], d * (0.5f + (float) sc) * 0.25f);
            } else if (type == 18) {
                const uint32_t a = rd32(b + 66 + 4 * i);
                const uint64_t g = iq3xxs_grid[b[2 + 8 * i + 2 * l]] | (uint64_t) iq3xxs_grid[b[3 + 8 * i + 2 * l]] << 32;
                eight(i, l, g, ksigns_iq2xs[a >> (7 * l) & 127], d * (0.5f + (float) (a >> 28)) * 0.5f);
            } else if (type == 21) {
                const uint32_t h = b[66 + i] >> (2 * l), sc = b[106 + i / 2] >> (i & 1 ? 4 : 0) & 15;
                const uint64_t g = iq3s_grid[b[2 + 8 * i + 2 * l] | (h & 1) << 8] | (uint64_t) iq3s_grid[b[3 + 8 * i + 2 * l] | (h >> 1 & 1) << 8] << 32;
                eight(i, l, g, b[74 + 4 * i + l], d * (float) (1 + 2 * sc));
            } else if (type == 19) {
                const uint32_t h = rd16(b + 34 + 2 * i);
                one(i, l, b[2 + 4 * i + l] | (h >> (3 * l) & 7) << 8, h >> 15, d * (float) (2 * (h >> 12 & 7) + 1));
            } else {
                const uint32_t sc[4] = {rd16(b + 48), rd16(b + 50), rd16(b + 52), rd16(b + 54)};
                const uint32_t h = b[32 + 2 * i + l / 2] >> (l & 1 ? 4 : 0);
                const uint16_t f = (uint16_t) (sc[0] >> 12 | (sc[1] >> 8 & 0xF0) | (sc[2] >> 4 & 0xF00) | (sc[3] & 0xF000));
                one(i, l, b[4 * i + l] | (h & 7) << 8, h >> 3 & 1,
                    __half2float({f}) * (float) (2 * (sc[i / 2] >> (6 * (i % 2) + 3 * (l / 2)) & 7) + 1));
            }
        }
}
static bool dequant(const Format& f, const uint8_t* p, int K, float* row) {
    if (f.type < 16 || f.type == 23 || f.type == 39 || f.type >= 144) return g4cpu::dequant_row(f.type, p, K, row);
    for (int b = 0; b < K / 256; ++b) iq_block(f.type, p + b * f.bytes, row + b * 256);
    return true;
}

// y against the dequantized matrix times the rounded activations, relative to the sum's terms
static double worst(const Format& f, const Vec<uint8_t>& w, const Rounded& x, const Vec<float>& y, int K, int N, int T) {
    double worst = 0;
    std::vector<float> row(K);
    for (int n = 0; n < N; ++n) {
        if (!dequant(f, w.data() + n * row_bytes(f, K), K, row.data())) return 1e9;
        for (int t = 0; t < T; ++t) {
            double sum = 0, size = 0;
            for (int i = 0; i < K; ++i) {
                const double v = (double) row[i] * x.q[(size_t) t * K + i] * x.s[((size_t) t * K + i) / 32].x;
                sum += v;
                size += std::fabs(v);
            }
            worst = std::max(worst, std::fabs(y[(size_t) t * N + n] - sum) / size);
        }
    }
    return worst;
}
template <class F> static void test_format(const Format& f, const char* name, bool laid) {
    for (int K : {256, 768, 1536, 3072}) {
        const int N = 40;
        const auto w = matrix(f, K, N);
        Vec<uint8_t> v = w;
        if (laid) {
            v.assign(TrunkQ6Laid::row_bytes(K) * N, 0);
            for (int n = 0; n < N; ++n) lay_q6_row(&w[n * row_bytes(f, K)], K / 256, &v[n * TrunkQ6Laid::row_bytes(K)]);
        }
        const auto x = rnd((size_t) TRUNK_ROWS * K);
        const auto r = rounded(x);
        const auto y4 = product<F, 4>(r, v, K, N);
        const double e = worst(f, w, r, y4, K, N, 4);
        if (!(e < 1e-6)) { std::printf("FAIL %s, %d in: %.2g off\n", name, K, e); ++fails; }
        CHECK(same(y4, product<F, 1>(r, v, K, N), N));
        CHECK(same(y4, product<F, 2>(r, v, K, N), 2 * N));
        CHECK(same(y4, product<F, 3>(r, v, K, N), 3 * N));
        if (g_bad) { std::printf("FAIL %s, %d in: %d loads out of the matrix or not aligned\n", name, K, g_bad.exchange(0)); ++fails; }
    }
}

static void test_quant() {
    const auto x = rnd(3 * 256);
    for (int relu = 0; relu < 2; ++relu) {
        const auto r = rounded(x, relu);
        bool ok = true;
        for (size_t b = 0; b < x.size() / 32; ++b) {
            float v[32], am = 0;
            int sum = 0;
            for (int i = 0; i < 32; ++i) {
                v[i] = x[b * 32 + i];
                if (relu) { const float c = std::max(16.0f * tanhf(v[i] * (1.0f / 16.0f)), 0.0f); v[i] = c * c; }
                am = std::max(am, std::fabs(v[i]));
            }
            const float d = am * (1.0f / 127.0f);
            for (int i = 0; i < 32; ++i) {
                ok &= r.q[b * 32 + i] == (int) std::nearbyint(v[i] * (127.0f / am));
                sum += r.q[b * 32 + i];
            }
            ok &= r.s[b].x == d && r.s[b].y == d * (float) sum;
        }
        CHECK(ok);
    }
}

// six matrices of six formats in one launch: each the bits it has alone
template <int NC> static void test_many() {
    const int K = 768, N[TRUNK_MANY] = {48, 16, 24, 8, 72, 40};
    Vec<uint8_t> all;
    TrunkParts g = {};
    std::vector<Vec<uint8_t>> w;
    std::vector<Vec<float>> y;
    size_t total = 0;
    for (int i = 0; i < TRUNK_MANY; ++i) {
        w.push_back(matrix(FORMATS[i], K, N[i]));
        y.emplace_back((size_t) NC * N[i], 1e30f);
        total += w[i].size() + 256;
    }
    all.resize(total);   // (one buffer, for the check of the loads)
    size_t o = 0;
    int end = 0;
    g.n = TRUNK_MANY;
    for (int i = 0; i < TRUNK_MANY; ++i) {
        std::copy(w[i].begin(), w[i].end(), all.begin() + (long) o);
        end += (N[i] + MANY_R * MANY_W - 1) / (MANY_R * MANY_W);
        g.p[i] = {all.data() + o, y[i].data(), N[i], FORMATS[i].type, end};
        o = (o + w[i].size() + 255) / 256 * 256;
    }
    const auto r = rounded(rnd((size_t) NC * K));
    g_lo = all.data();
    g_hi = all.data() + all.size();
    launch(end, 1, MANY_W * 32, [&] { k_trunk_many<NC>(TrunkX{r.q.data(), r.s.data(), K, 1}, g); });
    CHECK(same(y[0], product<TrunkQ45<false>, NC>(r, w[0], K, N[0]), y[0].size()));
    CHECK(same(y[1], product<TrunkQ45<true>, NC>(r, w[1], K, N[1]), y[1].size()));
    CHECK(same(y[2], product<TrunkQ6, NC>(r, w[2], K, N[2]), y[2].size()));
    CHECK(same(y[3], product<TrunkQ8, NC>(r, w[3], K, N[3]), y[3].size()));
    CHECK(same(y[4], product<TrunkQ50, NC>(r, w[4], K, N[4]), y[4].size()));
    CHECK(same(y[5], product<TrunkIQ4, NC>(r, w[5], K, N[5]), y[5].size()));
    CHECK(g_bad.exchange(0) == 0);
}

// the head in two passes: the best words' scores are trunk_rows' bits, at least `want` of them, -inf for the others
template <class F, int NC> static void test_head(int want) {
    constexpr int K = 3072, NSB = K / 256, N = 32 * 21;
    constexpr bool Q6 = F::TYPE == 14;
    const Format& f = FORMATS[Q6 ? 2 : 1];
    const auto w = matrix(f, K, N);
    Vec<uint8_t> tiles(head_tile<F>(NSB) * 16 * (N / 32), 0xA5), laid;
    CHECK(tiles.size() == (Q6 ? TrunkQ6Laid::row_bytes(K) : row_bytes(f, K)) * N);
    std::vector<int> words(N);   // (with more rows than one: the matrix's in another order)
    for (int n = 0; n < N; ++n) words[n] = NC > 1 ? (n * 5 + 3) % N : n;
    for (int t = 0; t < N / 32; ++t) lay_head_tile<F>(w.data(), NSB, t, tiles.data(), NC > 1 ? words.data() : nullptr);
    const auto r = rounded(rnd((size_t) NC * K));
    if (Q6) {
        laid.resize(TrunkQ6Laid::row_bytes(K) * N);
        for (int n = 0; n < N; ++n) lay_q6_row(w.data() + n * row_bytes(f, K), NSB, laid.data() + n * TrunkQ6Laid::row_bytes(K));
    }
    const Vec<float> all = product<typename F::T, NC>(r, Q6 ? laid : w, K, N);
    Vec<float> rough((size_t) NC * N, 1e30f);
    Vec<uint32_t> count(HEAD_COUNTS);
    const TrunkX x{r.q.data(), r.s.data(), K, 1};
    CHECK(sizeof cpu_shared >= head_shared(NC, K));
    g_lo = tiles.data();
    g_hi = tiles.data() + tiles.size();
    launch(2, 1, 256, [&] { k_head_rough<F, NC, NSB>(x, tiles.data(), N, rough.data(), count.data()); });
    CHECK(std::accumulate(count.begin(), count.end(), 0u) == (uint32_t) NC * N);
    Vec<float> y = rough;
    launch(2, 1, 256, [&] { k_head_exact<F, NC, NSB>(x, tiles.data(), N, want, y.data(), count.data()); });
    CHECK(std::all_of(count.begin(), count.end(), [](uint32_t c) { return c == 0; }));
    for (Vec<float>* v : {&rough, &y}) {
        Vec<float> back((size_t) NC * N, 1e30f);
        launch(3, NC, 256, [&] { k_head_words(v->data(), words.data(), back.data(), N); });
        *v = back;
    }
    if (g_bad) { std::printf("FAIL the head: %d loads out of the matrix or not aligned\n", g_bad.exchange(0)); ++fails; }
    for (int c = 0; c < NC; ++c) {
        int kept = 0, off = 0, least = HEAD_BINS, most = -1;   // (the bins kept and those left out)
        double miss = 0, size = 0;
        for (int n = 0; n < N; ++n) {
            const size_t i = (size_t) c * N + n;
            const int bin = head_bin(rough[i]);
            miss += (rough[i] - all[i]) * (double) (rough[i] - all[i]);
            size += all[i] * (double) all[i];
            if (y[i] == -INFINITY) { most = std::max(most, bin); continue; }
            ++kept;
            least = std::min(least, bin);
            off += std::memcmp(&y[i], &all[i], 4) != 0;
        }
        CHECK(off == 0);
        CHECK(kept >= std::min(want, N) && most < least);
        CHECK(want < N || kept == N);
        CHECK(miss < 0.2 * size);
    }
}

// IQ1_S to IQ3_S: ms are the matrices, one after another in memory; W and P: the warps of a block, the steps on their way
static const std::vector<uint32_t> g_tables = iq_tables();
template <class F, int KC, int NC, int R, int W, int P>
static std::vector<Vec<float>> iq_products(const Rounded& x, const Vec<uint8_t>& w, int K, const std::vector<int>& Ns, int M, int blocks) {
    std::vector<Vec<float>> y;
    TrunkParts g = {};
    size_t o = 0;
    for (int N : Ns) y.emplace_back((size_t) M * N, 1e30f);
    for (int N : Ns) {
        g.p[g.n] = {w.data() + o, y[g.n].data(), N, 0, N / R};
        o += F::row_bytes(K) * N;
        ++g.n;
    }
    g_lo = w.data();
    g_hi = w.data() + w.size();
    CHECK(sizeof cpu_shared >= F::TAB * 4 + shared_x_bytes(M, K));
    launch(blocks, 1, W * 32, [&] { k_trunk_iq<F, KC, NC, R, W, P, 1>(TrunkX{x.q.data(), x.s.data(), K, 1}, g_tables.data() + F::T0, M, g); });
    return y;
}
template <int TYPE, int KC> static void test_iq(const Format& f, int K) {
    using F = TrunkIq<TYPE>;
    CHECK(F::row_bytes(K) == row_bytes(f, K));
    const std::vector<int> Ns = {16, 4, 20};
    const int N = 40;
    const auto w = matrix(f, K, N);
    const auto r = rounded(rnd((size_t) TRUNK_ROWS * K));
    constexpr IqShape one = iq_shape(KC, 1), more = iq_shape(KC, 4);
    const auto y4 = iq_products<F, KC, 4, more.R, 2, more.P>(r, w, K, {N}, 4, 3)[0];
    const double e = worst(f, w, r, y4, K, N, 4);
    if (!(e < 1e-6)) { std::printf("FAIL %s, %d in: %.2g off\n", f.name, K, e); ++fails; }
    const auto y1 = iq_products<F, KC, 1, one.R, 3, one.P>(r, w, K, Ns, 1, 2);   // (three matrices: the rows of one)
    CHECK(same(iq_products<F, KC, 2, more.R, 2, more.P>(r, w, K, {N}, 2, 1)[0], y4, 2 * N));
    CHECK(same(iq_products<F, KC, 4, more.R, 1, more.P>(r, w, K, {N}, 3, 2)[0], y4, 3 * N));
    size_t at = 0;
    for (const auto& y : y1) {
        CHECK(std::memcmp(y.data(), y4.data() + at, y.size() * 4) == 0);
        at += y.size();
    }
    if (g_bad) { std::printf("FAIL %s, %d in: %d loads out of the matrix or not aligned\n", f.name, K, g_bad.exchange(0)); ++fails; }
}
template <int I> static void test_iq_format() {
    constexpr int TYPES[] = {16, 17, 18, 19, 21, 22, 29};
    const Format& f = IQ_FORMATS[I];
    CHECK(f.type == TYPES[I]);
    for (int K : {256, 768, 1536}) test_iq<TYPES[I], 0>(f, K);
    test_iq<TYPES[I], 3072>(f, 3072);
    test_iq<TYPES[I], 4096>(f, 4096);
}

// ---- the experts: T rows with `used` picks each, some not there, those there anywhere in memory
static const Format TQ_FORMATS[] = {{144, 128, 34, "TQ2_T"}, {145, 128, 26, "TQK6"}, {146, 128, 30, "TQK7"}, {150, 128, 22, "TQK5"},
                                    {151, 128, 18, "TQK4"}};
template <class F, int K, int R, int P, bool OWN> static void test_experts(const Format& f) {
    constexpr int T = 2, used = 5, W = 3, N = 24, HOLD = 4;
    const size_t off = 2 * F::BYTES, slot = off + row_bytes(f, K) * N;   // (a multiple of 2, as the slots are)
    Vec<uint8_t> all(slot * HOLD);
    std::vector<Vec<uint8_t>> w;
    for (int i = 0; i < HOLD; ++i) {
        w.push_back(matrix(f, K, N));
        std::copy(w[i].begin(), w[i].end(), all.begin() + (long) (i * slot + off));
    }
    const int pick[T * used] = {2, -1, 0, 3, -1, -1, -1, 1, 2, -1};
    std::vector<const unsigned char*> at;
    for (int p : pick) at.push_back(p < 0 ? nullptr : all.data() + p * slot);
    const int rows = OWN ? T * used : T;
    const auto x = rounded(rnd((size_t) rows * K));
    Vec<float> y((size_t) T * used * N, 1e30f);
    g_lo = all.data();
    g_hi = all.data() + all.size();
    launch(2, T, W * 32, [&] { k_expert_rows<F, K, R, P, W, OWN>(at.data(), off, used, x.q.data(), x.s.data(), g_tables.data(), N, y.data(), 1); });
    for (int i = 0; i < T * used; ++i) {
        const Vec<float> got(y.begin() + (long) i * N, y.begin() + (long) (i + 1) * N);
        if (pick[i] < 0) {
            CHECK(std::all_of(got.begin(), got.end(), [](float v) { return v == 1e30f; }));
            continue;
        }
        const int r = OWN ? i : i / used;
        const Rounded mine{Vec<int8_t>(x.q.begin() + (long) r * K, x.q.begin() + (long) (r + 1) * K),
                           Vec<float2>(x.s.begin() + (long) r * (K / 32), x.s.begin() + (long) (r + 1) * (K / 32))};
        const double e = worst(f, w[pick[i]], mine, got, K, N, 1);
        if (!(e < 1e-6)) { std::printf("FAIL %s, %d in, pick %d: %.2g off\n", f.name, K, i, e); ++fails; }
    }
    if (g_bad) { std::printf("FAIL %s, %d in: %d loads out of the experts or not aligned\n", f.name, K, g_bad.exchange(0)); ++fails; }
}
// k_expert_union against k_expert_rows: the same bits, some experts picked by several rows, nothing written for those not there
template <class F, int K, int R, int P, bool OWN> static void test_union(const Format& f) {
    constexpr int T = 3, used = 5, W = 3, N = 12, HOLD = 5;
    const size_t off = 2 * F::BYTES, slot = off + row_bytes(f, K) * N;
    Vec<uint8_t> all(slot * HOLD);
    for (int i = 0; i < HOLD; ++i) {
        const auto w = matrix(f, K, N);
        std::copy(w.begin(), w.end(), all.begin() + (long) (i * slot + off));
    }
    const int picks[][T * used] = {{2, -1, 0, 3, -1, -1, 0, 1, 2, -1, 4, 0, -1, -1, 1}, {-1, -1, -1, -1, -1, 3, -1, -1, 1, -1, 1, -1, -1, -1, 3}};
    const auto x = rounded(rnd((size_t) T * used * K));
    g_lo = all.data();
    g_hi = all.data() + all.size();
    for (const auto& pick : picks) {
        std::vector<const unsigned char*> at;
        for (int p : pick) at.push_back(p < 0 ? nullptr : all.data() + p * slot);
        Vec<float> y((size_t) T * used * N, 1e30f), one(y);
        launch(2, 1, W * 32, [&] { k_expert_union<F, K, R, P, W, OWN>(at.data(), off, used, T, x.q.data(), x.s.data(), g_tables.data(), N, y.data()); });
        launch(2, T, W * 32, [&] { k_expert_rows<F, K, R, P, W, OWN>(at.data(), off, used, x.q.data(), x.s.data(), g_tables.data(), N, one.data(), 1); });
        CHECK(same(y, one, y.size()));
    }
    if (g_bad) { std::printf("FAIL %s, %d in: %d loads out of the experts or not aligned\n", f.name, K, g_bad.exchange(0)); ++fails; }
}
// k_expert_cols against k_expert_rows: the same bits, the experts anywhere, 1 to 8 rows each, x's rows picked or in order
template <class F, int K, int R, int P> static void test_cols(const Format& f) {
    constexpr int N = 24, HOLD = 3, X = 5, W = 3;
    const size_t slot = row_bytes(f, K) * N;
    Vec<uint8_t> all(slot * HOLD);
    for (int i = 0; i < HOLD; ++i) {
        const auto w = matrix(f, K, N);
        std::copy(w.begin(), w.end(), all.begin() + (long) (i * slot));
    }
    ExpertSet set{};
    const int which[] = {1, 0, 2, 0}, rows[] = {1, 8, 3, 2};
    for (int i = 0; i < 4; ++i) {
        set.w[i] = all.data() + which[i] * slot;
        set.first[i + 1] = set.first[i] + rows[i];
        ++set.n;
    }
    const int M = set.first[set.n];
    std::vector<int> pick(M);
    for (int& p : pick) p = (int) (rng() % X);
    for (const bool picked : {true, false}) {
        const auto x = rounded(rnd((size_t) (picked ? X : M) * K));
        Vec<float> y((size_t) M * N, 1e30f), one((size_t) M * N, 1e30f);
        g_lo = all.data();
        g_hi = all.data() + all.size();
        launch(2, 1, W * 32, [&] { k_expert_cols<F, K, R, P, W>(set, x.q.data(), x.s.data(), picked ? pick.data() : nullptr, g_tables.data(), N, y.data()); });
        for (int i = 0; i < set.n; ++i)
            for (int r = set.first[i]; r < set.first[i + 1]; ++r) {
                const unsigned char* at = set.w[i];
                const int xr = picked ? pick[r] : r;
                launch(1, 1, W * 32, [&] { k_expert_rows<F, K, R, P, W, true>(&at, 0, 1, x.q.data() + (size_t) xr * K, x.s.data() + (size_t) xr * (K / 32), g_tables.data(), N, one.data() + (size_t) r * N, 1); });
            }
        CHECK(same(y, one, (size_t) M * N));
    }
    if (g_bad) { std::printf("FAIL %s, %d in: %d loads out of the experts or not aligned\n", f.name, K, g_bad.exchange(0)); ++fails; }
}
// matrices as Q8_0: every weight and scale, nothing written past them
template <class F> static void test_q8(const Format& f) {
    constexpr int N = 3 * 512, M = 3, W = 3;
    const size_t row = (size_t) N / 32 * 34, stride = row + 32;
    Vec<uint8_t> all(row_bytes(f, N) * M);
    for (size_t b = 0; b < all.size();) {
        const auto w = matrix(f, N, 1);
        std::copy(w.begin(), w.end(), all.begin() + (long) b);
        b += w.size();
    }
    ExpertQ8 set{};
    set.n = M;
    for (int i = 0; i < M; ++i) set.w[i] = all.data() + row_bytes(f, N) * (size_t) (M - 1 - i);
    Vec<uint8_t> y(stride * M, 0xA5);
    g_lo = all.data();
    g_hi = all.data() + all.size();
    launch(2, 1, W * 32, [&] { k_expert_q8<F, W>(set, y.data(), stride, N / 512); });
    bool ok = true;
    std::vector<float> want(N);
    for (int i = 0; i < M; ++i) {
        CHECK(dequant(f, set.w[i], N, want.data()));
        for (int b = 0; b < N / 32; ++b) {
            const uint8_t* p = y.data() + (size_t) i * stride + (size_t) b * 34;
            const uint8_t* at = set.w[i] + b / 4 * f.bytes;
            const float s = f.type == 39 ? std::ldexp(1.0f, at[b % 4 * 17] - 128) : rd_half(at) * TQ_LUT_I8_SCALE;
            ok &= rd16(p) == __float2half(s).b;
            for (int j = 0; j < 32; ++j) ok &= std::fabs((float) (int8_t) p[2 + j] * s - want[(size_t) b * 32 + j]) <= 1e-3f * std::fabs(s);
        }
        for (size_t j = row; j < stride; ++j) ok &= y[(size_t) i * stride + j] == 0xA5;
    }
    if (!ok) { std::printf("FAIL %s as Q8_0\n", f.name); ++fails; }
    if (g_bad) { std::printf("FAIL %s as Q8_0: %d loads out of the matrices or not aligned\n", f.name, g_bad.exchange(0)); ++fails; }
}
// an IQ matrix's weights w as TileIq has them: multiples of a 127th of the largest its 128 could be
template <int T> static void tile_weights(const uint8_t* p, size_t n, float* w) {
    using F = TrunkIq<T>;
    for (size_t b = 0; b < n / 128; ++b) {
        const uint8_t* at = p + b / 2 * F::BYTES;
        const int h = (int) (b % 2);
        const auto word = [&](int o) { return at[o] | at[o + 1] << 8; };
        int half = word(0), top = 0;
        if (F::M1) half = word(48) >> 12 | (word(50) >> 12) << 4 | (word(52) >> 12) << 8 | (word(54) >> 12) << 12;
        for (int g = 0; g < 8; ++g)
            top = std::max(top, F::XXS ? at[2 + h * 32 + g / 2 * 8 + 7] >> 4
                              : F::S1  ? word(34 + h * 8 + g / 2 * 2) >> 12 & 7
                              : F::M1  ? word(48 + h * 4 + g / 4 * 2) >> 3 * (g % 4) & 7
                                       : at[(F::XS ? 66 : 74) + h * 4 + g / 2] >> 4 * (g % 2) & 15);
        const double unit = std::fabs(__half2float({(uint16_t) half})) / 8 * (F::ONE ? 9 : 43) * (2 * top + 1) / 127;
        for (int i = 0; i < 128; ++i) w[b * 128 + i] = (float) (std::nearbyint(w[b * 128 + i] / unit) * unit);
    }
}
template <class F> constexpr int IQ_TYPE = 0;
template <int T> constexpr int IQ_TYPE<TileIq<T>> = T;
// k_expert_tiles: 128 rows of x and fewer, two experts, the products with the matrices' floats, or activated and rounded
template <class F, int K, int N, bool ACT> static void test_tiles(const Format& f) {
    constexpr bool IQ = IQ_TYPE<F> != 0;
    constexpr int X = 5;
    const int rows[] = {ACT ? 45 : 130, 3};
    const size_t slot = row_bytes(f, K) * N;
    Vec<uint8_t> all(slot * 2);
    for (size_t b = 0; b < all.size(); b += slot) {
        const auto w = matrix(f, K, N);
        std::copy(w.begin(), w.end(), all.begin() + (long) b);
    }
    TileSet set{};
    int units = 0, M = 0;
    for (int e = 0; e < 2; ++e) {
        set.w[e] = all.data() + (size_t) (1 - e) * slot;
        for (int r = 0; r < rows[e]; r += TILE_ROWS) set.u[units++] = {e, M + r, std::min(TILE_ROWS, rows[e] - r)};
        M += rows[e];
    }
    std::vector<int> pick(M);
    for (int& p : pick) p = (int) (rng() % X);
    const auto x = rnd((size_t) X * K);
    Vec<int8_t> q((size_t) X * K);
    Vec<float> s((size_t) X * (K / 128)), y((size_t) M * N, 1e30f), ys((size_t) M * (N / 128), 1e30f), signs(N);
    for (float& g : signs) g = !IQ && rng() & 1 ? -1.0f : 1.0f;
    launch((X * (K / 128) + 7) / 8, 1, 256, [&] { k_tile_quant<false>(x.data(), q.data(), s.data(), X * (K / 128)); });
    Vec<int8_t> yq((size_t) M * N, 99);
    g_lo = all.data();
    g_hi = all.data() + all.size();
    void* out = ACT ? (void*) yq.data() : (void*) y.data();
    launch(units * (N / TILE_OUT), 1, TILE_WARPS * 32, [&] {
        if constexpr (IQ) k_expert_iq_tiles<F, K, N, ACT>(set, q.data(), s.data(), pick.data(), g_tables.data(), out, ys.data());
        else k_expert_tiles<F, K, N, ACT>(set, q.data(), s.data(), pick.data(), signs.data(), out, ys.data());
    });
    std::vector<float> w((size_t) N * K);
    bool ok = true;
    for (int e = 0, r0 = 0; e < 2; r0 += rows[e++]) {
        CHECK(dequant(f, set.w[e], (size_t) N * K, w.data()));
        if constexpr (IQ) tile_weights<IQ_TYPE<F>>(set.w[e], w.size(), w.data());
        std::vector<std::vector<float>> want(X);
        for (int i = 0; i < X; ++i) {
            auto& h = want[i];
            h.resize(N);
            for (int n = 0; n < N; ++n) {
                double a = 0;
                for (int k = 0; k < K; ++k) a += (double) w[(size_t) n * K + k] * q[(size_t) i * K + k] * s[(size_t) i * (K / 128) + k / 128];
                h[n] = (float) a;
            }
            if (!ACT) continue;
            for (float& v : h) v = std::max(16.0f * std::tanh(v / 16.0f), 0.0f), v *= v;
            if (!IQ) strata::hadamard128(h.data(), signs.data(), N);
        }
        for (int r = r0; r < r0 + rows[e]; ++r)
            for (int b = 0; b < N / 128; ++b) {
                const float* h = want[pick[r]].data() + b * 128;
                float top = 0;
                for (int i = 0; i < 128; ++i) top = std::max(top, std::fabs(h[i]));
                for (int i = 0; i < 128; ++i) {
                    const size_t at = (size_t) r * N + b * 128 + i;
                    if (ACT) ok &= std::fabs(yq[at] * ys[(size_t) r * (N / 128) + b] - h[i]) <= 0.52f * top / 127.0f;
                    else ok &= std::fabs(y[at] - h[i]) <= 1e-5f * top + 1e-6f;
                }
                if (ACT) ok &= std::fabs(ys[(size_t) r * (N / 128) + b] * 127.0f - top) <= 1e-4f * top;
            }
    }
    if (!ok) { std::printf("FAIL %s on the tensor cores, %d in\n", f.name, K); ++fails; }
    if (g_bad) { std::printf("FAIL %s on the tensor cores, %d in: %d loads out of the experts or not aligned\n", f.name, K, g_bad.exchange(0)); ++fails; }
}
// k_dense_tiles: two matrices, some rows of x more than a tile has.  A weight moves by half a 127th of the largest its groups' codes
// can say, or less: the sums by what so many roundings add up to
template <class F> static void test_dense(const Format& f, int K) {
    const int T = 131, Ns[] = {512, 256};
    CHECK(F::TYPE == f.type && F::row_bytes(K) == row_bytes(f, K));
    const auto all_w = matrix(f, K, Ns[0] + Ns[1]);
    const uint8_t* w[] = {all_w.data(), all_w.data() + row_bytes(f, K) * Ns[0]};
    std::vector<Vec<float>> y;
    DenseSet set{};
    int parts = 0;
    for (int i = 0; i < 2; ++i) y.emplace_back((size_t) T * Ns[i], 1e30f);
    for (int i = 0; i < 2; ++i) set.m[i] = {w[i], y[i].data(), Ns[i], parts += Ns[i] / TILE_OUT};
    const auto x = rnd((size_t) T * K);
    Vec<int8_t> q((size_t) T * K);
    Vec<float> s((size_t) T * (K / 128));
    launch((T * (K / 128) + 7) / 8, 1, 256, [&] { k_tile_quant<false>(x.data(), q.data(), s.data(), T * (K / 128)); });
    CHECK((int) sizeof cpu_shared >= DENSE_TILE_BYTES<F>);
    g_lo = all_w.data();
    g_hi = all_w.data() + all_w.size();
    launch(parts * ((T + F::ROWS - 1) / F::ROWS), 1, TILE_WARPS * 32, [&] { k_dense_tiles<F>(set, q.data(), s.data(), g_tables.data(), K, T); });
    double worst = 0, all = 0;
    for (int i = 0; i < 2; ++i) {
        std::vector<float> v((size_t) Ns[i] * K);
        CHECK(dequant(f, w[i], v.size(), v.data()));
        if constexpr (IQ_TYPE<F> != 0) tile_weights<IQ_TYPE<F>>(w[i], v.size(), v.data());   // (what it reads, to the bit)
        for (int t = 0; t < T; ++t)
            for (int n = 0; n < Ns[i]; ++n) {
                double sum = 0, off = 0;
                for (int b = 0; b < K; b += 128) {
                    const float *r = &v[(size_t) n * K + b], d = s[(size_t) t * (K / 128) + b / 128];
                    double top = 0, xx = 0;
                    for (int k = 0; k < 128; ++k) {
                        const double c = q[(size_t) t * K + b + k] * d;
                        top = std::max(top, (double) std::fabs(r[k]));
                        sum += r[k] * c;
                        xx += c * c;
                    }
                    off += xx * top * top / (127.0 * 127.0 * 12.0);
                }
                const double e = (y[i][(size_t) t * Ns[i] + n] - sum) / std::sqrt(off);
                worst = std::max(worst, std::fabs(e));
                all += e * e;
            }
    }
    all = std::sqrt(all / (T * (Ns[0] + Ns[1])));
    if (!(worst < 7 && all < 1.2)) { std::printf("FAIL %s, %d in, on the tensor cores: %.1f roundings off, %.2f in the middle\n", f.name, K, worst, all); ++fails; }
    if (g_bad) { std::printf("FAIL %s on the tensor cores, %d in: %d loads out of the matrices or not aligned\n", f.name, K, g_bad.exchange(0)); ++fails; }
}
template <class F> static void test_expert_format(const Format& f) {
    CHECK(F::BYTES == f.bytes && F::BLOCK == f.per);
    test_experts<F, 768, 4, 3, false>(f);
    test_experts<F, 4096, 1, F::TRELLIS ? 4 : 2, true>(f);
    if (f.type == 19 || f.type == 39 || f.type == 144) {   // (a format of each kind: the walk is the same)
        test_union<F, 768, 4, 3, false>(f);
        test_union<F, 4096, 1, F::TRELLIS ? 4 : 2, true>(f);
    }
    test_cols<F, 768, 4, 3>(f);
    test_cols<F, 4096, 1, F::TRELLIS ? 4 : 2>(f);
    if constexpr (F::BLOCK == 128) test_q8<F>(f);
    if constexpr (F::TRELLIS) {
        test_tiles<F, 768, 512, true>(f);
        if (F::K >= 7) test_tiles<F, 1024, 256, false>(f);
    }
}
static void test_hidden() {
    const int F = 512, n = 3;
    const auto x = rnd((size_t) n * F);
    Vec<float> signs(F);
    for (float& s : signs) s = rng() & 1 ? 1.0f : -1.0f;
    const unsigned char any = 0;
    const unsigned char* at[n] = {&any, nullptr, &any};
    for (const float* sg : {(const float*) nullptr, (const float*) signs.data()}) {
        Vec<float> h(x.size());
        for (size_t i = 0; i < h.size(); ++i) {
            const float c = std::max(16.0f * tanhf(x[i] * (1.0f / 16.0f)), 0.0f);
            h[i] = c * c * (sg ? sg[i % F] : 1.0f);
        }
        for (size_t p = 0; sg && p < h.size(); p += 128) {
            for (int o = 1; o < 128; o *= 2)
                for (int i = 0; i < 128; ++i)
                    if (!(i & o)) {
                        const float a = h[p + i], b = h[p + i + o];
                        h[p + i] = a + b;
                        h[p + i + o] = a - b;
                    }
            for (int i = 0; i < 128; ++i) h[p + i] *= 0.08838834764831845f;
        }
        Vec<int8_t> q(x.size(), 99);
        Vec<float2> s(x.size() / 32, float2{-1.0f, -1.0f});
        launch(2, 1, 256, [&] { k_expert_hidden(at, x.data(), sg, q.data(), s.data(), F, n); });
        bool ok = true;
        for (size_t b = 0; b < s.size(); ++b) {
            if ((int) (b * 32 / F) == 1) {
                ok &= s[b].x == -1.0f && q[b * 32] == 99 && q[b * 32 + 31] == 99;
                continue;
            }
            float am = 0;
            for (int i = 0; i < 32; ++i) am = std::max(am, std::fabs(h[b * 32 + i]));
            ok &= std::fabs(s[b].x - am / 127.0f) <= 1e-5f * am;
            for (int i = 0; i < 32; ++i) ok &= std::fabs(q[b * 32 + i] * (am / 127.0f) - h[b * 32 + i]) <= 0.501f * am / 127.0f;
        }
        CHECK(ok);
        for (const bool sums : {false, true}) {   // (the same for MMQ, every row)
            Vec<MmqBlock> y(x.size() / 128);
            const auto run = [&] { sums ? k_hidden_mmq<true>(x.data(), sg, y.data(), F, n) : k_hidden_mmq<false>(x.data(), sg, y.data(), F, n); };
            launch(2, 1, 256, run);
            ok = true;
            for (size_t b = 0; b < s.size(); ++b) {
                const int r = (int) (b * 32 / F), c = (int) (b * 32 % F / 128), g = (int) (b % 4);
                const MmqBlock& m = y[(size_t) c * n + r];
                float am = 0, sum = 0;
                for (int i = 0; i < 32; ++i) am = std::max(am, std::fabs(h[b * 32 + i])), sum += h[b * 32 + i];
                const float d = sums ? __half2float({(uint16_t) m.d[g]}) : __uint_as_float(m.d[g]);
                ok &= std::fabs(d - am / 127.0f) <= (sums ? 1e-3f : 1e-5f) * am;
                if (sums) ok &= std::fabs(__half2float({(uint16_t) (m.d[g] >> 16)}) - sum) <= 1e-3f * (32 * am);
                for (int i = 0; i < 32; ++i) ok &= std::fabs(m.q[g * 32 + i] * (am / 127.0f) - h[b * 32 + i]) <= 0.501f * am / 127.0f;
            }
            CHECK(ok);
        }
    }
}

int main(int argc, char** argv) {
    const int only = argc > 1 ? std::atoi(argv[1]) : 0;   // (1, 2, 3: a part of the test, to run them at once)
    if (only == 0 || only == 3) {
        test_expert_format<ExpertTq<144>>(TQ_FORMATS[0]);
        test_expert_format<ExpertTq<145>>(TQ_FORMATS[1]);
        test_expert_format<ExpertTq<146>>(TQ_FORMATS[2]);
        test_expert_format<ExpertTq<150>>(TQ_FORMATS[3]);
        test_expert_format<ExpertTq<151>>(TQ_FORMATS[4]);
        test_expert_format<ExpertMx>({39, 128, 68, "MXFP4"});
        test_expert_format<ExpertIq<16>>(IQ_FORMATS[0]);
        test_tiles<TileIq<16>, 768, 512, true>(IQ_FORMATS[0]);
        test_tiles<TileIq<16>, 1024, 256, false>(IQ_FORMATS[0]);
        test_expert_format<ExpertIq<17>>(IQ_FORMATS[1]);
        test_tiles<TileIq<17>, 768, 512, true>(IQ_FORMATS[1]);
        test_tiles<TileIq<17>, 1024, 256, false>(IQ_FORMATS[1]);
        test_expert_format<ExpertIq<18>>(IQ_FORMATS[2]);
        test_expert_format<ExpertIq<19>>(IQ_FORMATS[3]);
        test_tiles<TileIq<19>, 768, 512, true>(IQ_FORMATS[3]);
        test_tiles<TileIq<19>, 1024, 256, false>(IQ_FORMATS[3]);
        test_expert_format<ExpertIq<21>>(IQ_FORMATS[4]);
        test_expert_format<ExpertIq<22>>(IQ_FORMATS[5]);
        test_tiles<TileIq<22>, 768, 512, true>(IQ_FORMATS[5]);
        test_tiles<TileIq<22>, 1024, 256, false>(IQ_FORMATS[5]);
        test_expert_format<ExpertIq<29>>(IQ_FORMATS[6]);
        test_tiles<TileIq<29>, 768, 512, true>(IQ_FORMATS[6]);
        test_tiles<TileIq<29>, 1024, 256, false>(IQ_FORMATS[6]);
        test_hidden();
    }
    if (only == 0 || only == 2) {
        CHECK(g_tables.size() == IQ_WORDS);
        test_iq_format<0>();
        test_iq_format<1>();
        test_iq_format<2>();
        test_iq_format<3>();
        test_iq_format<4>();
        test_iq_format<5>();
        test_iq_format<6>();
    }
    if (only == 0 || only == 1) {
        test_quant();
        test_format<TrunkQ45<false>>(FORMATS[0], "Q4_K", false);
        test_format<TrunkQ45<true>>(FORMATS[1], "Q5_K", false);
        test_format<TrunkQ6>(FORMATS[2], "Q6_K", false);
        test_format<TrunkQ6Laid>(FORMATS[2], "Q6_K laid out", true);
        test_format<TrunkQ8>(FORMATS[3], "Q8_0", false);
        test_format<TrunkQ50>(FORMATS[4], "Q5_0", false);
        test_format<TrunkIQ4>(FORMATS[5], "IQ4_XS", false);
        test_dense<TileQ4>(FORMATS[0], 512);
        test_dense<TileQ5>(FORMATS[1], 512);
        test_dense<TileQ6>(FORMATS[2], 768);
        test_dense<TileQ8>(FORMATS[3], 768);
        test_dense<TileIq<29>>(IQ_FORMATS[6], 768);
        test_head<HeadQ6, 1>(40);
        test_head<HeadQ6, 3>(40);
        test_head<HeadQ6, 2>(32 * 21);
        test_head<HeadQ5, 1>(40);
        test_head<HeadQ5, 4>(40);
        test_many<1>();
        test_many<3>();
    }
    std::printf(fails ? "%d FAILED\n" : "nemochonk_trunk_kernels_test: ok\n", fails);
    return fails ? 1 : 0;
}
