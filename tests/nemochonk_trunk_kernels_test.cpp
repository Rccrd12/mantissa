// nemochonk_trunk_kernels_test.cpp - the products with the matrices that stay on the GPU (src/nemochonk/trunk_kernels.cuh) on
// the CPU (cuda_on_cpu.hpp): every format against its dequantizer (src/moe/cpu_lane.cpp's) in double, the same bits for 1 to 4
// rows and alone or with other matrices, every load of weights aligned and inside the matrix.  No GPU needed.
#include "cuda_on_cpu.hpp"

static const uint8_t *g_lo, *g_hi;   // the matrices in use
static std::atomic<int> g_bad{0};
#define CPU_LOAD_CHECK(p, n) \
    do {                     \
        if ((p) < g_lo || (p) + (n) > g_hi || reinterpret_cast<uintptr_t>(p) % (n)) ++g_bad; \
    } while (0)
#include "trunk_kernels.cuh"
#include "strata/moe/cpu_lane.hpp"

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
static size_t row_bytes(const Format& f, int K) { return (size_t) K / f.per * f.bytes; }
// random codes with halves of a sensible size
static Vec<uint8_t> matrix(const Format& f, int K, int N) {
    Vec<uint8_t> w(row_bytes(f, K) * N);
    for (auto& b : w) b = (uint8_t) rng();
    const auto half = [&](uint8_t* p) {
        const uint16_t h = (uint16_t) ((rng() & 1) << 15 | (6 + rng() % 4) << 10 | (rng() & 1023));
        std::memcpy(p, &h, 2);
    };
    for (size_t b = 0; b < w.size(); b += f.bytes) {
        if (f.type == 14) half(&w[b + 208]);
        else half(&w[b]);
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
    launch((N + R * W - 1) / (R * W), 1, W * 32, [&] { k_trunk<F, NC, R, W, U>(TrunkX{x.q.data(), x.s.data(), K}, w.data(), N, y.data()); });
    return y;
}
template <class F, int NC> static Vec<float> product(const Rounded& x, const Vec<uint8_t>& w, int K, int N) {
    constexpr TrunkShape h = NC == 1 ? TrunkShapes<F>::one : TrunkShapes<F>::more;
    return product<F, NC, h.R, h.W, h.U>(x, w, K, N);
}
static bool same(const Vec<float>& a, const Vec<float>& b, size_t n) { return std::memcmp(a.data(), b.data(), n * 4) == 0; }

// y against the dequantized matrix times the rounded activations, relative to the sum's terms
static double worst(const Format& f, const Vec<uint8_t>& w, const Rounded& x, const Vec<float>& y, int K, int N, int T) {
    double worst = 0;
    std::vector<float> row(K);
    for (int n = 0; n < N; ++n) {
        if (!g4cpu::dequant_row(f.type, w.data() + n * row_bytes(f, K), K, row.data())) return 1e9;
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
    launch(end, 1, MANY_W * 32, [&] { k_trunk_many<NC>(TrunkX{r.q.data(), r.s.data(), K}, g); });
    CHECK(same(y[0], product<TrunkQ45<false>, NC>(r, w[0], K, N[0]), y[0].size()));
    CHECK(same(y[1], product<TrunkQ45<true>, NC>(r, w[1], K, N[1]), y[1].size()));
    CHECK(same(y[2], product<TrunkQ6, NC>(r, w[2], K, N[2]), y[2].size()));
    CHECK(same(y[3], product<TrunkQ8, NC>(r, w[3], K, N[3]), y[3].size()));
    CHECK(same(y[4], product<TrunkQ50, NC>(r, w[4], K, N[4]), y[4].size()));
    CHECK(same(y[5], product<TrunkIQ4, NC>(r, w[5], K, N[5]), y[5].size()));
    CHECK(g_bad.exchange(0) == 0);
}

int main() {
    test_quant();
    test_format<TrunkQ45<false>>(FORMATS[0], "Q4_K", false);
    test_format<TrunkQ45<true>>(FORMATS[1], "Q5_K", false);
    test_format<TrunkQ6>(FORMATS[2], "Q6_K", false);
    test_format<TrunkQ6Laid>(FORMATS[2], "Q6_K laid out", true);
    test_format<TrunkQ8>(FORMATS[3], "Q8_0", false);
    test_format<TrunkQ50>(FORMATS[4], "Q5_0", false);
    test_format<TrunkIQ4>(FORMATS[5], "IQ4_XS", false);
    test_many<1>();
    test_many<3>();
    std::printf(fails ? "%d FAILED\n" : "nemochonk_trunk_kernels_test: ok\n", fails);
    return fails ? 1 : 0;
}
