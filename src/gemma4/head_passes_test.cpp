// head_passes_test.cpp - the vocabulary's matrix in two passes (head_passes.cuh) on the CPU (tests/cuda_on_cpu.hpp): every word
// asked for has the bits of native_mmvq's sum over its 128 threads, `want` words or more are kept with the best 64 among
// them, the counts are 0 again for the next call, and a row read back is the file's.  No GPU needed.
#include "cuda_on_cpu.hpp"

#define STRATA_PDL_ENTRY()
#define HEAD_SHARED(name) uint4* name = cpu_shared
#include "head_passes.cuh"

using namespace g4hd;

static int fails = 0;
#define CHECK(x)                                                              \
    do {                                                                      \
        if (!(x)) { std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #x); ++fails; } \
    } while (0)

static std::mt19937 rng(7);
template <class T> struct Wide {   // (cudaMalloc's alignment)
    using value_type = T;
    Wide() = default;
    template <class U> Wide(const Wide<U>&) {}
    T* allocate(size_t n) { return static_cast<T*>(::operator new(n * sizeof(T), std::align_val_t(256))); }
    void deallocate(T* p, size_t) { ::operator delete(p, std::align_val_t(256)); }
    template <class U> bool operator==(const Wide<U>&) const { return true; }
};
template <class T> using Vec = std::vector<T, Wide<T>>;

static float half_at(const uint8_t* p) { __half h; std::memcpy(&h, p, 2); return __half2float(h); }
static uint32_t u32(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
static void put_half(uint8_t* p, float v) { const __half h = __float2half(v); std::memcpy(p, &h, 2); }

// 256 weights near a normal distribution, as a quantizer leaves them
template <class F> static void block(uint8_t* b) {
    std::normal_distribution<float> nd;
    const auto code = [&](float mid, float dev, int top) { return (int) std::clamp(std::lround(mid + dev * nd(rng)), 0l, (long) top); };
    std::memset(b, 0, F::BYTES);
    if constexpr (F::TYPE == 2)
        for (int g = 0; g < 8; ++g) {
            put_half(b + 18 * g, 8e-3f * (1.0f + (float) (rng() % 100) / 100.0f) * (rng() % 2 ? 1.0f : -1.0f));
            for (int i = 0; i < 32; ++i) b[18 * g + 2 + (i & 15)] |= (uint8_t) (code(7.5f, 3.4f, 15) << (4 * (i >> 4)));
        }
    else if constexpr (F::TYPE == 8)
        for (int g = 0; g < 8; ++g) {
            put_half(b + 34 * g, 1e-3f * (1.0f + (float) (rng() % 100) / 100.0f));
            for (int i = 0; i < 32; ++i) b[34 * g + 2 + i] = (uint8_t) (code(127.5f, 55.0f, 255) - 128);
        }
    else if constexpr (F::TYPE == 14) {
        for (int g = 0; g < 8; ++g)
            for (int i = 0; i < 32; ++i) {
                const int q = code(32.0f, 13.0f, 63);
                b[64 * (g >> 2) + 32 * (g & 1) + i] |= (uint8_t) ((q & 15) << (4 * ((g >> 1) & 1)));
                b[128 + 32 * (g >> 2) + i] |= (uint8_t) ((q >> 4) << (2 * (g & 3)));
            }
        for (int k = 0; k < 16; ++k) b[192 + k] = (uint8_t) (int8_t) ((int) (rng() % 100 + 28) * (rng() % 2 ? 1 : -1));
        put_half(b + 208, 7e-5f);
    } else {
        put_half(b, 2e-4f);
        put_half(b + 2, 3e-3f);
        for (int k = 4; k < 16; ++k) b[k] = (uint8_t) rng();
        for (int g = 0; g < 8; ++g)
            for (int i = 0; i < 32; ++i) {
                const int q = code(15.5f, 7.0f, 31);
                b[48 + 32 * (g >> 1) + i] |= (uint8_t) ((q & 15) << (4 * (g & 1)));
                b[16 + i] |= (uint8_t) ((q >> 4) << g);
            }
    }
}

// native_mmvq's product of a row in the file's layout, thread by thread: small_q8_dot, q5_q8_dot and q6_q8_dot as they are
template <class F> static float thread_dot(const uint8_t* row, const Q81* x, int nsb, int tid) {
    float acc = 0.0f;
    const auto word = [&](int g, int k) { return (int) x[g].q[k]; };
    if constexpr (F::TYPE == 2)
        for (int b = tid / 2; b < nsb * 8; b += 64) {
            const uint8_t* w = row + 18 * (size_t) b;
            const int k = 2 * (tid % 2);
            int s = 0;
            for (int i = 0; i < 2; ++i) {
                const uint32_t v = u32(w + 2 + 4 * (k + i));
                s = __dp4a((int) (v & 0x0f0f0f0fu), word(b, k + i), s);
                s = __dp4a((int) ((v >> 4) & 0x0f0f0f0fu), word(b, k + i + 4), s);
            }
            acc = fmaf(half_at(w), fmaf((float) s, __half2float(x[b].ds.x), -(4.0f * __half2float(x[b].ds.y))), acc);
        }
    else if constexpr (F::TYPE == 8)
        for (int b = tid / 4; b < nsb * 8; b += 32) {
            const uint8_t* w = row + 34 * (size_t) b;
            const int k = 2 * (tid % 4);
            const int s = __dp4a((int) u32(w + 2 + 4 * k + 4), word(b, k + 1), __dp4a((int) u32(w + 2 + 4 * k), word(b, k), 0));
            acc = fmaf(half_at(w) * __half2float(x[b].ds.x), (float) s, acc);
        }
    else if constexpr (F::TYPE == 14)
        for (int b = tid / 32; b < nsb; b += 4) {
            const uint8_t* w = row + (size_t) 210 * b;
            const int q = tid % 32, g = 4 * (q / 16) + (q % 16) / 8, at = 8 * (q / 16) + (q % 16) / 4;
            const uint32_t vl = u32(w + 4 * q), vh = u32(w + 128 + 4 * (8 * (q / 16) + q % 8)) >> (2 * ((q % 16) / 8));
            float s = 0.0f;
            for (int i = 0; i < 2; ++i) {
                int v = 0;
                for (int e = 0; e < 4; ++e) {
                    const int c = (int) ((vl >> (8 * e + 4 * i)) & 15) | (int) ((vh >> (8 * e + 4 * i)) & 3) << 4;
                    v |= ((c - 32) & 255) << (8 * e);
                }
                s = fmaf(__half2float(x[8 * b + g + 2 * i].ds.x), (float) (__dp4a(v, word(8 * b + g + 2 * i, q % 8), 0) * (int8_t) w[192 + at + 4 * i]), s);
            }
            acc = fmaf(half_at(w + 208), s, acc);
        }
    else
        for (int b = tid / 16; b < nsb; b += 8) {
            const uint8_t* w = row + (size_t) 176 * b;
            const int q = tid % 16, g = 2 * (q / 4);
            float sd = 0.0f, sm = 0.0f;
            for (int i = 0; i < 2; ++i) {
                int v[2] = {0, 0};
                for (int h = 0; h < 2; ++h)
                    for (int e = 0; e < 4; ++e) v[h] |= Q5::code(w, g + i, 16 * h + 4 * (q % 4) + e) << (8 * e);
                const auto six = [&](int from) {   // (the scales' 6 bits as ggml unpacks them)
                    const int j = g + i;
                    return j < 4 ? w[4 + from + j] & 63 : ((w[4 + 8 + j - 4] >> (from ? 4 : 0)) & 15) | (w[4 + from + j - 4] >> 6) << 4;
                };
                const int u0 = word(8 * b + g + i, q % 4), u1 = word(8 * b + g + i, q % 4 + 4);
                const float d8 = __half2float(x[8 * b + g + i].ds.x);
                sd = fmaf(d8, (float) (__dp4a(v[0], u0, __dp4a(v[1], u1, 0)) * six(0)), sd);
                sm = fmaf(d8, (float) (__dp4a(0x01010101, u0, __dp4a(0x01010101, u1, 0)) * six(4)), sm);
            }
            acc = acc + fmaf(half_at(w), sd, -(half_at(w + 2) * sm));
        }
    return acc;
}
template <class F> static float native(const uint8_t* row, const Q81* x, int nsb) {
    float v[32];
    for (int l = 0; l < 32; ++l) {
        v[l] = thread_dot<F>(row, x, nsb, l);
        for (int w = 1; w < 4; ++w) v[l] += thread_dot<F>(row, x, nsb, 32 * w + l);
    }
    for (int o = 16; o > 0; o >>= 1) {
        float u[32];
        for (int l = 0; l < 32; ++l) u[l] = v[l] + v[l ^ o];
        std::copy(u, u + 32, v);
    }
    return v[0];
}

template <class F, int NC> static void test(int nsb, int N, int want) {
    const size_t row = (size_t) nsb * F::BYTES;
    Vec<uint8_t> file(row * N);
    for (size_t b = 0; b < file.size(); b += F::BYTES) block<F>(file.data() + b);
    std::normal_distribution<float> nd;
    Vec<Q81> x((size_t) NC * nsb * 8);
    for (Q81& b : x) {
        b.ds.x = __float2half(0.01f + 0.02f * (float) (rng() % 100) / 100.0f);
        b.ds.y = {0x7E00};   // (a NaN: not to be read)
        for (uint32_t& w : b.q)
            for (int e = 0; w = e ? w : 0, e < 4; ++e) w |= (uint32_t) (uint8_t) (int8_t) std::clamp((int) (nd(rng) * 40.0f), -127, 127) << (8 * e);
        if (sums<F>()) {
            int sum = 0;
            for (uint32_t w : b.q) sum = __dp4a(0x01010101, (int) w, sum);
            b.ds.y = __float2half(__half2float(b.ds.x) * (float) sum);
        }
    }
    Vec<float> all((size_t) NC * N);
    for (int c = 0; c < NC; ++c)
        for (int r = 0; r < N; ++r) all[(size_t) c * N + r] = native<F>(file.data() + r * row, x.data() + (size_t) c * nsb * 8, nsb);

    Vec<uint8_t> tiles = file;
    CHECK(sizeof cpu_shared >= tile_bytes<F>(nsb) && sizeof cpu_shared >= rough_shared(NC, nsb) && sizeof cpu_shared >= exact_shared<F>(NC, nsb));
    CHECK(tile_bytes<F>(nsb) * (N / ROWS) == tiles.size());
    launch(N / ROWS, 1, 256, [&] { k_lay<F>((const uint4*) tiles.data(), (uint4*) tiles.data(), nsb); });
    Vec<uint32_t> count(COUNTS);
    const auto* w = (const uint4*) tiles.data();
    Vec<float> rough((size_t) NC * N, 1e30f);
    launch(2, 1, 256, [&] { k_rough<F, NC>(w, x.data(), nsb, N, rough.data(), count.data()); });
    CHECK(std::accumulate(count.begin(), count.end(), 0u) == (uint32_t) NC * N);
    const Vec<uint32_t> counted = count;
    for (const bool keep : {false, true})
        for (const int n : {want, N}) {
            Vec<float> y = rough;
            count = counted;
            launch(2, 1, 256, [&] { k_exact<F, NC>(w, x.data(), nsb, N, n, keep, y.data(), count.data()); });
            CHECK(std::all_of(count.begin(), count.end(), [](uint32_t v) { return v == 0; }));
            long kept = 0, other = 0, few = 0, lost = 0;
            double miss = 0, size = 0;
            for (int c = 0; c < NC; ++c) {
                const float *a = all.data() + (size_t) c * N, *o = y.data() + (size_t) c * N, *q = rough.data() + (size_t) c * N;
                std::vector<float> best(a, a + N);
                std::nth_element(best.begin(), best.begin() + 7, best.end(), std::greater<float>());
                long here = 0;
                for (int r = 0; r < N; ++r) {
                    miss += (q[r] - a[r]) * (double) (q[r] - a[r]);
                    size += a[r] * (double) a[r];
                    if (keep ? std::memcmp(o + r, q + r, 4) == 0 : o[r] == -INFINITY) { lost += a[r] >= best[7]; continue; }
                    ++here;
                    other += std::memcmp(o + r, a + r, 4) != 0;
                }
                kept += here;
                few += here < n;
            }
            const bool ok = other == 0 && few == 0 && lost == 0 && (n == N || kept < (long) NC * N) && miss < 0.2 * size;
            std::printf("type %2d, %4d wide, %d columns, %4d of %d words%s: %ld kept, %ld with other bits, %ld of the best 8 lost, "
                        "the rough scores off by %.2f%s\n", F::TYPE, nsb * 256, NC, n, N, keep ? ", the rough kept" : "", kept / NC, other, lost,
                        std::sqrt(miss / size), ok ? "" : "  <-- FAIL");
            fails += !ok;
        }
    if constexpr (F::TYPE == 8)
        for (const int tok : {0, 1, N / 2 + 5, N - 1}) {
            Vec<float> e((size_t) nsb * 256);
            launch(nsb, 1, 256, [&] { k_embed(w, nsb, &tok, nsb * 256, 3.0f, e.data()); });
            bool same = true;
            for (int i = 0; i < nsb * 256; ++i) {
                const uint8_t* b = file.data() + tok * row + 34 * (i / 32);
                same &= e[(size_t) i] == half_at(b) * (float) (int8_t) b[2 + i % 32] * 3.0f;
            }
            CHECK(same);
        }
}

int main() {
    test<Q8, 1>(11, 32 * 9, 64);
    test<Q8, 5>(11, 32 * 9, 64);
    test<Q8, 8>(4, 32 * 6, 40);
    test<Q6, 1>(8, 32 * 9, 64);
    test<Q6, 3>(11, 32 * 6, 40);
    test<Q6, 5>(8, 32 * 6, 40);
    test<Q5, 2>(8, 32 * 9, 64);
    test<Q5, 4>(11, 32 * 6, 40);
    test<Q4, 1>(4, 32 * 9, 64);
    test<Q4, 3>(8, 32 * 6, 40);
    test<Q4, 5>(11, 32 * 6, 40);
    std::printf(fails ? "%d FAILED\n" : "all passed\n", fails);
    return fails != 0;
}
