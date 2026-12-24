// nemochonk_prompt_kernels_test.cpp - the kernels a prompt runs in mantissa-nemochonk (src/nemochonk/prompt_kernels.cuh)
// on the CPU: a block's threads as threads of the host, a warp's shuffles and the block's barriers between them, against
// plain loops.  The recurrence and the routers have to give the bits of the kernels they replace, so theirs add in the
// same order.  No GPU needed.
#include <algorithm>
#include <barrier>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <random>
#include <thread>
#include <vector>

// ---- the little of CUDA those kernels use ----
#define __global__ static
#define __device__ static
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __shared__ static
#define __restrict__
struct float2 { float x, y; };
struct float4 { float x, y, z, w; };
struct uint2 { uint32_t x, y; };
struct uint4 { uint32_t x, y, z, w; };
struct __half { uint16_t b; };
struct __half2 { __half x, y; };
static float __half2float(__half h) {
    const int e = (h.b >> 10) & 31, m = h.b & 1023;
    const float v = e == 0 ? std::ldexp((float) m, -24) : std::ldexp((float) (m + 1024), e - 25);
    return h.b & 0x8000 ? -v : v;
}
static float2 __half22float2(__half2 h) { return {__half2float(h.x), __half2float(h.y)}; }
static float rsqrtf(float x) { return 1.0f / std::sqrt(x); }
using std::min;

struct Dim { int x = 0, y = 0; };
static thread_local Dim blockIdx, threadIdx;
struct Warp {
    explicit Warp(int n) : sync(n) {}
    std::barrier<> sync;
    float v[32] = {};
};
static thread_local Warp* t_warp;
static thread_local std::barrier<>* t_block;
static float __shfl_xor_sync(unsigned, float v, int o) {
    const int lane = threadIdx.x & 31;
    t_warp->v[lane] = v;
    t_warp->sync.arrive_and_wait();
    const float r = t_warp->v[lane ^ o];
    t_warp->sync.arrive_and_wait();
    return r;
}
static void __syncthreads() { t_block->arrive_and_wait(); }

// the kernel fn over a grid of blocks, one after another
static void launch(int gx, int gy, int threads, const std::function<void()>& fn) {
    for (int y = 0; y < gy; ++y)
        for (int x = 0; x < gx; ++x) {
            std::barrier<> block(threads);
            std::vector<std::unique_ptr<Warp>> warps;
            for (int w = 0; w < threads / 32; ++w) warps.push_back(std::make_unique<Warp>(32));
            std::vector<std::thread> th;
            for (int t = 0; t < threads; ++t)
                th.emplace_back([&, t, x, y] {
                    blockIdx = {x, y};
                    threadIdx = {t, 0};
                    t_warp = warps[(size_t) t / 32].get();
                    t_block = &block;
                    fn();
                    t_warp->sync.arrive_and_drop();
                    block.arrive_and_drop();
                });
            for (auto& t : th) t.join();
        }
}

#include "prompt_kernels.cuh"

static int fails = 0;
#define CHECK(x)                                                              \
    do {                                                                      \
        if (!(x)) { std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #x); ++fails; } \
    } while (0)

static std::mt19937 rng(7);
static std::vector<float> rnd(size_t n, float s = 1.0f) {
    std::normal_distribution<float> d(0.0f, s);
    std::vector<float> v(n);
    for (float& x : v) x = d(rng);
    return v;
}
static std::vector<__half> rnd_half(size_t n) {   // (values of 2^-4 .. 2, either sign)
    std::vector<__half> v(n);
    for (__half& h : v) h.b = (uint16_t) ((rng() & 1) << 15 | (11 + rng() % 5) << 10 | (rng() & 1023));
    return v;
}
static bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * 4) == 0;
}
static double worst(const std::vector<float>& a, const std::vector<float>& b) {
    double w = 0;
    for (size_t i = 0; i < a.size(); ++i) w = std::max(w, std::fabs((double) a[i] - b[i]) / (1e-3 + std::fabs((double) b[i])));
    return w;
}
// a warp's sum of v[0 .. 32), as warp_sum adds it
static float tree(const float* v) {
    float a[32];
    std::copy(v, v + 32, a);
    for (int o = 16; o > 0; o >>= 1)
        for (int l = 0; l < o; ++l) a[l] += a[l + o];
    return a[0];
}

// k_gdp, a token at a time: the same operations in the same order
static void ref_gdp(const float* mixed, const float* alpha, const float* beta, const float* dt_b, const float* a,
                    float decay_min, float* state, float* out, int H) {
    constexpr int DK = 128, DV = 64, R = 3;
    for (int h = 0; h < H; ++h) {
        float* S = state + (size_t) h * DK * DV;
        float u[4][DK];
        for (int k = 0; k < 4; ++k) {
            const float* x = mixed + (size_t) k * H * DK + h * DK;
            float r[4];
            for (int c = 0; c < 4; ++c) {
                float q[32];
                for (int i = 0; i < 32; ++i) q[i] = x[c * 32 + i] * x[c * 32 + i];
                r[c] = tree(q);
            }
            const float n = rsqrtf((r[0] + r[2]) + (r[1] + r[3]) + 1e-6f);
            for (int i = 0; i < DK; ++i) u[k][i] = x[i] * n;
        }
        const float y = alpha[h] + dt_b[h], sp = y > 20.0f ? y : log1pf(expf(y));
        float g = sp * a[h];
        if (decay_min < 0.0f) g = fminf(fmaxf(g, decay_min), 0.0f);
        const float decay = expf(g);
        for (int i = 0; i < DK * DV; ++i) S[i] *= decay;
        const auto column = [&](const float* v, int j) {
            float p[4] = {0, 0, 0, 0};
            for (int i = 0; i < DK; ++i) p[i & 3] += S[i * DV + j] * v[i];
            return (p[0] + p[1]) + (p[2] + p[3]);
        };
        for (int r = 0; r < R; ++r) {
            const float b = 1.0f / (1.0f + expf(-beta[r * H + h]));
            float delta[DV];
            for (int j = 0; j < DV; ++j)
                delta[j] = (mixed[(size_t) H * DK * (1 + R) + r * H * DV + h * DV + j] - column(u[1 + r], j)) * b;
            for (int i = 0; i < DK; ++i)
                for (int j = 0; j < DV; ++j) S[i * DV + j] += u[1 + r][i] * delta[j];
        }
        for (int j = 0; j < DV; ++j) out[h * DV + j] = column(u[0], j) * rsqrtf((float) DK);
    }
}

static void test_gdp() {
    constexpr int DK = 128, DV = 64, R = 3;
    const int H = 2, T = 3, C = H * DK + R * H * (DK + DV), na = H + 1, nb = R * H + 2;   // (rows wider than used)
    auto mixed = rnd((size_t) T * C), alpha = rnd((size_t) T * na, 3.0f), beta = rnd((size_t) T * nb);
    alpha[1] = 25.0f;   // (past the softplus' short cut)
    const auto dt_b = rnd(H), state0 = rnd((size_t) H * DK * DV, 0.1f);
    const std::vector<float> a = {-0.3f, -0.02f};
    auto want_state = state0, state = state0;
    std::vector<float> want((size_t) T * H * DV), got(want.size());
    for (int t = 0; t < T; ++t)
        ref_gdp(&mixed[(size_t) t * C], &alpha[(size_t) t * na], &beta[(size_t) t * nb], dt_b.data(), a.data(), -4.0f,
                want_state.data(), &want[(size_t) t * H * DV], H);
    launch((1 + R) * H, T, DK, [&] {
        nemo::k_gdp_prep<DK, R>(mixed.data(), alpha.data(), beta.data(), dt_b.data(), a.data(), -4.0f, H, C, na, nb);
    });
    launch(H, 1, 4 * DV, [&] {
        nemo::k_gdp_seq<DK, DV, R>(mixed.data(), alpha.data(), beta.data(), state.data(), got.data(), H, T, C, na, nb,
                                   (size_t) H * DV);
    });
    CHECK(same_bits(got, want));
    CHECK(same_bits(state, want_state));
}

static void test_router() {
    constexpr int N = 4;
    const int E = N * 32, n_out = 10, T = 19;
    const auto W = rnd((size_t) n_out * E), x = rnd((size_t) T * E);
    std::vector<float> want((size_t) T * n_out), got(want.size());
    for (int t = 0; t < T; ++t)
        for (int r = 0; r < n_out; ++r) {
            float v[32] = {};
            for (int i = 0; i < E; ++i) v[i & 31] += W[(size_t) r * E + i] * x[(size_t) t * E + i];
            want[(size_t) t * n_out + r] = tree(v);
        }
    launch(2, 2, 256, [&] { nemo::k_mv_f32_batch<N>(W.data(), x.data(), got.data(), n_out, 8, T); });
    CHECK(same_bits(got, want));
}

static void test_attention() {
    constexpr int H = 16, D = 256;
    const int T = 2, n0 = 299, P = 340, k = 300;   // (token 0 at 299 positions, token 1 at 300, the row's most)
    const float scale = 1.0f / 16;
    const auto q = rnd((size_t) T * H * D);
    const auto K = rnd_half((size_t) P * D), V = rnd_half((size_t) P * D);
    std::vector<int> idx((size_t) T * k);
    for (int t = 0; t < T; ++t) {
        std::vector<int> all(P);
        for (int i = 0; i < P; ++i) all[i] = i;
        std::shuffle(all.begin(), all.end(), rng);
        std::sort(all.begin(), all.begin() + n0 + t);
        std::copy(all.begin(), all.begin() + n0 + t, idx.begin() + (long) t * k);
    }
    std::vector<float> want_s((size_t) T * k * H), s(want_s.size()), want((size_t) T * H * D), got(want.size());
    for (int t = 0; t < T; ++t) {
        const int cnt = n0 + t;
        for (int h = 0; h < H; ++h) {
            std::vector<double> e(cnt);
            double top = -1e30, z = 0;
            for (int j = 0; j < cnt; ++j) {
                double v = 0;
                for (int d = 0; d < D; ++d)
                    v += (double) q[((size_t) t * H + h) * D + d] * __half2float(K[(size_t) idx[(size_t) t * k + j] * D + d]);
                want_s[((size_t) t * k + j) * H + h] = (float) (v * scale);
                e[j] = v * scale;
                top = std::max(top, e[j]);
            }
            for (double& v : e) z += v = std::exp(v - top);
            for (int d = 0; d < D; ++d) {
                double o = 0;
                for (int j = 0; j < cnt; ++j) o += e[j] * __half2float(V[(size_t) idx[(size_t) t * k + j] * D + d]);
                want[((size_t) t * H + h) * D + d] = (float) (o / z);
            }
        }
    }
    launch(2, T, 256, [&] {
        nemo::k_attn_scores_16(q.data(), K.data(), idx.data(), s.data(), n0, k, 20, scale, (size_t) H * D, k, (size_t) k * H);
    });
    CHECK(worst(s, want_s) < 1e-3);
    launch(T, 1, 256, [&] {
        nemo::k_attn_out_16(s.data(), V.data(), idx.data(), got.data(), n0, k, (size_t) k * H, k, (size_t) H * D);
    });
    CHECK(worst(got, want) < 2e-3);
}

static void test_indexer() {
    constexpr int H = 4, D = 128;
    const int T = 2, n0 = 150, per = 10, P = n0 + T;
    const auto q = rnd((size_t) T * H * D);
    const auto w = rnd((size_t) T * H);
    const auto K = rnd_half((size_t) P * D);
    std::vector<float> want((size_t) T * P, -1.0f), got(want);
    for (int t = 0; t < T; ++t)
        for (int p = 0; p < n0 + t; ++p) {
            double tot = 0;
            for (int h = 0; h < H; ++h) {
                double v = 0;
                for (int d = 0; d < D; ++d) v += (double) q[((size_t) t * H + h) * D + d] * __half2float(K[(size_t) p * D + d]);
                tot += std::max(v, 0.0) * w[(size_t) t * H + h];
            }
            want[(size_t) t * P + p] = (float) tot;
        }
    launch(2, T, 256, [&] {
        nemo::k_idx_scores_4(q.data(), K.data(), w.data(), got.data(), n0, per, (size_t) H * D, H, P);
    });
    CHECK(worst(got, want) < 1e-3);   // (a token's row past its positions: untouched)
}

int main() {
    test_gdp();
    test_router();
    test_attention();
    test_indexer();
    std::printf(fails ? "%d FAILED\n" : "nemochonk_prompt_kernels_test: ok\n", fails);
    return fails ? 1 : 0;
}
