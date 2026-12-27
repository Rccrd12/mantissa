// nemochonk_prompt_kernels_test.cpp - the kernels a prompt runs in mantissa-nemochonk (src/nemochonk/prompt_kernels.cuh)
// on the CPU: a block's threads as threads of the host, a warp's shuffles and the block's barriers between them, against
// plain loops.  No GPU needed.
#include "cuda_on_cpu.hpp"
#include "prompt_kernels.cuh"
#include "prompt_tiles.cuh"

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

// k_gdp, a token at a time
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
    const int H = 2, T = 19, C = H * DK + R * H * (DK + DV), na = H + 1, nb = R * H + 2;   // (rows wider than used)
    auto mixed = rnd((size_t) T * C), alpha = rnd((size_t) T * na, 3.0f), beta = rnd((size_t) T * nb);
    alpha[1] = 25.0f;   // (past the softplus' short cut)
    const auto dt_b = rnd(H), state0 = rnd((size_t) H * DK * DV, 0.1f);
    const std::vector<float> a = {-0.3f, -0.02f};
    auto want_state = state0, state = state0;
    std::vector<float> want((size_t) T * H * DV), got(want.size());
    for (int t = 0; t < T; ++t)
        ref_gdp(&mixed[(size_t) t * C], &alpha[(size_t) t * na], &beta[(size_t) t * nb], dt_b.data(), a.data(), -4.0f,
                want_state.data(), &want[(size_t) t * H * DV], H);
    std::vector<nemo::GdpPair> pair((size_t) T * H);
    launch(H, T, DK, [&] {
        nemo::k_gdp_prep<DK, R>(mixed.data(), alpha.data(), beta.data(), pair.data(), dt_b.data(), a.data(), -4.0f, H, C, na, nb);
    });
    launch(4 * H, 1, DV, [&] {
        nemo::k_gdp_seq<DK, DV, R, DV / 4>(mixed.data(), pair.data(), state.data(), got.data(), H, T, C, (size_t) H * DV);
    });
    // (its updates are k_gdp's in another order: the same numbers to a float's rounding, not the same bits)
    CHECK(worst(got, want) < 2e-4);
    CHECK(worst(state, want_state) < 2e-4);
}

static void test_conv() {
    const int nq = 40, nk = 100, nv = 60, C = nq + nk + nv, T = 21;   // (a last step of five tokens, a last block of 72)
    const auto q = rnd((size_t) T * nq), k = rnd((size_t) T * nk), v = rnd((size_t) T * nv), w = rnd((size_t) C * 4);
    auto want_state = rnd((size_t) 3 * C), state = want_state;
    std::vector<float> want((size_t) T * C), got(want.size());
    for (int t = 0; t < T; ++t)
        for (int c = 0; c < C; ++c) {
            float* s = &want_state[c];
            const float x = c < nq ? q[(size_t) t * nq + c] : c < nq + nk ? k[(size_t) t * nk + c - nq] : v[(size_t) t * nv + c - nq - nk];
            const float y = w[c * 4] * s[0] + w[c * 4 + 1] * s[C] + w[c * 4 + 2] * s[2 * C] + w[c * 4 + 3] * x;
            s[0] = s[C]; s[C] = s[2 * C]; s[2 * C] = x;
            want[(size_t) t * C + c] = y / (1.0f + expf(-y));
        }
    launch(2, 1, 128, [&] {
        nemo::k_conv_silu_seq(q.data(), k.data(), v.data(), nq, nk, state.data(), w.data(), got.data(), C, T);
    });
    CHECK(worst(got, want) < 1e-4);
    CHECK(same_bits(state, want_state));
}

static void test_router() {
    const int E = 128, n_out = 68, T = 71;   // (a block of whole tokens and rows, and the ends of others)
    const auto x = rnd((size_t) T * E);
    auto W = rnd((size_t) n_out * E);
    std::vector<uint16_t> B(W.size());
    for (size_t i = 0; i < W.size(); ++i) B[i] = (uint16_t) (__float_as_uint(W[i]) >> 16), W[i] = __uint_as_float((uint32_t) B[i] << 16);
    std::vector<float> want((size_t) T * n_out), got(want.size());
    for (int t = 0; t < T; ++t)
        for (int r = 0; r < n_out; ++r) {
            double v = 0;
            for (int i = 0; i < E; ++i) v += (double) W[(size_t) r * E + i] * x[(size_t) t * E + i];
            want[(size_t) t * n_out + r] = (float) v;
        }
    const auto off = [&] {   // (sums of 128 products of about 1)
        double w = 0;
        for (size_t i = 0; i < got.size(); ++i) w = std::max(w, std::fabs((double) got[i] - want[i]));
        return w;
    };
    launch(2, 2, 64, [&] { nemo::k_router_batch<128>(W.data(), x.data(), got.data(), n_out, T); });
    CHECK(off() < 5e-5);
    std::fill(got.begin(), got.end(), 0.0f);
    launch(2, 2, 64, [&] { nemo::k_router_batch<128>(B.data(), x.data(), got.data(), n_out, T); });
    CHECK(off() < 5e-5);
    std::fill(got.begin(), got.end(), 0.0f);
    launch(1, 1, 256, [&] { nemo::k_router_tiles<128>(B.data(), x.data(), got.data(), n_out, T); });
    CHECK(off() < 1e-3);   // (17 bits of a token's value)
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

// k_attn_tiles: the two kernels above in one, its queries and weights as halves
static void test_attention_tiles() {
    constexpr int H = 16, D = 256;
    const float scale = 1.0f / 16;
    // (n0: a token's positions at first; k: the most it reads - fewer than the warps' steps, a few more, many)
    for (const auto& [T, n0, k] : {std::array{2, 5, 40}, {2, 290, 340}, {1, 900, 700}}) {
        const int P = n0 + T + 30;
        const auto q = rnd((size_t) T * H * D, 3.0f);
        const auto K = rnd_half((size_t) P * D), V = rnd_half((size_t) P * D);
        std::vector<int> idx((size_t) T * k);
        for (int& i : idx) i = (int) (rng() % P);
        std::vector<float> want((size_t) T * H * D), got(want.size());
        for (int t = 0; t < T; ++t) {
            const int cnt = std::min(n0 + t, k);
            for (int h = 0; h < H; ++h) {
                std::vector<double> e(cnt);
                double top = -1e30, z = 0;
                for (int j = 0; j < cnt; ++j) {
                    double v = 0;
                    for (int d = 0; d < D; ++d)
                        v += (double) q[((size_t) t * H + h) * D + d] * __half2float(K[(size_t) idx[(size_t) t * k + j] * D + d]);
                    top = std::max(top, e[j] = v * scale);
                }
                for (double& v : e) z += v = std::exp(v - top);
                for (int d = 0; d < D; ++d) {
                    double o = 0;
                    for (int j = 0; j < cnt; ++j) o += e[j] * __half2float(V[(size_t) idx[(size_t) t * k + j] * D + d]);
                    want[((size_t) t * H + h) * D + d] = (float) (o / z);
                }
            }
        }
        launch(T, 1, 256, [&] {
            nemo::k_attn_tiles(q.data(), K.data(), V.data(), idx.data(), got.data(), n0, k, scale, (size_t) H * D, k, (size_t) H * D);
        });
        double off = 0;
        for (size_t i = 0; i < got.size(); ++i) off = std::max(off, std::fabs((double) got[i] - want[i]));
        CHECK(off < 3e-3);   // (values up to 2: a half's rounding)
    }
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
// k_idx_scores_64: every token at every position
// k_hc_turn: a write of the streams, then one or two reads
template <int S> static void test_streams() {
    const int n = 1100, T = 2;   // (more than a round of the block's threads)
    const float eps = 1e-6f;
    const auto old = rnd((size_t) T * S * n), mix = rnd(S * S), w = rnd(S), u = rnd((size_t) T * n);
    const std::vector<float> rw[2] = {rnd(S), rnd(S)}, norm[2] = {rnd(n), rnd(n)};
    auto want = old;
    std::vector<float> wy[2] = {std::vector<float>((size_t) T * n), std::vector<float>((size_t) T * n)};
    for (int t = 0; t < T; ++t) {
        for (int i = 0; i < n; ++i)
            for (int s = 0; s < S; ++s) {
                double v = (double) w[s] * u[(size_t) t * n + i];
                for (int k = 0; k < S; ++k) v += (double) mix[s * S + k] * old[((size_t) t * S + k) * n + i];
                want[((size_t) t * S + s) * n + i] = (float) v;
            }
        for (int r = 0; r < 2; ++r) {
            std::vector<double> v(n);
            double ss = 0;
            for (int i = 0; i < n; ++i) {
                for (int s = 0; s < S; ++s) v[i] += (double) rw[r][s] * want[((size_t) t * S + s) * n + i];
                ss += v[i] * v[i];
            }
            for (int i = 0; i < n; ++i) wy[r][(size_t) t * n + i] = (float) (v[i] / std::sqrt(ss / n + eps) * norm[r][i]);
        }
    }
    const auto off = [](const std::vector<float>& a, const std::vector<float>& b) {
        double d = 0;
        for (size_t i = 0; i < a.size(); ++i) d = std::max(d, std::fabs((double) a[i] - b[i]));
        return d;
    };
    for (int reads = 1; reads <= 2; ++reads) {
        auto st = old;
        std::vector<float> y[2] = {std::vector<float>((size_t) T * n), std::vector<float>((size_t) T * n)};
        const nemo::HcRead r0{rw[0].data(), norm[0].data(), y[0].data()}, r1{rw[1].data(), norm[1].data(), y[1].data()};
        launch(T, 1, 256, [&] {
            if (reads == 1) nemo::k_hc_turn<1, S>(st.data(), n, mix.data(), w.data(), u.data(), r0, {}, eps);
            else nemo::k_hc_turn<2, S>(st.data(), n, mix.data(), w.data(), u.data(), r0, r1, eps);
        });
        CHECK(off(st, want) < 1e-5);
        for (int r = 0; r < reads; ++r) CHECK(off(y[r], wy[r]) < 1e-5);
    }
}

static void test_indexer_square() {
    constexpr int H = 4, D = 128;
    const int T = 18, P = 70, sst = 72;
    const auto q = rnd((size_t) T * H * D);
    const auto w = rnd((size_t) T * H);
    const auto K = rnd_half((size_t) P * D);
    std::vector<float> want((size_t) T * sst, 0.0f), got(want);
    for (int t = 0; t < T; ++t)
        for (int p = 0; p < P; ++p) {
            double tot = 0;
            for (int h = 0; h < H; ++h) {
                double v = 0;
                for (int d = 0; d < D; ++d) v += (double) q[((size_t) t * H + h) * D + d] * __half2float(K[(size_t) p * D + d]);
                tot += std::max(v, 0.0) * w[(size_t) t * H + h];
            }
            want[(size_t) t * sst + p] = (float) tot;
        }
    launch((P + 63) / 64, (T + 15) / 16, 256, [&] {
        nemo::k_idx_scores_64(q.data(), K.data(), w.data(), got.data(), P, T, (size_t) H * D, H, sst);
    });
    CHECK(worst(got, want) < 1e-3);
}

int main() {
    test_conv();
    test_gdp();
    test_router();
    test_attention();
    test_attention_tiles();
    test_indexer();
    test_indexer_square();
    test_streams<3>();
    test_streams<4>();
    std::printf(fails ? "%d FAILED\n" : "nemochonk_prompt_kernels_test: ok\n", fails);
    return fails ? 1 : 0;
}
