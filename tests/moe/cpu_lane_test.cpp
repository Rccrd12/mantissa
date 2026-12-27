// tests/moe/cpu_lane_test.cpp - the CPU lane (src/moe/cpu_lane.cpp): each integer row kernel against the type's
// dequantizer times the unquantized x, the pool (many small batches, every item once), and a layer's
// experts (src/moe/expert_lane.cpp) against the same rows one after another.
#include "strata/moe/cpu_lane.hpp"
#include "strata/moe/expert_lane.hpp"
#if defined(G4_IQ256)
#include "strata/kernels/cpu/iq_avx2.hpp"
#endif

#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace g4cpu = strata::moe::cpu;

static void put_h(uint8_t* p, float f) {
    const uint16_t u = (uint16_t) _mm_extract_epi16(_mm_cvtps_ph(_mm_set_ss(f), 0), 0);
    std::memcpy(p, &u, 2);
}

int main() {
    if (!g4cpu::available()) { std::printf("no AVX2: skipped\n"); return 77; }
    std::mt19937 rng(3);
    std::uniform_int_distribution<int> byte(0, 255);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    int fails = 0, checks = 0;
    struct T { int type, be, bb; const char* name; };
    const T types[] = {{2, 32, 18, "Q4_0"}, {3, 32, 20, "Q4_1"}, {6, 32, 22, "Q5_0"}, {7, 32, 24, "Q5_1"},
                       {8, 32, 34, "Q8_0"}, {12, 256, 144, "Q4_K"}, {13, 256, 176, "Q5_K"}, {14, 256, 210, "Q6_K"},
                       {20, 32, 18, "IQ4_NL"}, {23, 256, 136, "IQ4_XS"}, {11, 256, 110, "Q3_K"},
                       {10, 256, 84, "Q2_K"}, {16, 256, 66, "IQ2_XXS"}, {17, 256, 74, "IQ2_XS"},
                       {18, 256, 98, "IQ3_XXS"}, {21, 256, 110, "IQ3_S"}, {22, 256, 82, "IQ2_S"},
                       {39, 32, 17, "MXFP4"}};
    for (const T& t : types) {
        for (int n : {704, 2816}) {
            if (n % t.be) continue;
            const int rowsn = 37;
            const size_t rb = (size_t) n / t.be * t.bb;
            std::vector<uint8_t> W(rb * rowsn);
            for (auto& b : W) b = (uint8_t) byte(rng);
            for (int r = 0; r < rowsn; ++r)
                for (int b = 0; b < n / t.be; ++b) {
                    uint8_t* p = W.data() + r * rb + (size_t) b * t.bb;
                    if (t.type == 14) put_h(p + 208, 0.001f * (1 + nd(rng) * 0.1f));
                    else if (t.type == 11) put_h(p + 108, 0.002f * (1 + nd(rng) * 0.1f));
                    else if (t.type == 39) p[0] = (uint8_t) (118 + byte(rng) % 12);   // (E8M0: 2^-10 .. 2^1)
                    else if (t.type == 10) { put_h(p + 80, 0.002f * (1 + nd(rng) * 0.1f)); put_h(p + 82, 0.002f * nd(rng)); }
                    else {
                        put_h(p, 0.01f * nd(rng));
                        if (t.type == 3 || t.type == 7 || t.type == 12 || t.type == 13) put_h(p + 2, 0.02f * nd(rng));
                    }
                }
            std::vector<float> x(n);
            for (auto& v : x) v = nd(rng) + 0.3f;
            g4cpu::Q8 q;
            g4cpu::quantize(x.data(), n, q);
            std::vector<float> a(rowsn), b(rowsn);
            g4cpu::rows(t.type, W.data(), rb, 0, rowsn, q, a.data());
            const bool has_ref = g4cpu::rows_scalar(t.type, W.data(), rb, 0, rowsn, q, b.data());
            if (!has_ref) {
                // (no dequantizer here for Q2_K and the i-quants: their kernels are ggml's AVX2 dots to the bit,
                // the Qwen4 engine's tests check them against ggml-cpu; here each sum must be finite and rows_multi
                // must give rows()'s bits, below)
                bool fin = true;
                for (float v : a) fin &= std::isfinite(v);
                ++checks;
                if (!fin) ++fails;
                std::printf("%s %-20s n %4d: finite sums%s\n", fin ? "ok  " : "FAIL", t.name, n,
                            g4cpu::fast(t.type) ? "" : " (not a fast type)");
            } else {
                // against the scale of a row's sum, |w| . |x|: int8 activations are off by ~1/254 of each |x|
                double worst = 0;
                std::vector<float> wr(n);
                for (int r = 0; r < rowsn; ++r) {
                    g4cpu::dequant_row(t.type, W.data() + r * rb, n, wr.data());
                    double mag = 0;
                    for (int i = 0; i < n; ++i) mag += std::fabs((double) wr[i] * x[i]);
                    worst = std::fmax(worst, std::fabs(a[r] - b[r]) / (mag + 1e-30));
            }
            ++checks;
            const bool ok = worst < 0.01;
            if (!ok) ++fails;
            std::printf("%s %-20s n %4d: worst relative error %.2e%s\n", ok ? "ok  " : "FAIL", t.name, n, worst,
                        g4cpu::fast(t.type) ? "" : " (not a fast type)");
            }
            // a slice of the rows (an odd start, a count not a multiple of 4): the same values as the whole
            std::vector<float> c(rowsn);
            g4cpu::rows(t.type, W.data(), rb, 5, 16, q, c.data());
            bool same = true;
            for (int r = 5; r < 16; ++r) same &= c[r - 5] == a[r];
            ++checks;
            if (!same) { ++fails; std::printf("FAIL %-20s n %4d: rows 5..15 alone differ from the whole\n", t.name, n); }
            // rows_multi, 1 to 5 activations against the same rows (the lane's call): each the bits rows() gives it
            for (int nx = 1; nx <= 5; ++nx) {
                std::vector<std::vector<float>> xv(nx, std::vector<float>(n));
                std::vector<g4cpu::Q8> qv(nx);
                std::vector<std::vector<float>> ov(nx, std::vector<float>(rowsn)), rv(nx, std::vector<float>(rowsn));
                std::vector<const g4cpu::Q8*> xp(nx);
                std::vector<float*> op(nx);
                for (int k = 0; k < nx; ++k) {
                    for (auto& v : xv[k]) v = nd(rng) + 0.3f;
                    g4cpu::quantize(xv[k].data(), n, qv[k]);
                    xp[k] = &qv[k];
                    op[k] = ov[k].data();
                    g4cpu::rows(t.type, W.data(), rb, 0, rowsn, qv[k], rv[k].data());
                }
                g4cpu::rows_multi(t.type, W.data(), rb, 0, rowsn, xp.data(), nx, op.data());
                bool eq = true;
                for (int k = 0; k < nx; ++k)
                    for (int r = 0; r < rowsn; ++r) eq &= std::memcmp(&ov[k][r], &rv[k][r], 4) == 0;
                ++checks;
                if (!eq) { ++fails; std::printf("FAIL %-20s n %4d: rows_multi of %d differs from rows\n", t.name, n, nx); }
#if defined(G4_IQ256)
                // ... and without GFNI
                if (strata::kernels::cpu::iq256_set_gfni(false)) {
                    g4cpu::rows_multi(t.type, W.data(), rb, 0, rowsn, xp.data(), nx, op.data());
                    bool alike = true;
                    for (int k = 0; k < nx; ++k) alike &= std::memcmp(ov[k].data(), rv[k].data(), rowsn * 4) == 0;
                    ++checks;
                    if (!alike) { ++fails; std::printf("FAIL %-20s n %4d: %d rows without GFNI differ\n", t.name, n, nx); }
                    strata::kernels::cpu::iq256_set_gfni(true);
                }
#endif
            }
        }
    }
    // relu2_tanh16 against libm: (16 tanh(max(x, 0) / 16))^2, over what a row gives and far past it, any length
    {
        std::vector<float> x, y;
        for (int i = -4000; i <= 40000; ++i) x.push_back((float) i * 0.005f);
        for (float v : {0.0f, -0.0f, 1e-20f, 1e-6f, 10.0f, 9.9999f, 144.0f, 1e6f, 3e38f, -3e38f}) x.push_back(v);
        double worst = 0;
        for (int n : {(int) x.size(), 1, 7, 8, 9, 4096}) {
            y.assign(x.end() - n, x.end());
            g4cpu::relu2_tanh16(y.data(), n);
            for (int i = 0; i < n; ++i) {
                const double c = 16.0 * std::tanh(std::fmax((double) x[x.size() - n + i], 0.0) / 16.0), want = c * c;
                worst = std::fmax(worst, std::fabs(y[i] - want) / std::fmax(want, 1e-30));
            }
        }
        ++checks;
        const bool ok = worst < 1e-6;
        if (!ok) ++fails;
        std::printf("%s relu2_tanh16: worst relative error %.2g\n", ok ? "ok  " : "FAIL", worst);
    }
    // peak and largest against the plain ways, on rows of logits: a few far above the rest, equal ones, a rising row (every
    // value a new largest), any length
    {
        std::mt19937 rng(5);
        std::normal_distribution<float> g(0.0f, 3.0f);
        bool same = true;
        double worst = 0;
        for (int n : {262144, 32768, 4099, 65, 64, 7, 1})
            for (int kind = 0; kind < 4; ++kind) {
                std::vector<float> v(n);
                for (float& x : v) x = g(rng);
                if (kind == 1) for (int i = 0; i < 5; ++i) v[rng() % n] += 20.0f;
                if (kind == 2) for (float& x : v) x = std::round(x);
                if (kind == 3) std::sort(v.begin(), v.end());
                double z = 0;
                const int at = (int) (std::max_element(v.begin(), v.end()) - v.begin());
                for (float x : v) z += std::exp((double) x - v[at]);
                float p = 0;
                same = same && g4cpu::peak(v.data(), n) == at && g4cpu::peak(v.data(), n, &p) == at;
                worst = std::max(worst, std::fabs(p * z - 1));
                std::vector<int> want(n), got;
                for (int i = 0; i < n; ++i) want[i] = i;
                std::stable_sort(want.begin(), want.end(), [&](int a, int b) { return v[a] > v[b]; });
                for (int k : {64, 1}) {
                    g4cpu::largest(v.data(), n, k, got);
                    same = same && (int) got.size() == std::min(k, n) && std::equal(got.begin(), got.end(), want.begin());
                }
            }
        ++checks;
        const bool ok = same && worst < 1e-5;
        if (!ok) ++fails;
        std::printf("%s peak and largest: worst relative error of a share %.2g\n", ok ? "ok  " : "FAIL", worst);
    }
    // an expert's hidden values: act(gate) x up against the libm's, for SiLU and GELU, 8 at a time and the rest one by one
    for (const bool silu : {true, false}) {
        const int n = 2003;
        std::vector<float> g(n), u(n), y(n);
        double worst = 0;
        for (int i = 0; i < n; ++i) { g[i] = (float) (i - 1000) * (i % 7 == 0 ? 0.5f : 0.01f); u[i] = nd(rng); }
        g4cpu::gate_up(g.data(), u.data(), y.data(), n, silu);
        for (int i = 0; i < n; ++i) {
            const double x = g[i], e = silu ? x : 2 * 0.7978845608028654 * (x + 0.044715 * x * x * x);
            const double want = x / (1.0 + std::exp(-std::fmax(-700.0, std::fmin(700.0, e)))) * u[i];
            worst = std::fmax(worst, std::fabs(y[i] - want) / (1e-30 + std::fmax(1.0, std::fabs(x)) * std::fabs(u[i])));
        }
        ++checks;
        const bool ok = worst < 1e-6;
        if (!ok) ++fails;
        std::printf("%s %s x up: worst error %.2e\n", ok ? "ok  " : "FAIL", silu ? "SiLU" : "GELU", worst);
    }
    // the pool: batches of 1..40 items, each item counted once (4 threads and 16: a worker late from one batch must
    // take nothing from the next, nor read its count)
    for (int threads : {4, 16, -4}) {   // (-4: resting where the CPU can)
        const bool rests = threads < 0 && g4cpu::rest_waits(true);
        threads = std::abs(threads);
        g4cpu::Pool pool(threads);
        std::vector<std::atomic<int>> hits(64);
        bool ok = true;
        for (int it = 0; it < 20000 && ok; ++it) {
            const int n = 1 + it % 40;
            for (auto& h : hits) h.store(0);
            pool.run(n, [&](int i) { hits[i].fetch_add(1); });
            for (int i = 0; i < 64; ++i)
                if (hits[i].load() != (i < n ? 1 : 0)) ok = false;
        }
        ++checks;
        if (!ok) ++fails;
        std::printf("%s pool of %d%s: 20000 batches, every item exactly once\n", ok ? "ok  " : "FAIL", threads, rests ? ", resting" : "");
    }
    // a layer's experts: the bits of each job's rows computed alone, one after another, and its tokens' sums in order.
    // Gemma 4's, GLM-4.7-Flash's, Qwen3 MoE's and Nemotron 3 Nano's (no gate) shapes, and one of no round size; 1 to 40 jobs, 1 to 6 tokens and 40
    {
        struct S { int E, F, gu, dn; bool silu, gateless = false; };
        const S shapes[] = {{2816, 704, 12, 8, false}, {2048, 1536, 12, 12, true}, {2048, 768, 23, 14, true}, {2688, 1856, 2, 3, false, true}, {1056, 352, 2, 6, true}};
        auto row = [&](int type, int n) {
            for (const T& t : types) if (t.type == type) return (size_t) n / t.be * t.bb;
            return (size_t) 0;
        };
        // (random codes, and scales no larger than 2^-6 wherever a half can stand)
        auto fill = [&](std::vector<uint8_t>& W, size_t n) {
            W.resize(n);
            for (size_t i = 0; i + 2 <= n; i += 2) { const uint16_t v = (uint16_t) (rng() & 0xa7ff); std::memcpy(W.data() + i, &v, 2); }
        };
        for (const S& s : shapes) {
            constexpr int kExperts = 12;
            g4cpu::ExpertLane::Layer l{};
            l.n_embd = s.E; l.n_ff = s.F; l.gu_type = s.gu; l.dn_type = s.dn; l.silu = s.silu; l.gateless = s.gateless;
            l.gu_row = row(s.gu, s.E); l.dn_row = row(s.dn, s.F);
            l.gu_bytes = l.gu_row * (s.gateless ? 1 : 2) * s.F; l.dn_bytes = l.dn_row * s.E;
            std::vector<uint8_t> G, D;
            fill(G, l.gu_bytes * kExperts);
            fill(D, l.dn_bytes * kExperts);
            l.gu = G.data(); l.dn = D.data();
            bool same = true, some = false;
            for (int threads : {1, 4, 11}) {
                g4cpu::Pool pool(threads);
                g4cpu::ExpertLane lane;
                for (int round = 0; round < 12; ++round) {
                    const int T = round == 11 ? 40 : 1 + round % 6, nj = 1 + (round * 7) % 40;
                    std::vector<float> z((size_t) T * s.E), out(z.size(), 7.0f), want(z.size(), 0.0f);
                    for (auto& v : z) v = nd(rng);
                    std::vector<g4cpu::ExpertLane::Job> jobs(nj);
                    for (auto& j : jobs) j = {(int) (rng() % kExperts), (int) (rng() % T), nd(rng)};
                    lane.run(pool, l, jobs, T, z.data(), out.data());
                    for (const auto& j : jobs) {
                        g4cpu::Q8 zq, aq;
                        const int rows = (s.gateless ? 1 : 2) * s.F;
                        std::vector<float> gu(rows), a(s.F), y(s.E);
                        g4cpu::quantize(z.data() + (size_t) j.t * s.E, s.E, zq);
                        g4cpu::rows(s.gu, l.gu + j.e * l.gu_bytes, l.gu_row, 0, rows, zq, gu.data());
                        if (s.gateless) g4cpu::relu_sq(gu.data(), a.data(), s.F);
                        else g4cpu::gate_up(gu.data(), gu.data() + s.F, a.data(), s.F, s.silu);
                        g4cpu::quantize(a.data(), s.F, aq);
                        g4cpu::rows(s.dn, l.dn + j.e * l.dn_bytes, l.dn_row, 0, s.E, aq, y.data());
                        g4cpu::add_scaled(want.data() + (size_t) j.t * s.E, y.data(), j.w, s.E);
                    }
                    same &= std::memcmp(out.data(), want.data(), out.size() * 4) == 0;
                    for (float v : want) some |= v != 0.0f && std::isfinite(v);
                }
            }
            ++checks;
            const bool ok = same && some;
            if (!ok) ++fails;
            std::printf("%s a layer's experts, %d x %d, types %d and %d: the bits of one after another\n", ok ? "ok  " : "FAIL",
                        s.E, s.F, s.gu, s.dn);
        }
    }
    std::printf("%d of %d checks passed\n", checks - fails, checks);
    return fails ? 1 : 0;
}
