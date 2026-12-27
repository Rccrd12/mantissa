// tests/moe/lane_layer_test.cpp - a layer's experts on the CPU (src/moe/lane_layer.cpp): the sums an expert at a time
// gives, whatever was guessed ahead - nothing, the right experts, wrong ones, a guess cut short, another layer's.
#include "strata/moe/lane_layer.hpp"

#include <immintrin.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace cpu = strata::moe::cpu;

static void put_h(uint8_t* p, float f) {
    const uint16_t u = (uint16_t) _mm_extract_epi16(_mm_cvtps_ph(_mm_set_ss(f), 0), 0);
    std::memcpy(p, &u, 2);
}
struct Type { int type, be, bb; const char* name; };
static const Type Q4K{12, 256, 144, "Q4_K"}, Q51{7, 32, 24, "Q5_1"}, Q80{8, 32, 34, "Q8_0"}, Q6K{14, 256, 210, "Q6_K"},
    IQ2{16, 256, 66, "IQ2_XXS"}, IQ3{18, 256, 98, "IQ3_XXS"}, Q40{2, 32, 18, "Q4_0"};

static std::vector<uint8_t> weights(const Type& t, size_t n, std::mt19937& rng) {
    std::vector<uint8_t> W(n / t.be * t.bb);
    for (auto& b : W) b = (uint8_t) rng();
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (size_t b = 0; b < W.size(); b += t.bb) {
        uint8_t* p = W.data() + b;
        if (t.type == 14) put_h(p + 208, 0.001f);
        else put_h(p, 0.01f * nd(rng));
        if (t.type == 7 || t.type == 12) put_h(p + 2, 0.02f * nd(rng));
    }
    return W;
}

int main() {
    if (!cpu::available()) { std::printf("no AVX2: skipped\n"); return 77; }
    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    int bad = 0, checks = 0;
    const auto check = [&](bool ok, const char* what) {
        ++checks;
        if (!ok) { ++bad; std::printf("FAIL %s\n", what); }
    };
    {   // the activations, against the libm's
        std::vector<float> g(1003), u(1003), y(1003);
        for (size_t i = 0; i < g.size(); ++i) { g[i] = 6.0f * nd(rng); u[i] = nd(rng); }
        g[0] = 0.0f; g[1] = -200.0f; g[2] = 200.0f;
        for (bool silu : {false, true}) {
            cpu::gated(g.data(), u.data(), y.data(), (int) g.size(), silu);
            double worst = 0;
            for (size_t i = 0; i < g.size(); ++i) {
                const double x = g[i];
                const double a = silu ? x / (1 + std::exp(-x)) : 0.5 * x * (1 + std::tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)));
                worst = std::max(worst, std::fabs(a * u[i] - y[i]) / (std::fabs(u[i]) * std::max(1.0, std::fabs(x))));
            }
            check(worst < 1e-6, silu ? "SiLU" : "GELU");
        }
    }
    struct Shape { int E, F; Type gu, dn; bool silu; };
    const Shape shapes[] = {{2816, 704, Q4K, Q51, false}, {2816, 704, Q80, Q80, false}, {2048, 1536, Q4K, Q6K, true},
                            {2048, 768, IQ2, IQ3, true}, {2048, 1536, Q40, Q40, true}, {2048, 1024, IQ3, Q4K, false}};
    cpu::Pool pool(4);
    cpu::LaneLayer lane(pool), other(pool);
    constexpr int NE = 12, T = 4;
    for (const Shape& s : shapes) {
        cpu::LaneExperts x;
        x.gu_type = s.gu.type; x.dn_type = s.dn.type; x.n_embd = s.E; x.n_ff = s.F; x.silu = s.silu;
        x.gu_row = (size_t) s.E / s.gu.be * s.gu.bb;
        x.dn_row = (size_t) s.F / s.dn.be * s.dn.bb;
        x.gu_bytes = x.gu_row * 2 * s.F;
        x.dn_bytes = x.dn_row * s.E;
        const auto gu = weights(s.gu, (size_t) NE * 2 * s.F * s.E, rng), dn = weights(s.dn, (size_t) NE * s.F * s.E, rng);
        x.gu = gu.data();
        x.dn = dn.data();
        char what[96];
        std::snprintf(what, sizeof(what), "%d x %d, %s / %s", s.E, s.F, s.gu.name, s.dn.name);
        check(cpu::LaneLayer::takes(x), what);
        std::vector<float> z((size_t) T * s.E);
        for (auto& v : z) v = nd(rng);
        const cpu::LaneJob jobs[] = {{3, 0, 0.5f}, {7, 0, 0.2f}, {3, 1, 0.4f}, {0, 3, 0.9f}, {11, 1, 0.1f}, {7, 3, 0.3f}, {5, 0, 0.3f}};
        const int nj = (int) std::size(jobs);
        // an expert at a time, with the rows alone
        std::vector<float> want((size_t) T * s.E, 0.0f);
        for (int e = 0; e < NE; ++e)
            for (const auto& j : jobs) {
                if (j.e != e) continue;
                cpu::Q8 zq, aq;
                cpu::quantize(z.data() + (size_t) j.t * s.E, s.E, zq);
                std::vector<float> h((size_t) 2 * s.F), a(s.F), y(s.E);
                cpu::rows(x.gu_type, x.gu + e * x.gu_bytes, x.gu_row, 0, 2 * s.F, zq, h.data());
                cpu::gated(h.data(), h.data() + s.F, a.data(), s.F, s.silu);
                cpu::quantize(a.data(), s.F, aq);
                cpu::rows(x.dn_type, x.dn + e * x.dn_bytes, x.dn_row, 0, s.E, aq, y.data());
                for (int i = 0; i < s.E; ++i) want[(size_t) j.t * s.E + i] += j.w * y[i];
            }
        std::vector<float> out((size_t) T * s.E), first;
        const volatile uint32_t word = 0;
        const int32_t right[] = {3, 7, -1, 3, 0, 11, 5}, wrong[] = {1, 2, 4, 6}, half[] = {9, 3, 7};
        for (int k = 0; k < 40; ++k) {
            switch (k % 6) {
            case 0: break;
            case 1: lane.guess(x, 4, right, 7, (size_t) 1 << 30, {}); break;
            case 2: lane.guess(x, 4, wrong, 4, (size_t) 1 << 30, {}); break;
            case 3: lane.guess(x, 4, half, 3, 2 * (x.gu_bytes + x.dn_bytes), {}); break;
            case 4: lane.guess(x, 4, right, 7, (size_t) 1 << 30, {&word, nullptr, 1, 0}); break;   // (stopped before it starts)
            case 5: lane.guess(x, 3, right, 7, (size_t) 1 << 30, {}); break;
            }
            (k % 7 == 6 ? other : lane).run(x, 4, jobs, nj, T, z.data(), out.data());
            if (first.empty()) first = out;
            else check(out == first, what);
        }
        double worst = 0, top = 0;
        for (size_t i = 0; i < out.size(); ++i) {
            worst = std::max(worst, (double) std::fabs(out[i] - want[i]));
            top = std::max(top, (double) std::fabs(want[i]));
        }
        check(worst <= 1e-5 * top, what);
        for (int i = 0; i < s.E; ++i) check(out[(size_t) 2 * s.E + i] == 0.0f, "a token with no expert here");
        std::printf("%s: off by %.1e of %.3f at most\n", what, worst, top);
    }
    check(lane.guessed_right > 0 && lane.guessed > lane.guessed_right, "the counts");
    std::printf("%d checks, %d failed\n", checks, bad);
    return bad ? 1 : 0;
}
