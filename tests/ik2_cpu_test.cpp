// tests/ik2_cpu_test.cpp - mantissa-ik2's CPU lane (src/ik2/ik2_cpu*.cpp) on synthetic NVFP4 experts: the rows with the
// 16-bit activation against the scalar F32 rows, with AVX-VNNI and without it (the same bits), and a batch of experts
// through the pool against the same experts computed one row at a time.  CPU only.
//   ik2_cpu_test            the checks
//   ik2_cpu_test bench [t]  and the lane's speed on experts spread over 2 GB of RAM with t threads (default 4)
#include "../src/ik2/ik2_cpu.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace ik2::cpu::avx2 {
void nvfp4_act(const float* x, int K, Act64* q);
void nvfp4_rows_i16(const uint8_t* W, int K, int r0, int r1, const Act64* q, float* out);
void glu(const float* g, const float* u, int n, float sg, float su, float gcap, float ucap, float* h);
bool i16_vnni();
}  // namespace ik2::cpu::avx2

namespace {

int failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    failures += !ok;
}

double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// NVFP4 blocks: random weights, scales between 2^-4 and 2, and now and then a zero, denormal or largest one
void fill(uint8_t* w, size_t bytes, uint64_t seed) {
    uint64_t s = seed * 0x9E3779B97F4A7C15ull + 1;
    for (size_t i = 0; i + 8 <= bytes; i += 8) {
        s ^= s << 13, s ^= s >> 7, s ^= s << 17;
        std::memcpy(w + i, &s, 8);
    }
    for (size_t b = 0; b + 36 <= bytes; b += 36)
        for (int k = 0; k < 4; ++k) {
            const uint8_t v = w[b + k];
            w[b + k] = v == 1 ? 0 : v == 2 ? 3 : v == 3 ? 0x7E : v == 4 ? 0x7F : (uint8_t) (24 + v % 40);
        }
}

double rel_err(const std::vector<float>& a, const std::vector<float>& ref) {
    double e = 0, n = 0;
    for (size_t i = 0; i < a.size(); ++i) e += (a[i] - ref[i]) * (double) (a[i] - ref[i]), n += ref[i] * (double) ref[i];
    return std::sqrt(e / std::max(n, 1e-300));
}

}  // namespace

int main(int argc, char** argv) {
    namespace cpu = ik2::cpu;
    if (!cpu::available()) {
        std::printf("no AVX2 on this CPU: skipped\n");
        return 77;
    }
    std::mt19937 rng(7);
    std::normal_distribution<float> nd;
    auto act = [&](int K) {   // (a few values far above the rest, as a residual stream's are; a block of zeros)
        std::vector<float> x(K);
        for (auto& v : x) v = nd(rng) * (rng() % 200 == 0 ? 15.0f : 1.0f);
        std::fill(x.begin() + 64, x.begin() + 128, 0.0f);
        return x;
    };
    for (const int K : {64 * 3, 1024, 1536, 2048, 64 * 33}) {
        const int R = 96;
        std::vector<uint8_t> W((size_t) K / 64 * 36 * R);
        fill(W.data(), W.size(), K);
        const auto x = act(K);
        std::vector<float> ref(R), f32(R), i16(R), part(R);
        cpu::force_scalar_for_test(W.data(), K, 0, R, x.data(), ref.data(), false);
        cpu::nvfp4_rows(W.data(), K, 0, R, x.data(), f32.data());
        std::vector<cpu::Act64> q(K / 64);
        cpu::avx2::nvfp4_act(x.data(), K, q.data());
        cpu::avx2::nvfp4_rows_i16(W.data(), K, 0, R, q.data(), i16.data());
        cpu::avx2::nvfp4_rows_i16(W.data(), K, 0, 40, q.data(), part.data());
        cpu::avx2::nvfp4_rows_i16(W.data(), K, 40, R, q.data(), part.data() + 40);
        char s[200];
        std::snprintf(s, sizeof s, "rows of %d: 16-bit activation %.1e from the scalar rows, F32 rows %.1e (relative)", K,
                      rel_err(i16, ref), rel_err(f32, ref));
        check(rel_err(i16, ref) < 1.5e-4 && rel_err(f32, ref) < 1e-6, s);
        check(std::memcmp(part.data(), i16.data(), R * 4) == 0, "  ... the same in two parts");
        double sum_err = 0;
        for (int b = 0; b < K / 64; ++b)
            for (int j = 0; j < 64; ++j) {
                const int at = (j & 8 ? 32 : 0) + (j / 16) * 8 + (j & 7);
                sum_err = std::max(sum_err, (double) std::fabs((q[b].hi[at] * 256 + q[b].lo[at]) * q[b].dx - x[b * 64 + j]) /
                                                std::max(q[b].dx, 1e-30f));
            }
        check(sum_err <= 0.51, "  ... every value within half a step of the activation");
    }
    {   // h from the gate and up rows' sums
        const int n = 1541;
        std::vector<float> g(n), u(n), h(n), ref(n);
        for (int i = 0; i < n; ++i) g[i] = nd(rng) * (i % 3 ? 2.0f : 40.0f), u[i] = nd(rng) * (i % 5 ? 0.3f : 30.0f);
        const float sg = 0.7f, su = 1.3f, gc = 20.0f, uc = 12.0f;
        for (int i = 0; i < n; ++i) {
            const double gs = (double) g[i] * sg, us = (double) u[i] * su;
            ref[i] = (float) (gc * std::tanh(gs / gc) / (1.0 + std::exp(-gs)) * uc * std::tanh(us / uc));
        }
        cpu::avx2::glu(g.data(), u.data(), n, sg, su, gc, uc, h.data());
        double worst = 0;
        for (int i = 0; i < n; ++i) worst = std::max(worst, std::fabs((double) h[i] - ref[i]) / std::max(1e-6, std::fabs((double) ref[i])));
        char s[120];
        std::snprintf(s, sizeof s, "h: at most %.1e from the libm's (relative)", worst);
        check(worst < 2e-6, s);
    }
    {   // a batch through the pool: 3 tokens, 5 experts each
        const int C = 1024, F = 768, n = 15;
        const size_t gb = (size_t) C / 64 * 36 * F, db = (size_t) F / 64 * 36 * C;
        std::vector<std::vector<uint8_t>> w(n);
        std::vector<std::vector<float>> xs = {act(C), act(C), act(C)};
        std::vector<float> y((size_t) n * C), ref((size_t) n * C);
        const float gc = 20.0f, uc = 12.0f;
        std::vector<cpu::ExpertJob> jobs(n);
        for (int j = 0; j < n; ++j) {
            w[j].resize(2 * gb + db);
            fill(w[j].data(), w[j].size() / 36 * 36, 100 + j);
            auto& J = jobs[j];
            J.gate = w[j].data(), J.up = J.gate + gb, J.down = J.up + gb;
            J.x = xs[j / 5].data(), J.sg = 0.02f + 0.001f * j, J.su = 0.03f, J.y = y.data() + (size_t) j * C;
            std::vector<float> g(F), u(F), h(F);
            cpu::force_scalar_for_test(J.gate, C, 0, F, J.x, g.data(), false);
            cpu::force_scalar_for_test(J.up, C, 0, F, J.x, u.data(), false);
            for (int i = 0; i < F; ++i) {
                const float gs = g[i] * J.sg, us = u[i] * J.su;
                h[i] = gc * std::tanh(gs / gc) * (1.0f / (1.0f + std::exp(-gs))) * uc * std::tanh(us / uc);
            }
            cpu::force_scalar_for_test(J.down, F, 0, C, h.data(), ref.data() + (size_t) j * C, false);
        }
        std::vector<float> first;
        bool same = true;
        double err = 0;
        for (const int t : {1, 3, 7}) {
            cpu::Pool pool(t);
            for (int rep = 0; rep < 40; ++rep) {
                std::fill(y.begin(), y.end(), 0.0f);
                pool.run_experts(jobs.data(), n, C, F, gc, uc);
                pool.wait();
                if (first.empty()) first = y, err = rel_err(y, ref);
                same &= std::memcmp(first.data(), y.data(), y.size() * 4) == 0;
            }
        }
        char s[160];
        std::snprintf(s, sizeof s, "15 experts of 3 tokens through the pool (%s): %.1e from the scalar ones", cpu::isa_name(), err);
        check(err < 3e-4, s);
        check(same, "  ... the same bits with 1, 3 and 7 threads, 40 times each");
    }
    if (argc > 1 && !std::strcmp(argv[1], "bench")) {
        const int C = 2048, F = 1536, t = argc > 2 ? std::atoi(argv[2]) : 4;
        const size_t gb = (size_t) C / 64 * 36 * F, db = (size_t) F / 64 * 36 * C, eb = 2 * gb + db, ne = ((size_t) 2 << 30) / eb;
        std::vector<uint8_t> buf(ne * eb);
        for (size_t e = 0; e < ne; ++e) fill(buf.data() + e * eb, eb, e + 1);
        const auto x = act(C);
        std::vector<float> y((size_t) 8 * C);
        cpu::Pool pool(t - 1);
        std::vector<cpu::ExpertJob> jobs(8);
        std::vector<double> gbs;
        for (int k = 0; k < 7; ++k) {
            size_t done = 0;
            const double t0 = now();
            while (now() - t0 < 0.7) {
                for (int j = 0; j < 4; ++j) {
                    const uint8_t* w = buf.data() + rng() % ne * eb;
                    jobs[j].gate = w, jobs[j].up = w + gb, jobs[j].down = w + 2 * gb;
                    jobs[j].x = x.data(), jobs[j].sg = jobs[j].su = 0.02f, jobs[j].y = y.data() + (size_t) j * C;
                }
                pool.run_experts(jobs.data(), 4, C, F, 20.0f, 12.0f);
                pool.wait();
                done += 4 * eb;
            }
            gbs.push_back(done / (now() - t0) / 1e9);
        }
        std::sort(gbs.begin(), gbs.end());
        std::printf("bench: %s, %d threads, 4 experts of %.1f MB at a time: median %.1f GB/s (%.1f - %.1f)\n", cpu::isa_name(), t,
                    eb / 1e6, gbs[3], gbs.front(), gbs.back());
    }
    std::printf(failures ? "ik2_cpu_test: %d checks failed\n" : "ik2_cpu_test: all checks passed\n", failures);
    return failures != 0;
}
