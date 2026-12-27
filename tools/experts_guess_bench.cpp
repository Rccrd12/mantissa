// tools/experts_guess_bench.cpp - what reading a layer's likely experts ahead saves the CPU lane (src/moe/lane_layer.cpp).
//
//   experts_guess_bench [--threads 8] [--gb 6] [--shape gemma|glm|qwen3] [--experts 2,4,6] [--tokens 1] [--rest]
//
// Random experts of the shape's Q4 file, a layer's worth after another as an answer asks for them: the time run() takes
// with nothing read ahead, and with LANE us of reading before it, all the guesses right, or a quarter of them wrong.
#include "strata/moe/lane_layer.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace cpu = strata::moe::cpu;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int main(int argc, char** argv) {
    int threads = 8, T = 1;
    double gb = 6;
    std::string shape = "gemma", counts = "2,4,6";
    bool rest = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const auto next = [&] { return i + 1 < argc ? argv[++i] : ""; };
        if (a == "--threads") threads = std::atoi(next());
        else if (a == "--gb") gb = std::atof(next());
        else if (a == "--shape") shape = next();
        else if (a == "--experts") counts = next();
        else if (a == "--tokens") T = std::atoi(next());
        else if (a == "--rest") rest = true;
        else { std::fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
    }
    if (!cpu::available()) { std::printf("no AVX2\n"); return 1; }
    cpu::LaneExperts x;
    x.gu_type = 12;   // (Q4_K gate and up; the down Q5_1 where its rows are no multiple of 256, else Q4_K)
    x.n_embd = shape == "gemma" ? 2816 : 2048;
    x.n_ff = shape == "gemma" ? 704 : shape == "glm" ? 1536 : 768;
    x.dn_type = shape == "gemma" ? 7 : 12;
    x.silu = shape != "gemma";
    x.gu_row = (size_t) x.n_embd / 256 * 144;
    x.dn_row = x.dn_type == 7 ? (size_t) x.n_ff / 32 * 24 : (size_t) x.n_ff / 256 * 144;
    x.gu_bytes = x.gu_row * 2 * x.n_ff;
    x.dn_bytes = x.dn_row * x.n_embd;
    const size_t each = x.gu_bytes + x.dn_bytes;
    const int ne = std::max(64, (int) (gb * 1e9 / each));
    std::vector<uint8_t> mem((size_t) ne * each);
    {
        std::vector<std::thread> th;
        for (int t = 0; t < 8; ++t)
            th.emplace_back([&, t] {
                std::mt19937_64 r(t + 1);
                for (size_t i = mem.size() / 8 / 8 * t; i < mem.size() / 8 / 8 * (t + 1); ++i) {
                    const uint64_t v = r();
                    std::memcpy(mem.data() + i * 8, &v, 8);
                }
            });
        for (auto& t : th) t.join();
        // (scales that stay numbers)
        const auto small = [&](size_t at) { const uint16_t h = 0x1400; std::memcpy(mem.data() + at, &h, 2); std::memcpy(mem.data() + at + 2, &h, 2); };
        for (size_t o = 0; o < (size_t) ne * x.gu_bytes; o += 144) small(o);
        const size_t b = x.dn_type == 7 ? 24 : 144;
        for (size_t o = 0; o < (size_t) ne * x.dn_bytes; o += b) small((size_t) ne * x.gu_bytes + o);
    }
    x.gu = mem.data();
    x.dn = mem.data() + (size_t) ne * x.gu_bytes;
    cpu::Pool pool(threads);
    pool.set_spin_us(2000);
    if (rest) std::printf("resting waits: %s\n", cpu::rest_waits(true) ? "yes" : "not on this CPU");
    cpu::LaneLayer lane(pool);
    std::mt19937 rng(3);
    std::vector<float> z((size_t) T * x.n_embd), out(z.size());
    for (auto& v : z) v = (float) ((int) (rng() % 2001) - 1000) / 1000.0f;
    std::printf("%s: experts of %.2f MB, %d of them in %.1f GB, %d threads, %d token(s)\n", shape.c_str(), each / 1e6, ne, mem.size() / 1e9, pool.size(), T);
    // (a thread of its own calls time on the reading, as the GPU does: `until`, 0: none)
    volatile uint32_t stop = 0;
    std::atomic<double> until{0};
    std::atomic<bool> over{false};
    std::thread clock([&] {
        while (!over.load(std::memory_order_relaxed)) {
            const double u = until.load(std::memory_order_acquire);
            if (u > 0 && now() >= u) { stop = 1; until.store(0, std::memory_order_release); }
            cpu::pause();
        }
    });
    std::stringstream ss(counts);
    for (std::string c; std::getline(ss, c, ',');) {
        const int n = std::atoi(c.c_str());
        struct Arm { int lead; int wrong; };
        // (wrong: experts read for nothing, a guess's place taken by one that is not asked for in four)
        const Arm arms[] = {{0, 0}, {100, 0}, {200, 0}, {300, 0}, {400, 0}, {600, 0}, {300, 1}, {600, 1}};
        constexpr int kArms = (int) std::size(arms), kIters = 300;
        std::vector<double> us[kArms];
        double read[kArms] = {};
        for (int it = 0; it < kIters; ++it)
            for (int k = 0; k < kArms; ++k) {   // (the arms in turn: whatever else the PC does falls on all of them)
                std::vector<int32_t> es;
                while ((int) es.size() < n) {
                    const int e = (int) (rng() % ne);
                    if (std::find(es.begin(), es.end(), e) == es.end()) es.push_back(e);
                }
                std::vector<cpu::LaneJob> jobs;
                for (int32_t e : es)
                    for (int t = 0; t < T; ++t)
                        if (t == 0 || rng() % 4 == 0) jobs.push_back({e, t, 0.25f});
                const double t0 = now(), lead = arms[k].lead * 1e-6;
                if (arms[k].lead) {
                    std::vector<int32_t> g = es;
                    if (arms[k].wrong)
                        for (int i = 3; i < n + 3; i += 4) g[i % n] = (int32_t) (rng() % ne);
                    stop = 0;
                    until.store(t0 + lead, std::memory_order_release);
                    const double b0 = lane.guess_bytes;
                    lane.guess(x, it, g.data(), n, (size_t) 1 << 30, {&stop, nullptr, 0, 0});
                    read[k] += lane.guess_bytes - b0;
                    while (until.load(std::memory_order_acquire) > 0) cpu::pause();
                } else {
                    while (now() - t0 < 300e-6) cpu::pause();
                }
                while (now() - t0 < lead) cpu::pause();
                const double t1 = now();
                lane.run(x, it, jobs.data(), (int) jobs.size(), T, z.data(), out.data());
                us[k].push_back((now() - t1) * 1e6);
            }
        for (int k = 0; k < kArms; ++k) {
            std::sort(us[k].begin(), us[k].end());
            double mean = 0;
            for (double v : us[k]) mean += v / us[k].size();
            std::printf("  %d experts, %3d us of reading ahead%s: %6.0f us mean, %6.0f median, %6.0f at nine in ten; %.1f GB/s; %.1f MB read ahead\n",
                        n, arms[k].lead, arms[k].wrong ? ", 1 in 4 wrong" : "", mean, us[k][us[k].size() / 2], us[k][us[k].size() * 9 / 10],
                        n * each / mean / 1e3, read[k] / kIters / 1e6);
        }
        std::fflush(stdout);
    }
    over.store(true);
    clock.join();
    return 0;
}
