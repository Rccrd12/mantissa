// tools/experts_lane_bench.cpp - what an expert of a Gyro file costs the CPU, by how many threads compute it and which
// cores they are on.  Like the engine's CPU lane at a generated token: 28 layers, 3 or 4 experts each from anywhere in the
// RAM, and a pause between layers as long as the GPU's part.
//
//     cl /O2 /arch:AVX2 /std:c++20 /EHsc /I include tools/experts_lane_bench.cpp src/moe/cpu_lane.cpp
//     g++ -O2 -mavx2 -mfma -mf16c -std=c++20 -pthread -Iinclude tools/experts_lane_bench.cpp src/moe/cpu_lane.cpp
//
// experts_lane_bench [GB of experts] [0: one core of each class alone, without the lane].  Before the lane it times a core of
// each class on experts from the RAM, for one to four tokens at once, the codebook read by gathers and by plain loads
// (set_book_reads).
#if defined(_WIN32)
#define NOMINMAX
#include <windows.h>
#include <intrin.h>
#endif
#include "strata/kernels/tq_types.hpp"
#include "strata/moe/cpu_lane.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <random>
#include <thread>
#include <vector>
namespace g4cpu = strata::moe::cpu;
namespace sk = strata::kernels;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
constexpr int H = 768, F = 4096, UT = 145, DT = 146;

struct Core { int id, cls; };   // a logical processor, its class (higher: faster)
static std::vector<Core> cores() {
    std::vector<Core> v;
#if defined(_WIN32)
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    std::vector<char> b(len);
    GetLogicalProcessorInformationEx(RelationProcessorCore, (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX) b.data(), &len);
    for (DWORD o = 0; o < len;) {
        auto* i = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX) (b.data() + o);
        unsigned long at = 0;
        _BitScanForward64(&at, i->Processor.GroupMask[0].Mask);
        v.push_back({(int) at, i->Processor.EfficiencyClass});
        o += i->Size;
    }
#else
    for (int i = 0; i < (int) std::thread::hardware_concurrency(); ++i) v.push_back({i, 0});
#endif
    std::stable_sort(v.begin(), v.end(), [](const Core& a, const Core& b) { return a.cls > b.cls; });
    return v;
}
enum Mode { FREE, HIQOS, SETS, PIN, SAVING };   // (SAVING: the engine's on a laptop, NEMO_CPU_PLACE=3)
static const char* mode_name[] = {"free", "free, HighQoS", "preferred (CPU sets)", "pinned", "saving power"};
// mode of the calling thread, the k-th of n
static void place(Mode m, const std::vector<Core>& c, int k, int n) {
#if defined(_WIN32)
    const HANDLE t = GetCurrentThread();
    SetThreadAffinityMask(t, ~0ull >> (64 - std::min<size_t>(64, c.size())));
    SetThreadSelectedCpuSets(t, nullptr, 0);
    THREAD_POWER_THROTTLING_STATE q{};
    q.Version = THREAD_POWER_THROTTLING_CURRENT_VERSION;
    q.ControlMask = m == FREE ? 0 : THREAD_POWER_THROTTLING_EXECUTION_SPEED;   // (state 0: never slowed to save power)
    q.StateMask = m == SAVING && k > 0 ? THREAD_POWER_THROTTLING_EXECUTION_SPEED : 0;   // (not the thread that drives the GPU)
    SetThreadInformation(t, ThreadPowerThrottling, &q, sizeof q);
    if (m == PIN) SetThreadAffinityMask(t, 1ull << c[k % c.size()].id);
    if (m == SETS) {
        ULONG len = 0;
        GetSystemCpuSetInformation(nullptr, 0, &len, GetCurrentProcess(), 0);
        std::vector<char> b(len);
        GetSystemCpuSetInformation((PSYSTEM_CPU_SET_INFORMATION) b.data(), len, &len, GetCurrentProcess(), 0);
        std::vector<ULONG> ids;
        for (ULONG o = 0; o < len;) {
            auto* i = (PSYSTEM_CPU_SET_INFORMATION) (b.data() + o);
            for (int j = 0; j < n && j < (int) c.size(); ++j)
                if (i->CpuSet.LogicalProcessorIndex == c[j].id) ids.push_back(i->CpuSet.Id);
            o += i->Size;
        }
        SetThreadSelectedCpuSets(t, ids.data(), (ULONG) ids.size());
    }
#endif
}
static int where_now() {
#if defined(_WIN32)
    return (int) GetCurrentProcessorNumber();
#else
    return 0;
#endif
}

struct Pool {   // cpu_lane.cpp's, without its sleep
    std::vector<std::thread> th;
    std::atomic<unsigned> gen{0};
    std::atomic<int> next{0}, done{0};
    std::atomic<bool> stop{false};
    const std::function<void(int, int)>* f = nullptr;
    int n = 0;
    std::atomic<int> in{0};
    explicit Pool(int k) { for (int i = 1; i < k; ++i) th.emplace_back([this, i] { work(i); }); }
    ~Pool() { stop = true; ++gen; for (auto& t : th) t.join(); }
    void take(int me) { for (int i; (i = next.fetch_add(1)) < n;) { (*f)(i, me); done.fetch_add(1, std::memory_order_release); } }
    void work(int me) {
        unsigned seen = 0;
        for (;;) {
            while (gen.load(std::memory_order_acquire) == seen) _mm_pause();
            seen = gen.load();
            if (stop) return;
            take(me);
            in.fetch_add(1);
        }
    }
    void run(int m, const std::function<void(int, int)>& g) {
        f = &g; n = m; done = 0; in = 0; next = 0;
        ++gen;
        take(0);
        while (done.load(std::memory_order_acquire) < m) _mm_pause();
        const double t = now();
        while (in.load() < (int) th.size()) _mm_pause();   // (here alone: nobody late for the next batch)
        late += now() - t;
    }
    double late = 0;
};

int main(int argc, char** argv) {
    const double gb = argc > 1 ? std::atof(argv[1]) : 6.0;
    const auto cs = cores();
    std::printf("cores, the fastest first (number:class):");
    for (auto& c : cs) std::printf(" %d:%d", c.id, c.cls);
    std::printf("\n");
    const size_t ur = sk::tq_row_bytes(UT, H), dr = sk::tq_row_bytes(DT, F), sz = ur * F + dr * H;
    const size_t ne = (size_t) (gb * 1e9 / sz);
    std::unique_ptr<uint8_t[]> w(new uint8_t[ne * sz]);
    {
        std::vector<std::thread> t;
        for (int k = 0; k < 8; ++k) t.emplace_back([&, k] {
            std::mt19937_64 r(k);
            for (size_t e = k; e < ne; e += 8) {
                uint8_t* p = w.get() + e * sz;
                for (size_t i = 0; i + 8 <= sz; i += 8) { const uint64_t v = r(); std::memcpy(p + i, &v, 8); }
                const size_t bu = sk::tq_block_bytes(UT), bd = sk::tq_block_bytes(DT);
                for (size_t o = 0; o < ur * F; o += bu) { const uint16_t s = 0x1400 | p[o]; std::memcpy(p + o, &s, 2); }
                for (size_t o = ur * F; o < sz; o += bd) { const uint16_t s = 0x1400 | p[o]; std::memcpy(p + o, &s, 2); }
            }
        });
        for (auto& x : t) x.join();
    }
    std::mt19937 r(5);
    std::normal_distribution<float> nd;
    g4cpu::Q8 qu[4], qd[4];
    const g4cpu::Q8 *xu[4], *xd[4];
    for (int t = 0; t < 4; ++t) {
        std::vector<float> v(F);
        for (auto& a : v) a = nd(r);
        g4cpu::quantize(v.data(), H, qu[t]);
        g4cpu::quantize(v.data(), F, qd[t]);
        xu[t] = &qu[t];
        xd[t] = &qd[t];
    }
    for (int cls = cs.front().cls; cls >= cs.back().cls; --cls) {
        const auto it = std::find_if(cs.begin(), cs.end(), [&](const Core& c) { return c.cls == cls; });
        if (it == cs.end()) continue;
        std::thread([&] {
            place(PIN, cs, (int) (it - cs.begin()), 1);
            std::vector<float> o(4 * F);
            float* os[4] = {o.data(), o.data() + F, o.data() + 2 * F, o.data() + 3 * F};
            for (int how : {1, 2})
                for (int nt = 1; nt <= 4; ++nt) {
                    g4cpu::set_book_reads(how);
                    double best = 1e9;
                    std::mt19937 rr(nt);
                    for (int k = 0; k < 8; ++k) {
                        const double t = now();
                        for (int m = 0; m < 32; ++m) {
                            const uint8_t* p = w.get() + rr() % ne * sz;
                            g4cpu::rows_multi(UT, p, ur, 0, F, xu, nt, os);
                            g4cpu::rows_multi(DT, p + ur * F, dr, 0, H, xd, nt, os);
                        }
                        best = std::min(best, (now() - t) / 32);
                    }
                    std::printf("a core of class %d, by %s, %d token%s: %.0f us an expert (%.1f GB/s)\n", cls, how == 1 ? "gathers" : "loads", nt,
                                nt > 1 ? "s" : "", best * 1e6, sz / best / 1e9);
                }
            g4cpu::set_book_reads(0);
        }).join();
    }
    if (argc > 2 && std::atoi(argv[2]) == 0) return 0;
    std::printf("\n%-22s %7s | %10s %10s | %s\n", "threads", "count", "us/expert", "ms/token", "cores the pieces ran on, by class");
    for (int order = 0; order < 2; ++order)
        for (int nt : {4, 6, 8, 10, 12, 14})
            for (Mode m : {FREE, HIQOS, SETS, PIN, SAVING}) {
                if (nt > (int) cs.size()) continue;
                Pool pool(nt);
                {   // each thread to its place: one item each, waiting for one another
                    std::atomic<int> here{0};
                    pool.run(nt, [&](int, int me) { place(m, cs, me, nt); ++here; while (here < nt) _mm_pause(); });
                }
                std::vector<std::vector<float>> hid(8, std::vector<float>(F)), out(8, std::vector<float>(H));
                std::vector<long> by(64 * 16, 0);
                double lane = 0;
                long ex = 0;
                std::mt19937 rr(nt);
                const int TOK = 60;
                for (int tk = 0; tk < TOK; ++tk)
                    for (int l = 0; l < 28; ++l) {
                        const int n = 3 + (l & 1);
                        size_t e[4];
                        for (int k = 0; k < n; ++k) e[k] = rr() % ne;
                        const double t = now();
                        pool.run(n * 16, [&](int i, int me) {
                            const int k = i / 16, a = (i % 16) * 256;
                            g4cpu::rows(UT, w.get() + e[k] * sz, ur, a, a + 256, qu[0], hid[k].data() + a);
                            ++by[(size_t) me * 16 + where_now() % 16];
                        });
                        pool.run(n * 12, [&](int i, int me) {
                            const int k = i / 12, a = (i % 12) * 64;
                            g4cpu::rows(DT, w.get() + e[k] * sz + ur * F, dr, a, a + 64, qd[0], out[k].data() + a);
                            ++by[(size_t) me * 16 + where_now() % 16];
                        });
                        lane += now() - t;
                        ex += n;
                        for (const double t1 = now(); now() - t1 < 400e-6;) _mm_pause();
                    }
                lane -= pool.late;
                long sum[8] = {}, all = 0;
                for (int me = 0; me < nt; ++me)
                    for (int c = 0; c < 16; ++c)
                        for (auto& x : cs) if (x.id == c) { sum[x.cls & 7] += by[(size_t) me * 16 + c]; all += by[(size_t) me * 16 + c]; }
                std::printf("%-22s %7d | %10.1f %10.2f |", mode_name[m], nt, lane / ex * 1e6, lane / TOK * 1e3);
                for (int c = 7; c >= 0; --c) if (sum[c]) std::printf(" class %d %.0f%%", c, 100.0 * sum[c] / all);
                std::printf("\n");
                std::fflush(stdout);
            }
    return 0;
}
