// src/gemma4/prompt_attn_test.cpp - the prompt attention's kernel (prompt_attn.cuh) run on the CPU, no GPU needed: a
// block's threads are fibers that meet at the barriers, a tensor core's product is computed from what the 32 lanes
// hold, and an asynchronous copy lands only when it is waited for (its place holds NaNs until then, as all of shared
// memory at a block's start).  Against the attention written plainly in FP64: heads of 64 to 512, grouped heads,
// a sliding window over a ring, a sink, MLA's latent rows with their rope keys, prompts that do not fill their last block,
// and the values written in the queries' place.
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <functional>
#include <random>
#include <vector>

#include <ucontext.h>

struct float2 { float x, y; };
struct int3 { int x, y, z; };
static float2 make_float2(float a, float b) { return {a, b}; }

namespace emu {
constexpr int kStack = 256 << 10;
struct Copy { void* to; unsigned char data[16]; };
struct Fiber {
    ucontext_t ctx;
    std::vector<char> stack;
    int tid = 0;
    bool done = false;
    int block_gate = 0, warp_gate = 0;              // barriers passed
    std::vector<Copy> open;
    std::deque<std::vector<Copy>> groups;
    float shfl = 0;
    const uint32_t *a = nullptr, *b = nullptr;
};
struct Block {
    std::vector<Fiber> f;
    ucontext_t home;
    int cur = 0;
    std::vector<int> at_block, at_warp;             // threads at each barrier
};
static Block B;
static int3 block_idx;
static std::vector<unsigned char> shared_mem;
static Fiber& me() { return B.f[(size_t) B.cur]; }
static void yield() { swapcontext(&me().ctx, &B.home); }
// every fiber counts the barriers it has passed: one goes on when all the others have come as far
static void block_barrier() {
    const int g = ++me().block_gate;
    for (;;) {
        bool all = true;
        for (auto& o : B.f) all = all && (o.block_gate >= g);
        if (all) return;
        yield();
    }
}
static void warp_barrier() {
    const int g = ++me().warp_gate, w = me().tid / 32;
    for (;;) {
        bool all = true;
        for (int i = 0; i < 32; ++i) all = all && (B.f[(size_t) (w * 32 + i)].warp_gate >= g);
        if (all) return;
        yield();
    }
}
static void land(std::vector<Copy>& g) { for (auto& c : g) std::memcpy(c.to, c.data, 16); }
}  // namespace emu

#define __device__
#define __global__ static
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __shared__
#define __align__(n)
#define __restrict__
#define blockIdx emu::block_idx
struct TidProxy { int x; };
#define threadIdx (TidProxy{emu::me().tid})
#define __syncthreads emu::block_barrier
#define __syncwarp emu::warp_barrier
static int min(int a, int b) { return a < b ? a : b; }
static int max(int a, int b) { return a > b ? a : b; }
static float __shfl_xor_sync(unsigned, float v, int o) {
    emu::me().shfl = v;
    emu::warp_barrier();
    const int t = emu::me().tid;
    const float r = emu::B.f[(size_t) ((t & ~31) | ((t & 31) ^ o))].shfl;
    emu::warp_barrier();
    return r;
}

namespace g4pa {
extern unsigned char* smem;   // the kernel's `extern __shared__ smem[]`
static float half_f(uint16_t h) { _Float16 v; std::memcpy(&v, &h, 2); return (float) v; }
static uint16_t f_half(float f) { const _Float16 v = (_Float16) f; uint16_t h; std::memcpy(&h, &v, 2); return h; }
static uint32_t h2_bits(float a, float b) { return (uint32_t) f_half(a) | (uint32_t) f_half(b) << 16; }
static float2 h2_floats(uint32_t u) { return {half_f((uint16_t) u), half_f((uint16_t) (u >> 16))}; }
static void mma(float* c, const uint32_t* a, const uint32_t* b) {
    emu::me().a = a;
    emu::me().b = b;
    emu::warp_barrier();
    const int t = emu::me().tid, w = t & ~31, gid = (t & 31) >> 2, tig = t & 3;
    for (int i = 0; i < 4; ++i) {
        const int col = 2 * tig + (i & 1);
        double s = c[i];
        for (int k = 0; k < 16; ++k) {   // A[row][k] is with lane (row % 8, (k / 2) % 4), B[k][col] with (col, same)
            const uint32_t av = emu::B.f[(size_t) (w + gid * 4 + (k / 2) % 4)].a[(i >> 1) + 2 * (k / 8)];
            const uint32_t bv = emu::B.f[(size_t) (w + col * 4 + (k / 2) % 4)].b[k / 8];
            s += (double) half_f((uint16_t) (av >> 16 * (k & 1))) * half_f((uint16_t) (bv >> 16 * (k & 1)));
        }
        c[i] = (float) s;
    }
    emu::warp_barrier();
}
static void mma16(uint32_t* c, const uint32_t* a, const uint32_t* b) {   // (c + the products, rounded once)
    float f[4] = {half_f((uint16_t) c[0]), half_f((uint16_t) (c[0] >> 16)), half_f((uint16_t) c[1]), half_f((uint16_t) (c[1] >> 16))};
    mma(f, a, b);
    c[0] = h2_bits(f[0], f[1]);
    c[1] = h2_bits(f[2], f[3]);
}
static void copy16(void* to, const void* from, bool valid) {
    emu::Copy c;
    c.to = to;
    std::memset(c.data, 0, 16);
    if (valid) std::memcpy(c.data, from, 16);
    std::memset(to, 0xff, 16);   // (NaNs: a read before the wait shows)
    emu::me().open.push_back(c);
}
static void copy_commit() {
    emu::me().groups.push_back(std::move(emu::me().open));
    emu::me().open.clear();
}
static void copy_wait2() {
    auto& g = emu::me().groups;
    while (g.size() > 2) { emu::land(g.front()); g.pop_front(); }
}
}  // namespace g4pa

// (the kernel declares `extern unsigned char smem[]`: the block's shared memory, one array for the test)
#define smem test_smem
#define STRATA_PDL_ENTRY()
#include "prompt_attn.cuh"
#undef smem
namespace g4pa { alignas(16) unsigned char test_smem[128 << 10]; }

static std::function<void()> g_body;
static void fiber_main() {
    g_body();
    emu::me().done = true;
    // (a finished thread holds no barrier up)
    emu::me().block_gate = emu::me().warp_gate = 1 << 30;
    emu::yield();
}
static void run_block(int threads, const std::function<void()>& body) {
    g_body = body;
    std::memset(g4pa::test_smem, 0xff, sizeof g4pa::test_smem);
    auto& f = emu::B.f;
    if ((int) f.size() != threads) f = std::vector<emu::Fiber>((size_t) threads);
    for (int i = 0; i < threads; ++i) {
        emu::Fiber& x = f[(size_t) i];
        if (x.stack.empty()) x.stack.resize(emu::kStack);
        x.tid = i;
        x.done = false;
        x.block_gate = x.warp_gate = 0;
        x.open.clear();
        x.groups.clear();
        getcontext(&x.ctx);
        x.ctx.uc_stack.ss_sp = x.stack.data();
        x.ctx.uc_stack.ss_size = x.stack.size();
        x.ctx.uc_link = nullptr;
        makecontext(&x.ctx, fiber_main, 0);
    }
    for (bool left = true; left;) {
        left = false;
        for (int i = 0; i < threads; ++i) {
            // (the warps out of step: the last first, so a value read a barrier too early is caught either way)
            const int t = threads - 1 - i;
            if (f[(size_t) t].done) continue;
            emu::B.cur = t;
            swapcontext(&emu::B.home, &f[(size_t) t].ctx);
            left = left || !f[(size_t) t].done;
        }
    }
}

// split > 0: a decode pass's, its keys over that many blocks and their sums merged here as k_attn_merge merges them; its
// first position half on the "device"; keys up to pos0 + last only (last < T - 1: the MTP drafter's queries)
template <int D, int DR = 0>
static bool one(int T, int Hq, int Hk, int hb, int pos0, int window, int ring, bool with_sinks, int split = 0,
                int last = 1 << 20, float scale = 1.0f) {
    std::mt19937 rng((unsigned) (D + T * 7 + pos0 * 31 + Hq));
    std::normal_distribution<float> nd;
    const float qs = 10.0f / std::sqrt((float) D);   // (scores of tens, as a model's)
    std::vector<float> q((size_t) T * Hq * D), out(q.size(), -7.0f), sinks((size_t) Hq);
    std::vector<uint16_t> K((size_t) ring * Hk * D, 0x7e00), V(K);   // (never written slots hold NaNs)
    // MLA (DR > 0): rows [head][token] as the engine's, the rope's part apart
    std::vector<float> q2((size_t) T * Hq * std::max(1, DR));
    std::vector<uint16_t> K2((size_t) ring * std::max(1, DR), 0x7e00);
    const size_t tok = DR ? D : (size_t) Hq * D, head = DR ? (size_t) T * D : D;
    for (float& v : q) v = nd(rng) * qs;
    for (float& v : q2) v = nd(rng) * qs;
    for (float& v : sinks) v = 5.0f + nd(rng);
    const int first = std::max(0, pos0 + T - ring);
    for (int p = first; p < pos0 + T; ++p)
        for (int i = 0; i < Hk * D; ++i) {
            K[(size_t) (p % ring) * Hk * D + i] = g4pa::f_half(nd(rng));
            V[(size_t) (p % ring) * Hk * D + i] = DR ? K[(size_t) (p % ring) * Hk * D + i] : g4pa::f_half(nd(rng));
        }
    for (int p = first; p < pos0 + T; ++p)
        for (int i = 0; i < DR; ++i) K2[(size_t) (p % ring) * DR + i] = g4pa::f_half(nd(rng));
    const int tb = g4pa::NQ / hb, dpos = pos0 / 2;
    std::vector<float> part((size_t) T * Hq * std::max(1, split) * (D + 2), std::nanf(""));
    for (int z = 0; z < split; ++z)
        for (int y = 0; y < Hq / hb; ++y)
            for (int x = 0; x < (T + tb - 1) / tb; ++x) {
                emu::block_idx = {x, y, z};
                run_block(D / 2, [&] {
                    g4pa::Dec dec;
                    dec.part = part.data(), dec.pos = &dpos, dec.n = split, dec.last = pos0 + last, dec.scale = scale;
                    g4pa::k_prompt_attn<D, DR, false, true>({q.data(), tok, head}, K.data(), DR ? nullptr : V.data(),
                                                           {nullptr, 0, 0}, T, Hq, Hk, hb, pos0 - dpos, window, ring, nullptr,
                                                           {q2.data(), (size_t) DR, (size_t) T * DR}, K2.data(), dec);
                });
            }
    for (int t = 0; split > 0 && t < T; ++t)
        for (int h = 0; h < Hq; ++h) {
            const float* p = part.data() + ((size_t) t * Hq + h) * split * (D + 2);
            float m = with_sinks ? sinks[(size_t) h] : -INFINITY, l = with_sinks ? 1.0f : 0.0f;
            const float sk = m;
            for (int z = 0; z < split; ++z) if (p[z * (D + 2) + D + 1] > 0) m = std::max(m, p[z * (D + 2) + D]);
            if (with_sinks) l = std::exp(sk - m);
            for (int z = 0; z < split; ++z) if (p[z * (D + 2) + D + 1] > 0) l += p[z * (D + 2) + D + 1] * std::exp(p[z * (D + 2) + D] - m);
            for (int d = 0; d < D; ++d) {
                float o = 0;
                for (int z = 0; z < split; ++z) {
                    const float* pz = p + z * (D + 2);
                    if (pz[D + 1] > 0 || pz[D + 1] != pz[D + 1]) o += pz[d] * std::exp(pz[D] - m);
                }
                out[(size_t) t * tok + (size_t) h * head + d] = o / l;
            }
        }
    const auto prompt = [&](const float* from, float* to) {
        for (int y = 0; y < Hq / hb; ++y)
            for (int x = 0; x < (T + tb - 1) / tb; ++x) {
                emu::block_idx = {x, y, 0};
                run_block(D / 2, [&] {
                    g4pa::k_prompt_attn<D, DR>({from, tok, head}, K.data(), DR ? nullptr : V.data(), {to, tok, head}, T, Hq,
                                               Hk, hb, pos0, window, ring, with_sinks ? sinks.data() : nullptr,
                                               {q2.data(), (size_t) DR, (size_t) T * DR}, K2.data());
                });
            }
    };
    bool same = true;   // (the values in the queries' place: the same bits)
    if (split == 0) {
        prompt(q.data(), out.data());
        std::vector<float> in_place = q;
        prompt(in_place.data(), in_place.data());
        same = std::memcmp(in_place.data(), out.data(), out.size() * 4) == 0;
    }
    double worst = 0, largest = 0;
    bool nan = false;
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < Hq; ++h) {
            const int kh = h / (Hq / Hk), lo = window > 0 ? std::max(0, pos0 + t - window + 1) : 0,
                      qp = std::min(pos0 + t, pos0 + (split > 0 ? last : T));
            const float *qv = q.data() + (size_t) t * tok + (size_t) h * head, *qr = q2.data() + ((size_t) h * T + t) * DR;
            std::vector<double> s;
            double m = with_sinks ? sinks[(size_t) h] : -1e300, sum = 0;
            for (int p = lo; p <= qp; ++p) {
                double v = 0;
                for (int d = 0; d < D; ++d)
                    v += (double) qv[d] * g4pa::half_f(K[((size_t) (p % ring) * Hk + kh) * D + d]);
                for (int d = 0; d < DR; ++d) v += (double) qr[d] * g4pa::half_f(K2[(size_t) (p % ring) * DR + d]);
                v *= scale;
                s.push_back(v);
                m = std::max(m, v);
            }
            for (double& v : s) sum += v = std::exp(v - m);
            if (with_sinks) sum += std::exp(sinks[(size_t) h] - m);
            for (int d = 0; d < D; ++d) {
                double o = 0;
                for (int p = lo; p <= qp; ++p)
                    o += s[(size_t) (p - lo)] / sum * g4pa::half_f(V[((size_t) (p % ring) * Hk + kh) * D + d]);
                const float got = out[(size_t) t * tok + (size_t) h * head + d];
                nan = nan || got != got;
                worst = std::max(worst, std::fabs(got - o));
                largest = std::max(largest, std::fabs(o));
            }
        }
    const bool ok = !nan && worst < 2e-3 * largest && same;
    std::printf("%s D %3d + %2d, T %3d at %4d, heads %2d / %d (%d a block), window %3d, ring %4d, splits %2d%s: off by %.1e of %.2f%s%s\n",
                ok ? "ok  " : "BAD ", D, DR, T, pos0, Hq, Hk, hb, window, ring, split, with_sinks ? ", a sink" : "", worst, largest,
                nan ? ", NaNs" : "", same ? "" : ", not the same in place");
    return ok;
}

int main() {
    bool ok = true;
    ok &= one<256>(40, 2, 2, 1, 0, 0, 64, false);         // the first pass, every head its own keys
    ok &= one<256>(33, 2, 2, 1, 190, 60, 128, false);     // a sliding window round its ring
    ok &= one<512>(17, 8, 2, 4, 50, 0, 80, false);        // grouped heads, all the keys
    ok &= one<512>(8, 4, 2, 2, 0, 0, 8, false);           // fewer keys than a step
    ok &= one<128>(37, 8, 1, 8, 90, 0, 200, false);
    ok &= one<128>(20, 12, 2, 2, 30, 0, 64, true);        // heads not a power of two; a sink
    ok &= one<64>(35, 4, 1, 4, 13, 24, 64, false);
    ok &= one<64>(1, 32, 1, 32, 77, 0, 100, true);
    ok &= one<512, 64>(11, 20, 1, 4, 41, 0, 64, false);   // MLA: GLM-4.7-Flash's shape
    ok &= one<512, 32>(9, 16, 1, 16, 0, 0, 9, false);
    // a decode pass's splits: more of them than the keys fill, a window round its ring, the drafter's query, a sink, MLA
    ok &= one<512>(5, 8, 2, 4, 700, 0, 800, false, 6);
    ok &= one<512>(1, 8, 2, 4, 30, 0, 64, false, 18);
    ok &= one<256>(5, 8, 8, 1, 300, 256, 300, false, 3);
    ok &= one<256>(1, 4, 2, 2, 402, 200, 256, false, 4, -1);
    ok &= one<512>(1, 4, 2, 2, 203, 0, 256, false, 2, -4);
    ok &= one<128>(3, 32, 8, 4, 150, 0, 200, true, 5, 1 << 20, 0.5f);
    ok &= one<64>(2, 8, 2, 4, 90, 0, 100, true, 2);
    ok &= one<512, 64>(5, 20, 1, 4, 333, 0, 400, false, 4, 1 << 20, 0.7f);
    ok &= one<512, 64>(1, 20, 1, 20, 150, 0, 200, false, 3, 1 << 20, 0.7f);   // (as many heads a block as share the keys)
    ok &= one<512, 32>(5, 20, 1, 10, 97, 0, 200, false, 2);
    std::printf("prompt_attn_test: %s\n", ok ? "ok" : "FAILED");
    return ok ? 0 : 1;
}
