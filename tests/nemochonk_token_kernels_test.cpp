// nemochonk_token_kernels_test.cpp - the kernels of a generated token's CUDA graphs (src/nemochonk/token_kernels.cuh) on
// the CPU (cuda_on_cpu.hpp), against the kernels they replace, written out as plain loops: the same bits where they add in
// the same order (the recurrence, the experts' sum, the residual's write), the same choice where they choose (the
// experts, the indexer's positions), within rounding where the order is another (the attention).  No GPU needed.
#include "cuda_on_cpu.hpp"
#include "prompt_kernels.cuh"
#include "token_kernels.cuh"

#include <numeric>

static int fails = 0;
#define CHECK(x)                                                              \
    do {                                                                      \
        if (!(x)) { std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #x); ++fails; } \
    } while (0)

static std::mt19937 rng(11);
// (16-byte aligned, as the GPU's buffers are)
template <class T> struct Aligned {
    using value_type = T;
    Aligned() = default;
    template <class U> Aligned(const Aligned<U>&) {}
    T* allocate(size_t n) { return static_cast<T*>(::operator new(n * sizeof(T), std::align_val_t(16))); }
    void deallocate(T* p, size_t) { ::operator delete(p, std::align_val_t(16)); }
    template <class U> bool operator==(const Aligned<U>&) const { return true; }
};
using Floats = std::vector<float, Aligned<float>>;
using Halves = std::vector<__half, Aligned<__half>>;
static Floats rnd(size_t n, float s = 1.0f) {
    std::normal_distribution<float> d(0.0f, s);
    Floats v(n);
    for (float& x : v) x = d(rng);
    return v;
}
static Halves rnd_half(size_t n) {
    Halves v(n);
    for (__half& h : v) h.b = (uint16_t) ((rng() & 1) << 15 | (11 + rng() % 5) << 10 | (rng() & 1023));
    return v;
}
template <class V> static bool same_bits(const V& a, const V& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(a[0])) == 0;
}
static double worst(const Floats& a, const Floats& b) {
    double w = 0;
    for (size_t i = 0; i < a.size(); ++i) w = std::max(w, std::fabs((double) a[i] - b[i]) / (1e-3 + std::fabs((double) b[i])));
    return w;
}
static float tree(const float* v, int n = 32) {   // a warp's sum, as warp_sum adds it
    float a[32] = {};
    std::copy(v, v + n, a);
    for (int o = 16; o > 0; o >>= 1)
        for (int l = 0; l < o; ++l) a[l] += a[l + o];
    return a[0];
}
// block_sum over nw warps of the values a thread each has
static float block_tree(const std::vector<float>& v) {
    float red[32] = {};
    for (size_t w = 0; w * 32 < v.size(); ++w) red[w] = tree(&v[w * 32]);
    return tree(red);
}
static std::vector<nemo::TokRow> rows_at(int p, int T, unsigned seq) {
    std::vector<nemo::TokRow> r(T);
    for (int t = 0; t < T; ++t) r[t] = {p + t, p + t + 1, seq};
    return r;
}

static void test_begin() {
    const int T = 2, S = 3, E = 300;
    const auto in_rows = rnd((size_t) T * E);
    nemo::TokIn in{77, 5, 3, {}};
    std::iota(in.share, in.share + nemo::TOK_LAYERS, 1);
    std::vector<int> share(nemo::TOK_LAYERS);
    const std::vector<int2> delta = {{4, 9}, {0, -1}, {7, 2}, {1, 1}};   // (the last one past n_delta)
    std::vector<int> tab(8, -1), want = {-1, -1, -1, -1, 9, -1, -1, 2};
    tab[0] = 3;
    std::vector<nemo::TokRow> row(T);
    Floats st((size_t) T * S * E);
    launch(3, 1, 256, [&] { nemo::k_tok_begin(&in, in_rows.data(), delta.data(), row.data(), tab.data(), share.data(), st.data(), T, S, E); });
    CHECK(tab == want);
    CHECK(std::equal(share.begin(), share.end(), in.share));
    CHECK(row[1].pos == 78 && row[1].n == 79 && row[1].seq == 5 && row[0].pos == 77);
    bool same = true;
    for (int t = 0; t < T; ++t)
        for (int s = 0; s < S; ++s)
            for (int j = 0; j < E; ++j) same &= st[((size_t) t * S + s) * E + j] == in_rows[(size_t) t * E + j];
    CHECK(same);
}

// the picks against moe_batch's: std::partial_sort by selection, the lower expert first among equals
static void test_pick() {
    const int T = 3, n = 512, used = 10, m = 768;
    auto logits = rnd((size_t) T * n, 2.0f);
    auto bias = rnd(n, 0.05f);
    for (int e = 0; e < n; e += 3) logits[n + e] = 6.0f, bias[e] = 0.0f;   // (row 1: more equals than picks)
    std::vector<int> tab(n);
    for (int e = 0; e < n; ++e) tab[e] = e % 4 == 1 ? e / 4 : e % 4 == 3 ? -1 : -2 - e / 2;   // (cached, nowhere, pinned)
    const auto lat = rnd((size_t) T * m);
    auto row = rows_at(10, T, 42);
    std::vector<const unsigned char*> slots, ram;   // (places of different sizes)
    for (size_t i = 0; i < (size_t) n; ++i) {
        slots.push_back((const unsigned char*) (0x1000 + i * i * 256));
        ram.push_back((const unsigned char*) (0x100000000 + i * i * 256));
    }
    std::vector<const unsigned char*> from((size_t) T * nemo::TOK_OWN);
    for (int kind = 0; kind < 4; ++kind) {
        const int on_logits = kind & 1;
        const unsigned char* room = kind & 2 ? (const unsigned char*) 0x800000 : nullptr;   // (nullptr: no pinned RAM)
        const int share = kind == 2 ? 100 : 256;
        std::fill(from.begin(), from.end(), slots[0]);
        std::vector<const unsigned char*> at((size_t) T * used), later(at.size());
        const bool apart = kind == 3;
        Floats wts((size_t) T * used), h_lat((size_t) T * m);
        std::vector<nemo::TokPub> pub(T);
        launch(T, 1, 256, [&] {
            nemo::k_tok_pick(logits.data(), bias.data(), tab.data(), slots.data(), ram.data(), &share, room, 100, from.data(), at.data(),
                             apart ? later.data() : nullptr, wts.data(), n, used, 1.5f, 1, on_logits, row.data(), lat.data(), m, h_lat.data(), pub.data());
        });
        CHECK(same_bits(h_lat, lat));
        for (int t = 0; t < T; ++t) {
            std::vector<float> prob(n), sel(n);
            std::vector<int> ord(n);
            std::iota(ord.begin(), ord.end(), 0);
            for (int e = 0; e < n; ++e) {
                const float x = logits[(size_t) t * n + e];
                prob[e] = 1.0f / (1.0f + std::exp(-x));
                sel[e] = (on_logits ? x : prob[e]) + bias[e];
            }
            std::partial_sort(ord.begin(), ord.begin() + used, ord.end(),
                              [&](int a, int b) { return sel[a] > sel[b] || (sel[a] == sel[b] && a < b); });
            float sum = 0.0f;
            for (int i = 0; i < used; ++i) sum += prob[ord[i]];
            bool ids = true, w = true, where = true;
            int absent = 0, k = 0;
            for (int i = 0; i < used; ++i) absent += tab[ord[i]] < 0;
            const int most = room ? std::min(nemo::TOK_OWN, (absent * share + 128) / 256) : 0;
            unsigned bits = 0;
            for (int i = 0; i < used; ++i) {
                const int e = ord[i];
                ids &= pub[t].ids[i] == e;
                w &= wts[(size_t) t * used + i] == prob[e] / sum * 1.5f;
                const unsigned char* want = tab[e] < 0 ? nullptr : slots[tab[e]];
                if (tab[e] < -1 && k < most) {
                    want = room + (t * nemo::TOK_OWN + k) * 100;
                    where &= from[(size_t) t * nemo::TOK_OWN + k] == ram[-2 - tab[e]];
                    bits |= 1u << i;
                    ++k;
                    if (apart) std::swap(at[(size_t) t * used + i], later[(size_t) t * used + i]);
                }
                where &= at[(size_t) t * used + i] == want && later[(size_t) t * used + i] == nullptr;
            }
            for (int j = k; j < nemo::TOK_OWN; ++j) where &= from[(size_t) t * nemo::TOK_OWN + j] == (room ? nullptr : slots[0]);
            CHECK(pub[t].own == bits);
            CHECK(!room || share < 256 || t != 1 || k > 1);
            CHECK(ids);
            CHECK(w);
            CHECK(where);
            CHECK(pub[t].flag == 42);
        }
        launch(T, 1, 256, [&] { nemo::k_tok_guess(logits.data(), bias.data(), n, used, on_logits, row.data(), pub.data()); });
        for (const nemo::TokPub& p : pub) CHECK(std::equal(p.guess, p.guess + used, p.ids) && p.gflag == 42);
    }
    // two of a row's experts, none of the next's, brought in
    const size_t bytes = 5 * 1024 + 16, slot = 6 * 1024;
    std::vector<uint4> pinned(3 * slot / 16), vram((size_t) 2 * nemo::TOK_OWN * slot / 16);
    for (size_t i = 0; i < pinned.size(); ++i) pinned[i].x = pinned[i].w = (unsigned) i + 1, pinned[i].y = pinned[i].z = 7;
    for (uint4& v : vram) v.x = v.y = v.z = v.w = 0;
    std::vector<const unsigned char*> take((size_t) 2 * nemo::TOK_OWN, nullptr);
    take[0] = (const unsigned char*) pinned.data() + 2 * slot;
    take[1] = (const unsigned char*) pinned.data();
    unsigned done = 41, late = 0;
    const auto fetch = [&] {
        launch(1, 2, 256, [&] { nemo::k_tok_fetch<4>(take.data(), (unsigned char*) vram.data(), slot, bytes, row.data(), &done, &late); });
    };
    fetch();
    CHECK(late == 0);
    launch(1, 1, 1, [&] { nemo::k_tok_done(row.data(), &done); });
    fetch();
    CHECK(done == 42 && late == 42);
    bool same = true;
    for (size_t i = 0; i < vram.size(); ++i) {
        const size_t j = i / (slot / 16), at = i % (slot / 16);
        const unsigned want = j < 2 && at * 16 < bytes ? (unsigned) ((j == 0 ? 2 * slot / 16 : 0) + at) + 1 : 0;
        same &= vram[i].x == want && vram[i].w == want;
    }
    CHECK(same);

    // a router of NaNs: experts that exist
    const int none = 0;
    for (float& x : logits) x = NAN;
    std::vector<const unsigned char*> at((size_t) T * used);
    Floats wts((size_t) T * used), h_lat((size_t) T * m);
    std::vector<nemo::TokPub> pub(T);
    launch(1, 1, 256, [&] {
        nemo::k_tok_pick(logits.data(), bias.data(), tab.data(), slots.data(), ram.data(), &none, nullptr, 100, from.data(), at.data(),
                         nullptr, wts.data(), n, used, 1.5f, 1, 0,
                         row.data(), lat.data(), m, h_lat.data(), pub.data());
    });
    CHECK(std::all_of(pub[0].ids, pub[0].ids + used, [&](int e) { return e >= 0 && e < n; }));
}

// the rows of a step picking together against each by itself: the same picks, weights and latents; of the layer's absent
// experts, once each, the share goes to the GPU, those of more rows first, one place for all the rows that have it.  In halves: the first one's in the first rows' rooms and in later, the rest in last
static void test_pick_rows() {
    const int n = 512, used = 10, m = 768;
    std::vector<const unsigned char*> slots, ram;
    for (size_t i = 0; i < (size_t) n; ++i) {
        slots.push_back((const unsigned char*) (0x1000 + i * 256));
        ram.push_back((const unsigned char*) (0x100000000 + i * 256));
    }
    const unsigned char* room = (const unsigned char*) 0x800000;
    long both = 0, most_used = 0;
    for (int kind = 0; kind < 24; ++kind) {
        const int T = 2 + kind % 3, share = kind % 12 < 3 ? 256 : kind % 12 < 6 ? 0 : 90 + 10 * (kind % 12), ahead = (T + 1) / 2;
        const bool halves = kind >= 12, apart = halves || kind % 2;
        const auto base = rnd(n, 2.0f), bias = rnd(n, 0.05f), lat = rnd((size_t) T * m);
        auto logits = rnd((size_t) T * n, 1.0f);
        for (int i = 0; i < T * n; ++i) logits[i] += base[i % n];   // (rows alike: experts in common)
        std::vector<int> tab(n);
        for (int e = 0; e < n; ++e) tab[e] = e % 4 == 1 ? e / 4 : e % 8 == 3 ? -1 : -2 - e / 2;
        auto row = rows_at(10, T, 42);
        struct Out {
            std::vector<const unsigned char*> from, at, later, last;
            Floats wts, h_lat;
            std::vector<nemo::TokPub> pub;
        } a, b;
        for (Out* o : {&a, &b}) {
            o->from.assign((size_t) T * nemo::TOK_OWN, slots[0]);
            o->at.resize((size_t) T * used);
            o->later.resize(o->at.size());
            o->last.resize(o->at.size());
            o->wts.resize(o->at.size());
            o->h_lat.resize((size_t) T * m);
            o->pub.resize(T);
        }
        {
            Out& o = a;
            launch(T, 1, 256, [&] {
                nemo::k_tok_pick(logits.data(), bias.data(), tab.data(), slots.data(), ram.data(), &share, room, 100, o.from.data(), o.at.data(),
                                 apart ? o.later.data() : nullptr, o.wts.data(), n, used, 1.5f, 1, kind & 1, row.data(), lat.data(), m, o.h_lat.data(), o.pub.data());
            });
        }
        launch(1, 1, T * 256, [&] {
            nemo::k_tok_pick_rows(logits.data(), bias.data(), tab.data(), slots.data(), ram.data(), &share, room, 100, b.from.data(), b.at.data(),
                                  apart ? b.later.data() : nullptr, halves ? b.last.data() : nullptr, ahead, b.wts.data(), n, used, 1.5f, 1, kind & 1,
                                  row.data(), lat.data(), m, b.h_lat.data(), b.pub.data());
        });
        CHECK(same_bits(a.wts, b.wts) && same_bits(b.h_lat, lat));
        std::vector<int> count(n), absent, pinned;
        for (int t = 0; t < T; ++t) {
            CHECK(std::equal(a.pub[t].ids, a.pub[t].ids + used, b.pub[t].ids) && b.pub[t].flag == 42);
            for (int i = 0; i < used; ++i) ++count[b.pub[t].ids[i]];
        }
        for (int e = 0; e < n; ++e)
            if (count[e] && tab[e] < 0) {
                absent.push_back(e);
                if (tab[e] < -1) pinned.push_back(e);
            }
        const int take = std::min({(int) pinned.size(), T * nemo::TOK_OWN, ((int) absent.size() * share + 128) / 256});
        // (the expert each place of the room is for)
        std::vector<const unsigned char*> in((size_t) T * nemo::TOK_OWN, nullptr);
        std::vector<int> taken(n);
        bool where = true;
        int ones = 0, others = 0;   // (in the first rows' rooms, in the others')
        for (int t = 0; t < T; ++t)
            for (int i = 0; i < used; ++i) {
                const size_t p = (size_t) t * used + i;
                const int e = b.pub[t].ids[i];
                const bool own = b.pub[t].own >> i & 1u;
                const unsigned char* got = b.at[p] ? b.at[p] : b.later[p] ? b.later[p] : b.last[p];
                where &= (b.at[p] != nullptr) + (b.later[p] != nullptr) + (b.last[p] != nullptr) == (got != nullptr) && (own && apart) == (got && !b.at[p]);
                if (!own) {
                    where &= got == (tab[e] < 0 ? nullptr : slots[tab[e]]);
                    continue;
                }
                const size_t to = (size_t) (got - room) / 100;
                where &= tab[e] < -1 && (got - room) % 100 == 0 && to < in.size() && (!in[to] || in[to] == ram[-2 - tab[e]]);
                if (!where) break;
                if (!in[to]) ++(to < (size_t) ahead * nemo::TOK_OWN ? ones : others);
                where &= !halves || (to < (size_t) ahead * nemo::TOK_OWN) == (b.later[p] != nullptr);
                in[to] = ram[-2 - tab[e]];
                ++taken[e];
            }
        CHECK(where);
        CHECK(in == b.from);
        CHECK(!halves || (ones >= others && (ones - others < 2 || others == (T - ahead) * nemo::TOK_OWN)));
        for (int t = 0; t < T; ++t)   // (k_tok_fetch stops at a row's first empty place)
            for (int j = 1; j < nemo::TOK_OWN; ++j) CHECK(!b.from[(size_t) t * nemo::TOK_OWN + j] || b.from[(size_t) t * nemo::TOK_OWN + j - 1]);
        int k = 0, least = T, left = 0;
        for (int e : pinned) {
            CHECK(taken[e] == 0 || taken[e] == count[e]);
            if (taken[e]) ++k, least = std::min(least, count[e]), both += count[e] > 1;
            else left = std::max(left, count[e]);
        }
        CHECK(k == take && (take == 0 || least >= left));
        most_used = std::max(most_used, (long) k);
    }
    CHECK(both > 0 && most_used > nemo::TOK_OWN);
}

static void test_router() {
    const int T = 2, n_in = 768, n_out = 13;
    const auto x = rnd((size_t) T * n_in);
    Floats W = rnd((size_t) n_in * n_out), y((size_t) T * n_out), yb(y.size());
    std::vector<uint16_t> b;
    for (float& w : W) {
        w = std::bit_cast<float>(std::bit_cast<uint32_t>(w) & 0xFFFF0000u);
        b.push_back((uint16_t) (std::bit_cast<uint32_t>(w) >> 16));
    }
    launch(2, T, 256, [&] { nemo::k_tok_router(W.data(), x.data(), y.data(), n_in, n_out); });
    launch(2, T, 256, [&] { nemo::k_tok_router(b.data(), x.data(), yb.data(), n_in, n_out); });
    CHECK(same_bits(y, yb));
    bool close = true;
    for (int t = 0; t < T; ++t)
        for (int o = 0; o < n_out; ++o) {
            double s = 0;
            for (int i = 0; i < n_in; ++i) s += (double) W[(size_t) o * n_in + i] * x[(size_t) t * n_in + i];
            close &= std::fabs(y[(size_t) t * n_out + o] - s) < 1e-4;
        }
    CHECK(close);
}

static void test_sum_write() {
    const int T = 2, used = 10, m = 768;
    auto yh = rnd((size_t) 4 * m);
    const auto y = rnd((size_t) T * used * m), wts = rnd((size_t) T * used), norm = rnd(m);
    std::vector<int> src((size_t) T * used, -1);
    src[3] = 0; src[9] = 1; src[10] = 3; src[14] = 2;
    Floats got((size_t) T * m), want(got.size());
    for (int t = 0; t < T; ++t) {
        std::vector<float> a(m, 0.0f), sq(256, 0.0f);
        for (int k = 0; k < used; ++k) {
            const size_t p = (size_t) t * used + k;
            for (int j = 0; j < m; ++j)
                a[j] = std::fmaf(wts[p], src[p] < 0 ? y[p * m + j] : yh[(size_t) src[p] * m + j], a[j]);
        }
        for (int j = 0; j < m; ++j) sq[j / 4] += a[j] * a[j];
        const float r = rsqrtf(block_tree(sq) / m + 1e-5f);
        for (int j = 0; j < m; ++j) want[(size_t) t * m + j] = a[j] * r * norm[j];
    }
    const std::vector<nemo::TokRow> row(T, {5, 6, 7u});
    volatile unsigned go = 7, held = 0;
    const auto sum = [&] {
        launch(T, 1, 256, [&] {
            nemo::k_tok_sum(row.data(), &go, &held, src.data(), y.data(), yh.data(), wts.data(), norm.data(), got.data(), used, m, 1e-5f);
        });
    };
    sum();
    CHECK(same_bits(got, want) && held == 0);
    // launched ahead: the sources and the host's outputs come once it waits
    const std::vector<int> then = src;
    const Floats yh_then = yh;
    std::fill(src.begin(), src.end(), -1);
    std::fill(yh.begin(), yh.end(), 0.0f);
    go = 6;
    std::thread host([&] {
        while (held != 7) std::this_thread::yield();
        src = then;
        yh = yh_then;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        go = 7;
    });
    sum();
    host.join();
    CHECK(same_bits(got, want));

    // the streams' weighted sum
    const int E = 3072;
    const auto in = rnd((size_t) T * 4 * E), ws = rnd(4), nrm = rnd(E);
    Floats rd((size_t) T * E);
    launch(T, 1, 1024, [&] { nemo::k_tok_read(in.data(), 4, E, ws.data(), nrm.data(), rd.data(), 1e-5f); });
    bool close = true;
    for (int t = 0; t < T; ++t) {
        std::vector<double> v(E);
        double s2 = 0;
        for (int i = 0; i < E; ++i) {
            for (int s = 0; s < 4; ++s) v[i] += (double) ws[s] * in[((size_t) t * 4 + s) * E + i];
            s2 += v[i] * v[i];
        }
        for (int i = 0; i < E; ++i) close &= std::fabs(rd[(size_t) t * E + i] - v[i] * nrm[i] / std::sqrt(s2 / E + 1e-5)) < 1e-5;
    }
    CHECK(close);

    const int S = 3, n = 300;
    auto st = rnd((size_t) T * S * n);
    const auto mix = rnd(S * S), w = rnd(S), a = rnd((size_t) T * n), b = rnd((size_t) T * n);
    Floats want_s = st;
    for (int t = 0; t < T; ++t)
        for (int i = 0; i < n; ++i)
            for (int s = 0; s < S; ++s) {
                float v = w[s] * (a[(size_t) t * n + i] + b[(size_t) t * n + i]);
                for (int q = 0; q < S; ++q) v += mix[s * S + q] * st[((size_t) t * S + q) * n + i];
                want_s[((size_t) t * S + s) * n + i] = v;
            }
    launch(2, T, 256, [&] {
        nemo::k_tok_write(st.data(), S, n, mix.data(), w.data(), a.data(), b.data(), (size_t) S * n, n);
    });
    CHECK(same_bits(st, want_s));

    const auto lg = rnd(1030);
    Floats to(1030);
    launch(2, 1, 256, [&] { nemo::k_tok_to_host(lg.data(), to.data(), 1030); });
    CHECK(same_bits(lg, to));
}

// k_conv_silu, k_gdp, k_mul_silu, k_rms_rows and k_mul for T tokens, one after the other, with the state after each
static void test_recurrence() {
    constexpr int DK = 128, DV = 64, R = 3;
    const int H = 2, T = 3, C = H * DK + R * H * (DK + DV), nq = H * DK, nk = R * H * DK, nv = R * H * DV;
    const auto q = rnd((size_t) T * nq), k = rnd((size_t) T * nk), v = rnd((size_t) T * nv), w = rnd((size_t) C * 4),
               gate = rnd((size_t) T * H * DV), beta = rnd((size_t) T * R * H), dt_b = rnd(H), norm = rnd((size_t) H * DV);
    auto alpha = rnd((size_t) T * H, 3.0f);
    alpha[1] = 25.0f;   // (past the softplus' short cut)
    const std::vector<float> a = {-0.3f, -0.02f};
    const Floats conv0 = rnd((size_t) 3 * C), state0 = rnd((size_t) H * DK * DV, 0.1f);
    Floats cs = conv0, st = state0, mixed((size_t) T * C), out((size_t) T * H * DV);
    std::vector<Floats> snap_c, snap_s;
    for (int t = 0; t < T; ++t) {
        float* mx = &mixed[(size_t) t * C];
        for (int c = 0; c < C; ++c) {
            const float xi = c < nq ? q[(size_t) t * nq + c] : c < nq + nk ? k[(size_t) t * nk + c - nq] : v[(size_t) t * nv + c - nq - nk];
            const float val = w[c * 4] * cs[c] + w[c * 4 + 1] * cs[C + c] + w[c * 4 + 2] * cs[2 * C + c] + w[c * 4 + 3] * xi;
            cs[c] = cs[C + c];
            cs[C + c] = cs[2 * C + c];
            cs[2 * C + c] = xi;
            mx[c] = val / (1.0f + std::exp(-val));
        }
        for (int h = 0; h < H; ++h) {
            float* S = &st[(size_t) h * DK * DV];
            float u[4][DK];
            for (int i = 0; i < 4; ++i) {
                const float* x = mx + (size_t) i * H * DK + h * DK;
                std::vector<float> sq(DK);
                for (int j = 0; j < DK; ++j) sq[j] = x[j] * x[j];
                const float n = rsqrtf(block_tree(sq) + 1e-6f);
                for (int j = 0; j < DK; ++j) u[i][j] = x[j] * n;
            }
            const float y = alpha[(size_t) t * H + h] + dt_b[h], sp = y > 20.0f ? y : log1pf(expf(y));
            const float g = std::fmin(std::fmax(sp * a[h], -4.0f), 0.0f), decay = expf(g);
            for (int i = 0; i < DK * DV; ++i) S[i] *= decay;
            const auto column = [&](const float* x, int j) {
                float p[4] = {0, 0, 0, 0};
                for (int i = 0; i < DK; ++i) p[i & 3] += S[i * DV + j] * x[i];
                return (p[0] + p[1]) + (p[2] + p[3]);
            };
            for (int r = 0; r < R; ++r) {
                const float b = 1.0f / (1.0f + expf(-beta[((size_t) t * R + r) * H + h]));
                float delta[DV];
                for (int j = 0; j < DV; ++j)
                    delta[j] = (mx[(size_t) H * DK * (1 + R) + r * H * DV + h * DV + j] - column(u[1 + r], j)) * b;
                for (int i = 0; i < DK; ++i)
                    for (int j = 0; j < DV; ++j) S[i * DV + j] += u[1 + r][i] * delta[j];
            }
            float* o = &out[((size_t) t * H + h) * DV];
            std::vector<float> sq(DV);
            for (int j = 0; j < DV; ++j) {
                const float gt = gate[((size_t) t * H + h) * DV + j];
                o[j] = column(u[0], j) * rsqrtf((float) DK) * (gt / (1.0f + expf(-gt)));
                sq[j] = o[j] * o[j];
            }
            const float r = rsqrtf(block_tree(sq) / DV + 1e-5f);
            for (int j = 0; j < DV; ++j) o[j] = o[j] * r * norm[(size_t) h * DV + j];
        }
        snap_c.push_back(cs);
        snap_s.push_back(st);
    }
    Floats gc = conv0, gs = state0, gm(mixed.size()), go(out.size());
    std::vector<Floats> sc(2, Floats(cs.size())), ss(2, Floats(st.size()));
    launch((C + 255) / 256, 1, 256, [&] {
        nemo::k_tok_conv(q.data(), k.data(), v.data(), nq, nk, gc.data(), w.data(), gm.data(), C, T,
                         nemo::TokSnaps{{sc[0].data(), sc[1].data(), nullptr}});
    });
    CHECK(same_bits(gm, mixed));
    launch(H, 1, 256, [&] {
        nemo::k_tok_gdp<DK, DV, R>(gm.data(), alpha.data(), beta.data(), gate.data(), dt_b.data(), a.data(), norm.data(),
                                   -4.0f, 1e-5f, gs.data(), go.data(), H, T, C, nemo::TokSnaps{{ss[0].data(), ss[1].data(), nullptr}});
    });
    CHECK(same_bits(go, out));
    CHECK(same_bits(gc, snap_c[2]) && same_bits(gs, snap_s[2]));
    CHECK(same_bits(sc[0], snap_c[0]) && same_bits(sc[1], snap_c[1]));
    CHECK(same_bits(ss[0], snap_s[0]) && same_bits(ss[1], snap_s[1]));
}

static void test_keys() {
    const int T = 2, p = 5;
    const auto k = rnd((size_t) T * 256), v = rnd((size_t) T * 256), ik = rnd((size_t) T * 128), w = rnd(128), b = rnd(128);
    Halves K((size_t) 8 * 256), V(K), IK((size_t) 8 * 128), K2(K), V2(V), IK2(IK);
    const auto row = rows_at(p, T, 1);
    for (int t = 0; t < T; ++t) {
        for (int i = 0; i < 256; ++i) {
            K2[(size_t) (p + t) * 256 + i] = __float2half(k[(size_t) t * 256 + i]);
            V2[(size_t) (p + t) * 256 + i] = __float2half(v[(size_t) t * 256 + i]);
        }
        const std::vector<float> x(&ik[(size_t) t * 128], &ik[(size_t) t * 128] + 128);   // (k_layernorm's sums)
        const float mu = block_tree(x) / 128;
        std::vector<float> sq(128);
        for (int i = 0; i < 128; ++i) sq[i] = (x[i] - mu) * (x[i] - mu);
        const float r = rsqrtf(block_tree(sq) / 128 + 1e-6f);
        for (int i = 0; i < 128; ++i) IK2[(size_t) (p + t) * 128 + i] = __float2half((x[i] - mu) * r * w[i] + b[i]);
    }
    launch(T, 1, 256, [&] {
        nemo::k_tok_keys(k.data(), v.data(), ik.data(), w.data(), b.data(), 1e-6f, K.data(), V.data(), IK.data(), row.data());
    });
    CHECK(same_bits(K, K2) && same_bits(V, V2) && same_bits(IK, IK2));
}

static void test_scores() {
    constexpr int H = 4, D = 128;
    const int T = 2, p0 = 150, P = 152, blocks = 5;
    const auto q = rnd((size_t) T * H * D), w = rnd((size_t) T * H);
    const auto K = rnd_half((size_t) P * D);
    const auto row = rows_at(p0, T, 1);
    Floats want((size_t) T * P, -1.0f), got(want);
    for (int t = 0; t < T; ++t)
        for (int p = 0; p < p0 + t + 1; ++p) {
            double tot = 0;
            for (int h = 0; h < H; ++h) {
                double v = 0;
                for (int d = 0; d < D; ++d) v += (double) q[((size_t) t * H + h) * D + d] * __half2float(K[(size_t) p * D + d]);
                tot += std::max(v, 0.0) * w[(size_t) t * H + h] * 0.25;
            }
            want[(size_t) t * P + p] = (float) tot;
        }
    launch(blocks, T, 256, [&] { nemo::k_tok_scores(q.data(), K.data(), w.data(), 0.25f, got.data(), P, row.data(), blocks); });
    CHECK(worst(got, want) < 1e-3);   // (a row past its positions: untouched)
}

static void test_topk() {
    const int k = 100, sst = 2404;
    const auto check = [&](const Floats& sc, int p, int T) {
        const auto row = rows_at(p, T, 1);
        std::vector<int> got((size_t) T * k, -7), want((size_t) T * k, -1);
        for (int t = 0; t < T; ++t) {
            const int n = p + t + 1, c = std::min(n, k);
            std::vector<int> ord(n);
            std::iota(ord.begin(), ord.end(), 0);
            const float* s = &sc[(size_t) t * sst];
            std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return s[a] > s[b]; });
            std::sort(ord.begin(), ord.begin() + c);
            std::copy(ord.begin(), ord.begin() + c, want.begin() + (long) t * k);
        }
        launch(T, 1, 256, [&] { nemo::k_tok_topk(sc.data(), sst, got.data(), k, row.data()); });
        CHECK(got == want);
        std::fill(got.begin(), got.end(), -7);
        launch(T, 1, 256, [&] { nemo::k_tok_topk(sc.data(), sst, got.data(), k, nullptr, p + 1); });
        CHECK(got == want);
    };
    auto sc = rnd((size_t) 2 * sst);
    check(sc, 2399, 2);
    check(sc, 98, 2);    // (99 and 100 positions: all of them)
    check(sc, 99, 2);    // (100 and 101)
    for (float& x : sc) x = std::round(x * 2.0f) / 2.0f;   // (many equals, 0 and -0 among them)
    check(sc, 2399, 2);
    for (float& x : sc) x = 1.0f + (float) (rng() % 900) * 1.1920929e-7f;   // (keys that part in their last bits only)
    check(sc, 2390, 1);
    std::fill(sc.begin(), sc.end(), 0.0f);
    check(sc, 1500, 1);
}

static void test_attention() {
    constexpr int H = 16, D = 256, SP = nemo::TOK_SPLITS;
    const int T = 2, P = 130, k = 70;
    const auto q = rnd((size_t) T * H * D);
    const auto K = rnd_half((size_t) P * D), V = rnd_half((size_t) P * D);
    std::vector<int> idx((size_t) T * k);
    for (int t = 0; t < T; ++t) {
        std::vector<int> all(P - 1 + t);
        std::iota(all.begin(), all.end(), 0);
        std::shuffle(all.begin(), all.end(), rng);
        std::sort(all.begin(), all.begin() + k);
        std::copy(all.begin(), all.begin() + k, idx.begin() + (long) t * k);
    }
    const auto check = [&](const int* ix, int p) {   // (rows at p, p + 1)
        const auto row = rows_at(p, T, 1);
        Floats want((size_t) T * H * D), got(want.size()), po((size_t) T * H * SP * D), pm((size_t) T * H * SP * 2);
        for (int t = 0; t < T; ++t)
            for (int h = 0; h < H; ++h) {
                const int cnt = ix ? std::min(k, p + t + 1) : p + t + 1;
                std::vector<double> e(cnt);
                double top = -1e30, z = 0;
                const auto at = [&](int j) { return (size_t) (ix ? ix[(size_t) t * k + j] : j) * D; };
                for (int j = 0; j < cnt; ++j) {
                    for (int d = 0; d < D; ++d) e[j] += (double) q[((size_t) t * H + h) * D + d] * __half2float(K[at(j) + d]) / 16;
                    top = std::max(top, e[j]);
                }
                for (double& v : e) z += v = std::exp(v - top);
                for (int d = 0; d < D; ++d) {
                    double o = 0;
                    for (int j = 0; j < cnt; ++j) o += e[j] * __half2float(V[at(j) + d]);
                    want[((size_t) t * H + h) * D + d] = (float) (o / z);
                }
            }
        launch(SP, T, 512, [&] { nemo::k_tok_attn(q.data(), K.data(), V.data(), ix, k, po.data(), pm.data(), row.data()); });
        launch(H, T, 256, [&] { nemo::k_tok_merge(po.data(), pm.data(), got.data()); });
        CHECK(worst(got, want) < 3e-3);
    };
    check(idx.data(), P - 2);
    check(nullptr, 19);   // (fewer positions than parts)
}

int main() {
    test_begin();
    test_pick();
    test_pick_rows();
    test_router();
    test_sum_write();
    test_recurrence();
    test_keys();
    test_scores();
    test_topk();
    test_attention();
    std::printf(fails ? "%d FAILED\n" : "nemochonk_token_kernels_test: ok\n", fails);
    return fails ? 1 : 0;
}
