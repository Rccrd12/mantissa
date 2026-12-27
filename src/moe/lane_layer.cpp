// src/moe/lane_layer.cpp - see include/strata/moe/lane_layer.hpp.  Built with AVX2 and FMA, as cpu_lane.cpp.
#include "strata/moe/lane_layer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace strata::moe::cpu {
namespace {
double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

#if defined(__AVX2__)
// 1 / (1 + e^-v) (Cephes' expf, v held to -87 .. 87)
inline __m256 logistic8(__m256 v) {
    v = _mm256_sub_ps(_mm256_setzero_ps(), _mm256_max_ps(_mm256_min_ps(v, _mm256_set1_ps(87.0f)), _mm256_set1_ps(-87.0f)));
    const __m256 k = _mm256_round_ps(_mm256_mul_ps(v, _mm256_set1_ps(1.44269504088896341f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256 f = _mm256_fnmadd_ps(k, _mm256_set1_ps(-2.12194440e-4f), _mm256_fnmadd_ps(k, _mm256_set1_ps(0.693359375f), v));
    __m256 e = _mm256_fmadd_ps(_mm256_set1_ps(1.9875691500e-4f), f, _mm256_set1_ps(1.3981999507e-3f));
    e = _mm256_fmadd_ps(e, f, _mm256_set1_ps(8.3334519073e-3f));
    e = _mm256_fmadd_ps(e, f, _mm256_set1_ps(4.1665795894e-2f));
    e = _mm256_fmadd_ps(e, f, _mm256_set1_ps(1.6666665459e-1f));
    e = _mm256_fmadd_ps(e, f, _mm256_set1_ps(5.0000001201e-1f));
    const __m256 one = _mm256_set1_ps(1.0f);
    e = _mm256_fmadd_ps(_mm256_mul_ps(e, f), f, _mm256_add_ps(f, one));
    e = _mm256_mul_ps(e, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(k), _mm256_set1_epi32(127)), 23)));
    return _mm256_div_ps(one, _mm256_add_ps(one, e));
}
#endif
}  // namespace

void gated(const float* g, const float* u, float* y, int n, bool silu) {
    // GELU's tanh form is a logistic too: (1 + tanh v) / 2 = 1 / (1 + e^-2v)
    constexpr float k2 = 2.0f * 0.7978845608028654f, c3 = 0.044715f;
    int i = 0;
#if defined(__AVX2__)
    for (; i + 8 <= n; i += 8) {
        const __m256 x = _mm256_loadu_ps(g + i);
        const __m256 v = silu ? x
                              : _mm256_mul_ps(_mm256_set1_ps(k2),
                                              _mm256_fmadd_ps(_mm256_mul_ps(_mm256_set1_ps(c3), x), _mm256_mul_ps(x, x), x));
        _mm256_storeu_ps(y + i, _mm256_mul_ps(_mm256_mul_ps(x, logistic8(v)), _mm256_loadu_ps(u + i)));
    }
#endif
    for (; i < n; ++i) {
        const float x = g[i], v = silu ? x : k2 * (x + c3 * x * x * x);
        y[i] = x / (1.0f + std::exp(-v)) * u[i];
    }
}

LaneLayer::LaneLayer(Pool& pool)
    : pool_(pool), gu_q_(new Queue[kThreads + 1]), dn_q_(new Queue[kThreads + 1]), left_(new std::atomic<int>[kGroups]) {
    static std::atomic<uint64_t> lanes{0};
    id_ = ++lanes;
}

int LaneLayer::thread_index() {
    thread_local uint64_t lane = 0;
    thread_local int index = 0;
    if (lane != id_) {
        lane = id_;
        index = n_threads_.fetch_add(1);
    }
    return std::min(index, kThreads);   // (past the queues: whoever they are, they take anybody's items)
}

bool LaneLayer::takes(const LaneExperts& x) {
    return x.gu && x.dn && x.n_embd > 0 && x.n_ff > 0 && x.n_ff % kRows == 0 && supported(x.gu_type) && supported(x.dn_type);
}

void LaneLayer::guess(const LaneExperts& x, int layer, const int32_t* ids, int n, size_t max_bytes, const LaneStop& stop) {
    const double t0 = now();
    g_layer_ = -1;
    g_ids_.clear();
    const size_t each = x.gu_bytes + x.dn_bytes;
    for (int i = 0; i < n && (g_ids_.size() + 1) * each <= max_bytes; ++i)
        if (ids[i] >= 0 && std::find(g_ids_.begin(), g_ids_.end(), ids[i]) == g_ids_.end()) g_ids_.push_back(ids[i]);
    if (g_ids_.empty()) return;
    const int ch = x.n_ff / kRows, c2 = (x.n_embd + kRows - 1) / kRows, per = ch + c2, all = (int) g_ids_.size() * per;
    g_owner_.assign((size_t) all, -1);
    std::atomic<int> next{0};
    std::atomic<uint64_t> sink{0}, bytes{0};
    pool_.run(pool_.size(), [&](int) {
        const int w = thread_index();
        uint64_t acc = 0, got = 0;
        // (false: stopped, the part left unread)
        const auto read = [&](const uint8_t* p, size_t len) {
            for (size_t o = 0; o < len; o += 64) {
                if ((o & 4095) == 0 && stop.now()) return false;
                acc += *(const volatile uint64_t*) (p + o);
            }
            got += len;
            return true;
        };
        for (int i; !stop.now() && (i = next.fetch_add(1, std::memory_order_relaxed)) < all;) {
            const size_t e = (size_t) g_ids_[i / per];
            const int c = i % per;
            bool whole;
            if (c < ch) {
                const uint8_t* W = x.gu + e * x.gu_bytes;
                whole = read(W + (size_t) c * kRows * x.gu_row, kRows * x.gu_row) &&
                        read(W + (size_t) (x.n_ff + c * kRows) * x.gu_row, kRows * x.gu_row);
            } else {
                const int r0 = (c - ch) * kRows, r1 = std::min(x.n_embd, r0 + kRows);
                whole = read(x.dn + e * x.dn_bytes + (size_t) r0 * x.dn_row, (size_t) (r1 - r0) * x.dn_row);
            }
            if (whole && w < kThreads) g_owner_[i] = (int8_t) w;
        }
        sink.fetch_add(acc, std::memory_order_relaxed);
        bytes.fetch_add(got, std::memory_order_relaxed);
    });
    g_layer_ = layer;
    guessed += (long) g_ids_.size();
    guess_bytes += (double) bytes.load();
    guess_s += now() - t0;
}

void LaneLayer::run(const LaneExperts& x, int layer, const LaneJob* jobs, int nj, int T, const float* z, float* out) {
    const double t0 = now();
    const int E = x.n_embd, F = x.n_ff;
    std::memset(out, 0, (size_t) T * E * sizeof(float));
    if (nj <= 0) return;
    if ((int) zq_.size() < T) zq_.resize(T);
    if ((int) aq_.size() < nj) aq_.resize(nj);
    need_.assign(T, 0);
    for (int j = 0; j < nj; ++j) need_[jobs[j].t] = 1;
    for (int t = 0; t < T; ++t)
        if (need_[t]) {
            zq_[t].blocks = reads_blocks(x.gu_type);
            quantize(z + (size_t) t * E, E, zq_[t]);
        }
    if (gu_.size() < (size_t) nj * 2 * F) gu_.resize((size_t) nj * 2 * F);
    if (act_.size() < (size_t) nj * F) act_.resize((size_t) nj * F);
    if (y_.size() < (size_t) nj * E) y_.resize((size_t) nj * E);
    // the jobs of an expert together, one after another over the same rows: read from RAM once for all its tokens
    order_.resize(nj);
    for (int j = 0; j < nj; ++j) order_[j] = j;
    std::stable_sort(order_.begin(), order_.end(), [&](int a, int b) { return jobs[a].e < jobs[b].e; });
    start_.clear();
    for (int i = 0; i < nj; ++i)
        if (i == 0 || jobs[order_[i]].e != jobs[order_[i - 1]].e) start_.push_back(i);
    const int ng = (int) start_.size();
    start_.push_back(nj);
    if (ng > kGroups) {   // (more than a call holds: in two)
        std::vector<LaneJob> a, b;
        for (int i = 0; i < nj; ++i) (i < start_[kGroups] ? a : b).push_back(jobs[order_[i]]);
        std::vector<float> part((size_t) T * E);
        run(x, layer, a.data(), (int) a.size(), T, z, out);
        run(x, layer, b.data(), (int) b.size(), T, z, part.data());
        for (size_t i = 0; i < part.size(); ++i) out[i] += part[i];
        return;
    }
    // the down's inputs go to int8 in blocks of 256 where its types want them, a block when its last rows are in
    const bool wide = F % 256 == 0;
    const int ch = F / kRows, c2 = (E + kRows - 1) / kRows, per = ch + c2, nb = wide ? F / 256 : 0;
    if (wide) {
        static_assert(256 % kRows == 0);
        if (!block_left_) block_left_.reset(new std::atomic<int>[(size_t) kGroups * 64]);
    }
    const bool in_blocks = wide && nb <= 64;
    for (int j = 0; j < nj; ++j) {
        Q8& q = aq_[j];
        float* a = act_.data() + (size_t) j * F;
        if (wide) {
            q.blocks = reads_blocks(x.dn_type);
            quantize_prepare(F, q);
        } else {
            q.n = F;
            q.q.resize((size_t) F);
            q.d.resize(F / 32);
            q.sum.resize(F / 32);
            q.qsum.resize(F / 32);
        }
        q.x = a;
    }
    // each item to the thread that read it ahead, the others to whoever comes
    for (int w = 0; w <= kThreads; ++w) { gu_q_[w].clear(); dn_q_[w].clear(); }
    for (int g = 0; g < ng; ++g) {
        left_[g].store(ch, std::memory_order_relaxed);
        if (in_blocks)
            for (int b = 0; b < nb; ++b) block_left_[(size_t) g * 64 + b].store(256 / kRows, std::memory_order_relaxed);
        const int e = jobs[order_[start_[g]]].e;
        int at = -1;
        if (layer == g_layer_)
            for (size_t i = 0; i < g_ids_.size() && at < 0; ++i)
                if (g_ids_[i] == e) at = (int) i;
        if (at >= 0) ++guessed_right;
        for (int c = 0; c < per; ++c) {
            const int own = at >= 0 ? g_owner_[(size_t) at * per + c] : -1;
            (c < ch ? gu_q_ : dn_q_)[own >= 0 ? own : kThreads].items.push_back(g * per + c);
        }
    }
    const auto tokens = [&](int g, int k0, const auto& f) {   // (16 of an expert's jobs at a time)
        const int n = std::min(16, start_[g + 1] - start_[g] - k0);
        for (int k = 0; k < n; ++k) f(k, order_[start_[g] + k0 + k]);
        return n;
    };
    const auto gu_item = [&](int it) {
        const int g = it / per, c = it % per, r0 = c * kRows, nq = start_[g + 1] - start_[g];
        const uint8_t* W = x.gu + (size_t) jobs[order_[start_[g]]].e * x.gu_bytes;
        const Q8* xs[16];
        float *og[16], *ou[16];
        for (int k0 = 0; k0 < nq; k0 += 16) {
            const int n = tokens(g, k0, [&](int k, int j) {
                xs[k] = &zq_[jobs[j].t];
                og[k] = gu_.data() + (size_t) j * 2 * F + r0;
                ou[k] = og[k] + F;
            });
            rows_multi(x.gu_type, W, x.gu_row, r0, r0 + kRows, xs, n, og);
            rows_multi(x.gu_type, W, x.gu_row, F + r0, F + r0 + kRows, xs, n, ou);
        }
        for (int k = 0; k < nq; ++k) {
            const int j = order_[start_[g] + k];
            const float* p = gu_.data() + (size_t) j * 2 * F + r0;
            float* a = act_.data() + (size_t) j * F;
            gated(p, p + F, a + r0, kRows, x.silu);
            if (!wide) quantize_blocks(a, r0 / 32, (r0 + kRows) / 32, aq_[j]);
        }
        if (in_blocks && block_left_[(size_t) g * 64 + r0 / 256].fetch_sub(1, std::memory_order_acq_rel) == 1)
            for (int k = 0; k < nq; ++k) {
                const int j = order_[start_[g] + k];
                quantize_range(act_.data() + (size_t) j * F, r0 / 256, r0 / 256 + 1, aq_[j]);
            }
        if (left_[g].fetch_sub(1, std::memory_order_acq_rel) == 1 && wide && !in_blocks) {
            // (wider than the counters: whole, by its last item - then left_ goes to -1, what the down waits for)
            for (int k = 0; k < nq; ++k) {
                const int j = order_[start_[g] + k];
                quantize_range(act_.data() + (size_t) j * F, 0, nb, aq_[j]);
            }
            left_[g].store(-1, std::memory_order_release);
        }
    };
    const int ready = wide && !in_blocks ? -1 : 0;
    const auto dn_item = [&](int it) {
        const int g = it / per, c = it % per - ch, r0 = c * kRows, r1 = std::min(E, r0 + kRows), nq = start_[g + 1] - start_[g];
        const uint8_t* W = x.dn + (size_t) jobs[order_[start_[g]]].e * x.dn_bytes;
        if (left_[g].load(std::memory_order_acquire) != ready) {   // (its rows into the cache meanwhile)
            uint64_t acc = 0;
            for (size_t o = (size_t) r0 * x.dn_row; o < (size_t) r1 * x.dn_row; o += 64) {
                acc += *(const volatile uint64_t*) (W + o);
                if ((o & 4095) == 0 && left_[g].load(std::memory_order_relaxed) == ready) break;
            }
            (void) acc;
            while (left_[g].load(std::memory_order_acquire) != ready) pause();
        }
        const Q8* xs[16];
        float* os[16];
        for (int k0 = 0; k0 < nq; k0 += 16) {
            const int n = tokens(g, k0, [&](int k, int j) {
                xs[k] = &aq_[j];
                os[k] = y_.data() + (size_t) j * E + r0;
            });
            rows_multi(x.dn_type, W, x.dn_row, r0, r1, xs, n, os);
        }
    };
    const auto drain = [](Queue& q, const auto& f) {
        const int n = (int) q.items.size();
        if (q.next.v.load(std::memory_order_relaxed) >= n) return;
        for (int i; (i = q.next.v.fetch_add(1, std::memory_order_relaxed)) < n;) f(q.items[i]);
    };
    const auto all_of = [&](Queue* q, int w, const auto& f) {   // its own, anybody's, then what the others have left
        drain(q[w], f);
        drain(q[kThreads], f);
        const int n = std::min(n_threads_.load(std::memory_order_relaxed), kThreads);
        for (int i = 1; i < n; ++i) drain(q[(w + i) % n], f);
    };
    // (every gate / up item is taken before a thread turns to the downs, so a down's wait always ends)
    pool_.run(pool_.size(), [&](int) {
        const int w = thread_index();
        all_of(gu_q_.get(), w, gu_item);
        all_of(dn_q_.get(), w, dn_item);
    });
    for (int j = 0; j < nj; ++j) {
        float* to = out + (size_t) jobs[j].t * E;
        const float* from = y_.data() + (size_t) j * E;
        for (int i = 0; i < E; ++i) to[i] += jobs[j].w * from[i];
    }
    g_layer_ = -1;
    computed += ng;
    run_bytes += (double) ng * (x.gu_bytes + x.dn_bytes);
    run_s += now() - t0;
}

}  // namespace strata::moe::cpu
