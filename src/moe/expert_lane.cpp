// src/moe/expert_lane.cpp - see expert_lane.hpp.
//
// One batch a layer: every gate / up item is taken before any down item, a down item whose expert's hidden values are not
// all in yet reads its own rows into the cache while it waits, and the last down item of a range of the output adds the
// range up.  So no thread waits for the slowest one but at the layer's end, and memory is read all along.
//
// The items are as long as they can be, up to 512 rows: with 64 each a thread began another run of memory every ~70 KB,
// and the first lines of a run come at the memory's latency (the lane 7-26% slower on a Xeon of 4 cores).
#include "strata/moe/expert_lane.hpp"

#include <algorithm>
#include <cstring>

namespace strata::moe::cpu {

// (an item: a kShare-th of what is left for each thread, kLeast to kMost times kStep rows)
static constexpr int kStep = 32, kLeast = 2, kMost = 16, kShare = 2;

void ExpertLane::Counts::set(size_t count, int to) {
    if (size < count) {
        n.reset(new std::atomic<int>[count]);
        size = count;
    }
    for (size_t i = 0; i < count; ++i) n[i].store(to, std::memory_order_relaxed);
}

void ExpertLane::run(Pool& pool, const Layer& l, const std::vector<Job>& jobs, int T, const float* z, float* out) {
    const int E = l.n_embd, F = l.n_ff, nj = (int) jobs.size(), GU = l.gateless ? F : 2 * F;
    if (nj == 0) {
        std::memset(out, 0, (size_t) T * E * sizeof(float));
        return;
    }
    if ((int) zq_.size() < T) zq_.resize(T);
    need_.assign(T, 0);
    for (const Job& j : jobs) need_[j.t] = 1;
    auto token = [&](int t) {
        if (!need_[t]) return;
        zq_[t].blocks = reads_blocks(l.gu_type);
        quantize(z + (size_t) t * E, E, zq_[t]);
    };
    if (T > 32) pool.run(T, token);   // (a prompt's: 512 on one thread took a tenth of a layer)
    else for (int t = 0; t < T; ++t) token(t);
    // an expert's jobs together: its rows are read once, for all its tokens
    ord_.resize(nj);
    for (int j = 0; j < nj; ++j) ord_[j] = j;
    std::sort(ord_.begin(), ord_.end(), [&](int a, int b) { return jobs[a].e != jobs[b].e ? jobs[a].e < jobs[b].e : a < b; });
    start_.clear();
    for (int i = 0; i < nj; ++i)
        if (i == 0 || jobs[ord_[i]].e != jobs[ord_[i - 1]].e) start_.push_back(i);
    const int ng = (int) start_.size();
    start_.push_back(nj);

    if ((int) aq_.size() < nj) aq_.resize(nj);
    if (gu_.size() < (size_t) nj * GU) gu_.resize((size_t) nj * GU);
    if (act_.size() < (size_t) nj * F) act_.resize((size_t) nj * F);
    if (y_.size() < (size_t) nj * E) y_.resize((size_t) nj * E);
    for (int j = 0; j < nj; ++j) {
        aq_[j].blocks = reads_blocks(l.dn_type);
        quantize_prepare(F, aq_[j]);
        aq_[j].x = act_.data() + (size_t) j * F;
    }

    // The items: rows r0 .. r1 of an expert's gate and the same of its up, or of its down; shorter and shorter towards
    // the end of the two, for threads that end together.  The hidden values are quantized a piece at a time: 256, a scale
    // of the K types, when they are a multiple of it.
    const bool k256 = F % 256 == 0;
    const int piece = k256 ? 256 : kStep, np = (F + piece - 1) / piece, nr = (E + kStep - 1) / kStep;
    items_.clear();
    auto cut = [&](int rows, bool dn) {
        int left = ng * rows;
        for (int g = 0; g < ng; ++g)
            for (int r0 = 0; r0 < rows;) {
                const int n = std::clamp(left / (kShare * pool.size()) / kStep, kLeast, kMost) * kStep;
                const int r1 = rows - r0 < n + n / 2 ? rows : r0 + n;
                items_.push_back({g, r0, r1, dn});
                left -= r1 - r0;
                r0 = r1;
            }
    };
    cut(F, false);
    cut(E, true);
    piece_.set((size_t) ng * np, 0);
    hidden_.set(ng, F);
    range_.set(nr, ng);

    auto each16 = [&](int g, auto&& f) {   // (rows_multi takes 16 activations at most)
        for (int a = start_[g]; a < start_[g + 1]; a += 16) f(a, std::min(16, start_[g + 1] - a));
    };
    auto hidden = [&](const Item& it) {
        const int g = it.g, r0 = it.r0, r1 = it.r1;
        const uint8_t* W = l.gu + (size_t) jobs[ord_[start_[g]]].e * l.gu_bytes;
        each16(g, [&](int a, int n) {
            const Q8* xs[16];
            float *og[16], *ou[16];
            for (int k = 0; k < n; ++k) {
                const int j = ord_[a + k];
                xs[k] = &zq_[jobs[j].t];
                og[k] = gu_.data() + (size_t) j * GU + r0;
                ou[k] = og[k] + F;
            }
            rows_multi(l.gu_type, W, l.gu_row, r0, r1, xs, n, og);
            if (!l.gateless) rows_multi(l.gu_type, W, l.gu_row, F + r0, F + r1, xs, n, ou);
            for (int k = 0; k < n; ++k) {
                float* h = act_.data() + (size_t) ord_[a + k] * F + r0;
                if (l.gateless) relu_sq(og[k], h, r1 - r0);
                else gate_up(og[k], ou[k], h, r1 - r0, l.silu);
            }
        });
        int whole = 0;   // (the rows of the pieces this item was the last of)
        for (int p = r0 / piece; p * piece < r1; ++p) {
            const int p0 = p * piece, p1 = std::min(F, p0 + piece), mine = std::min(r1, p1) - std::max(r0, p0);
            if (mine < p1 - p0 && piece_.n[(size_t) g * np + p].fetch_add(mine, std::memory_order_acq_rel) + mine < p1 - p0) continue;
            for (int a = start_[g]; a < start_[g + 1]; ++a) {
                Q8& q = aq_[ord_[a]];
                if (k256) quantize_range(q.x, p, p + 1, q);
                else quantize_blocks(q.x, p0 / 32, p1 / 32, q);
            }
            whole += p1 - p0;
        }
        if (whole) hidden_.n[g].fetch_sub(whole, std::memory_order_acq_rel);
    };
    auto down = [&](const Item& it) {
        const int g = it.g, r0 = it.r0, r1 = it.r1;
        const uint8_t* W = l.dn + (size_t) jobs[ord_[start_[g]]].e * l.dn_bytes;
        std::atomic<int>& left = hidden_.n[g];
        if (left.load(std::memory_order_acquire) != 0) {
            uint64_t acc = 0;
            for (size_t o = (size_t) r0 * l.dn_row; o < (size_t) r1 * l.dn_row; o += 64) {
                acc += *(const volatile uint8_t*) (W + o);
                if ((o & 4095) >= 4032 && left.load(std::memory_order_relaxed) == 0) break;
            }
            sink_.fetch_add(acc, std::memory_order_relaxed);
            while (left.load(std::memory_order_acquire) != 0) pause();
        }
        each16(g, [&](int a, int n) {
            const Q8* xs[16];
            float* os[16];
            for (int k = 0; k < n; ++k) {
                const int j = ord_[a + k];
                xs[k] = &aq_[j];
                os[k] = y_.data() + (size_t) j * E + r0;
            }
            rows_multi(l.dn_type, W, l.dn_row, r0, r1, xs, n, os);
        });
        for (int c = r0 / kStep; c * kStep < r1; ++c) {
            if (range_.n[c].fetch_sub(1, std::memory_order_acq_rel) != 1) continue;
            const int c0 = c * kStep, c1 = std::min(E, c0 + kStep);
            for (int t = 0; t < T; ++t) std::memset(out + (size_t) t * E + c0, 0, (size_t) (c1 - c0) * sizeof(float));
            for (int j = 0; j < nj; ++j)
                add_scaled(out + (size_t) jobs[j].t * E + c0, y_.data() + (size_t) j * E + c0, jobs[j].w, c1 - c0);
        }
    };
    pool.run((int) items_.size(), [&](int i) { items_[i].down ? down(items_[i]) : hidden(items_[i]); });
}

}  // namespace strata::moe::cpu
