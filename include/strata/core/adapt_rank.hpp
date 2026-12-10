// include/strata/core/adapt_rank.hpp - which experts the adaptive VRAM tier swaps between decode rounds.
//
// `usage` holds the decayed routing counts of every (layer, expert) pair, `res` the VRAM slot of each (or < 0).  A
// missed expert routed at least twice is a candidate; it takes the slot of a resident one routed clearly less (by
// 1.5 or more), the largest gains first, at most `max_swaps` of them.
//   - within a layer (the default, as since 2.0.0): each layer's candidates against its own resident experts, so
//     every layer keeps the number of slots its start gave it (the profile's ranking over all layers);
//   - across layers (`cross`, MANTISSA_ADAPT_CROSS=1, off by default until measured): the candidates of every layer
//     against the resident experts of every layer, so the slots move to the layers the conversation misses most.
//     `fits(in_layer, slot)` says whether a slot can hold an expert of that layer (slots may differ in size).
// Header-only and free of CUDA: tests/adapt_rank_test.cpp checks it on the host.
#pragma once

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

namespace strata::core {

struct AdaptSwap {
    float gain;
    int32_t layer, in;          ///< the expert brought into VRAM
    int32_t out_layer, out;     ///< the resident one whose slot it takes
};

template <class Fits>
std::vector<AdaptSwap> adapt_rank(const float* usage, const int32_t* res, int64_t n_layers, int64_t n_expert,
                                  int max_swaps, bool cross, Fits fits) {
    std::vector<AdaptSwap> swaps;
    if (max_swaps <= 0) return swaps;
    if (!cross) {
        std::vector<std::pair<float, int32_t>> cand, vict;
        for (int64_t l = 0; l < n_layers; ++l) {
            cand.clear();
            vict.clear();
            const float* u = usage + l * n_expert;
            const int32_t* r = res + l * n_expert;
            for (int32_t e = 0; e < (int32_t) n_expert; ++e) {
                if (r[e] < 0) { if (u[e] >= 2.0f) cand.emplace_back(u[e], e); }
                else vict.emplace_back(u[e], e);
            }
            if (cand.empty() || vict.empty()) continue;
            std::sort(cand.begin(), cand.end(), [](auto& a, auto& b) { return a.first > b.first; });
            const size_t nc = std::min(cand.size(), vict.size());
            std::partial_sort(vict.begin(), vict.begin() + (ptrdiff_t) nc, vict.end(),
                              [](auto& a, auto& b) { return a.first < b.first; });
            for (size_t i = 0; i < nc; ++i) {
                if (cand[i].first < vict[i].first + 1.5f) break;
                swaps.push_back({cand[i].first - vict[i].first, (int32_t) l, cand[i].second, (int32_t) l, vict[i].second});
            }
        }
        std::sort(swaps.begin(), swaps.end(), [](const AdaptSwap& a, const AdaptSwap& b) { return a.gain > b.gain; });
        if ((int) swaps.size() > max_swaps) swaps.resize((size_t) max_swaps);
        return swaps;
    }
    struct Pair { float u; int32_t l, e; };
    std::vector<Pair> cand, vict;
    for (int64_t l = 0; l < n_layers; ++l)
        for (int32_t e = 0; e < (int32_t) n_expert; ++e) {
            const size_t i = (size_t) (l * n_expert + e);
            if (res[i] < 0) { if (usage[i] >= 2.0f) cand.push_back({usage[i], (int32_t) l, e}); }
            else vict.push_back({usage[i], (int32_t) l, e});
        }
    if (cand.empty() || vict.empty()) return swaps;
    // (ties: the lower layer, then the lower expert - the same order on every run)
    std::sort(cand.begin(), cand.end(), [](const Pair& a, const Pair& b) {
        return a.u != b.u ? a.u > b.u : a.l != b.l ? a.l < b.l : a.e < b.e;
    });
    std::sort(vict.begin(), vict.end(), [](const Pair& a, const Pair& b) {
        return a.u != b.u ? a.u < b.u : a.l != b.l ? a.l < b.l : a.e < b.e;
    });
    std::vector<uint8_t> used(vict.size(), 0);
    size_t first_free = 0;   // every victim before it is used
    for (const Pair& c : cand) {
        if ((int) swaps.size() >= max_swaps) break;
        while (first_free < vict.size() && used[first_free]) ++first_free;
        if (first_free >= vict.size() || c.u < vict[first_free].u + 1.5f) break;   // no victim is low enough for any
        for (size_t v = first_free; v < vict.size(); ++v) {
            if (used[v]) continue;
            if (c.u < vict[v].u + 1.5f) break;      // the rest are routed as much or more
            const size_t vi = (size_t) (vict[v].l * n_expert + vict[v].e);
            if (!fits(c.l, res[vi])) continue;
            used[v] = 1;
            swaps.push_back({c.u - vict[v].u, c.l, c.e, vict[v].l, vict[v].e});
            break;
        }
    }
    return swaps;   // (in the order taken: the candidates by usage, each with the least routed victim left that fits)
}

}  // namespace strata::core
