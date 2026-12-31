// include/strata/moe/layer_split.hpp - which experts of a prompt's layer the CPU computes and which are copied to the GPU,
// when the layer after's are copied ahead during this one's (gemma4_main.cu).  Host code only:
// tests/moe/layer_split_test.cpp runs it.
//
// A layer lasts as long as the slower of two rows of work: the link's (the copies this layer waits for, then the next
// layer's) and, after the router, the longer of the CPU's experts and the copies waited for, with the GPU's work around
// them.  Where the GPU's work alone covers the copies, an expert given to the CPU gains nothing, and one left out of the
// copies ahead that the CPU then has no time for is waited for: GLM-4.7-Flash read 1,600 tokens in 716 ms with a CPU share
// that didn't know the GPU's work, and in 649 without one.
#pragma once

#include <algorithm>
#include <vector>

namespace strata::moe {

struct LayerTimes {   // seconds
    double copy = 0;    // an expert over the link
    double read = 0;    // an expert's bytes read by the CPU
    double token = 0;   // ... and each of its tokens there
    double rest = 0;    // the GPU's work from a layer's experts to the next layer's router
};

struct LayerSplit {
    int cpu = 0;        // the first ones are the CPU's
    double s = 0;       // the layer's time
};

// tokens: a layer's missing experts', fewest first; ahead: the next layer's experts copied behind them
inline LayerSplit cpu_share(const std::vector<int>& tokens, int ahead, const LayerTimes& t) {
    const int k = (int) tokens.size();
    const auto lasts = [&](int m, double cpu) {
        const double late = (k - m) * t.copy;
        return std::max(t.rest + std::max(cpu, late), late + ahead * t.copy);
    };
    LayerSplit best{0, lasts(0, 0)};
    double cpu = 0;
    for (int m = 1; m <= k; ++m) {
        cpu += t.read + t.token * tokens[(size_t) (m - 1)];
        if (t.rest + cpu >= best.s) break;
        if (const double s = lasts(m, cpu); s < best.s) best = {m, s};
    }
    return best;
}

// tokens: what the experts copied ahead turned out to have, in the copies' order (0: not used); how many of the last ones
// were better left out, with as many left out of the next layer's
inline int leave_share(const std::vector<int>& tokens, const LayerTimes& t) {
    std::vector<int> left;
    left.reserve(tokens.size());
    int best = 0;
    double best_s = 0;
    for (int q = 0; q <= (int) tokens.size(); ++q) {
        if (q > 0) {
            const int n = tokens[tokens.size() - (size_t) q];
            if (n > 0) left.insert(std::upper_bound(left.begin(), left.end(), n), n);
        }
        const double s = cpu_share(left, (int) tokens.size() - q, t).s;
        if (q == 0 || s < best_s) best = q, best_s = s;
    }
    return best;
}

}  // namespace strata::moe
