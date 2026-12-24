// include/strata/core/expert_tier.hpp - which experts the VRAM cache holds while an answer is written (the Qwen engine).
//
// Every expert has a count of how often it was picked lately.  After each round the missing experts with the highest
// counts take the slots of the resident ones with the lowest: `plan` says which.  The counts fade by the tokens
// written (kFade a token), so a drafter's rounds and one-token rounds remember the same stretch of text.
//
// A prompt says a lot about the answer's experts, and until 2.1.0 its picks were not counted at all: an answer started
// with the experts of the one before it, and learned its own at 24 a round.  Now the last kPromptTokens tokens of a
// prompt are counted (Prefill::picks), scaled to kSeedTokens tokens' worth of picks, and the slots the prompt path
// borrowed for its buffers, which have to be filled again anyway, take the experts it used most.  On an RTX 5070
// Laptop 8 GB (Qwen4 35B GSQ-RCO IQ3_XXS, 16 answers of 300 tokens replayed under both rules) code after an answer in
// Italian finds 75% of its experts in VRAM instead of 63, over all the answers 86 instead of 83.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace strata::core::tier {

constexpr double kFade = 0.97;          // what a count keeps after each token written
constexpr int kPromptTokens = 512;      // a prompt's picks: how many of its last tokens count, and the memory they fade by
constexpr float kSeedTokens = 30.0f;    // ... and how many tokens of an answer they weigh as
constexpr float kMinCount = 2.0f;       // an expert picked less than this is not worth a copy
constexpr float kMinGain = 1.5f;        // nor one whose count is less than this above the resident one's
constexpr float kLentGain = 0.5f;       // a borrowed slot is filled in any case: only a tie keeps its old expert
constexpr int kFirstSwaps = 96;         // copies a round in an answer's first kFirstRounds rounds, when most are missing
constexpr int kFirstRounds = 10;

/// TEMPORARY, for the measurements: MANTISSA_TIER="name=value,..." in place of a constant above.
inline double knob(const char* name, double value) {
    static const std::string all = [] { const char* v = std::getenv("MANTISSA_TIER"); return "," + std::string(v ? v : ""); }();
    const size_t at = all.find("," + std::string(name) + "=");
    return at == std::string::npos ? value : std::atof(all.c_str() + at + std::strlen(name) + 2);
}

struct Swap {
    float gain;        // the arriving expert's count less the leaving one's
    int32_t in, out;   // layer * n_expert + expert
};

/// The swaps worth making, best first, `most` at most.  `who(i)` is 1 for an expert that may come in, -1 for one that may
/// leave, 0 for neither.  Slots move between layers of the same `group` (their experts take the same bytes on the same
/// card).
template <class Who>
std::vector<Swap> plan(const std::vector<float>& count, const std::vector<int32_t>& group, int n_expert, Who&& who,
                       float min_count, float min_gain, size_t most) {
    std::vector<Swap> swaps;
    if (most == 0 || group.empty()) return swaps;
    const int32_t n_groups = 1 + *std::max_element(group.begin(), group.end());
    std::vector<std::pair<float, int32_t>> in, out;
    for (int32_t g = 0; g < n_groups; ++g) {
        in.clear();
        out.clear();
        for (size_t l = 0; l < group.size(); ++l) {
            if (group[l] != g) continue;
            for (size_t i = l * (size_t) n_expert; i < (l + 1) * (size_t) n_expert; ++i) {
                const int w = who(i);
                if (w > 0) { if (count[i] >= min_count) in.emplace_back(count[i], (int32_t) i); }
                else if (w < 0) out.emplace_back(count[i], (int32_t) i);
            }
        }
        const size_t n = std::min({in.size(), out.size(), most});
        if (n == 0) continue;
        std::partial_sort(in.begin(), in.begin() + (ptrdiff_t) n, in.end(), [](const auto& a, const auto& b) {
            return a.first != b.first ? a.first > b.first : a.second < b.second;
        });
        std::partial_sort(out.begin(), out.begin() + (ptrdiff_t) n, out.end());
        for (size_t k = 0; k < n && in[k].first >= out[k].first + min_gain; ++k)
            swaps.push_back({in[k].first - out[k].first, in[k].second, out[k].second});
    }
    std::stable_sort(swaps.begin(), swaps.end(), [](const Swap& a, const Swap& b) { return a.gain > b.gain; });
    if (swaps.size() > most) swaps.resize(most);
    return swaps;
}

/// The counts after `tokens` more tokens of the answer.
inline void fade(std::vector<float>& count, int64_t tokens) {
    const float f = (float) std::pow(kFade, (double) std::max<int64_t>(tokens, 0));
    for (float& c : count) c *= f;
}

/// A prompt's picks, gathered chunk by chunk: the last kPromptTokens tokens of each, the latest weighing most.
struct PromptPicks {
    std::vector<float> count;
    double weight = 0.0;   // the tokens counted, each by its weight (0: none)

    void clear() {
        std::fill(count.begin(), count.end(), 0.0f);
        weight = 0.0;
    }
    /// A chunk of `tokens` was read: what came before it fades.
    void chunk(int64_t tokens) {
        const double f = std::pow(1.0 - 1.0 / kPromptTokens, (double) tokens);
        for (float& c : count) c *= (float) f;
        weight *= f;
        const int64_t n = std::min<int64_t>(tokens, kPromptTokens);
        w_.resize((size_t) n);
        for (int64_t t = 0; t < n; ++t) {
            w_[(size_t) t] = (float) std::pow(1.0 - 1.0 / kPromptTokens, (double) (n - 1 - t));
            weight += w_[(size_t) t];
        }
    }
    /// ... and `ids` are the picks of its last tokens in a layer, k a token (after `chunk`).
    void layer(int64_t l, int n_expert, const int32_t* ids, int64_t k) {
        for (size_t t = 0; t < w_.size(); ++t)
            for (int64_t i = 0; i < k; ++i) {
                const int32_t e = ids[t * (size_t) k + (size_t) i];
                if (e >= 0 && e < n_expert) count[(size_t) l * (size_t) n_expert + (size_t) e] += w_[t];
            }
    }
    /// The picks join an answer's counts as kSeedTokens tokens of it, once.
    void seed(std::vector<float>& answer) {
        if (weight > 0.0 && answer.size() == count.size()) {
            const float f = kSeedTokens / (float) weight;
            for (size_t i = 0; i < count.size(); ++i) answer[i] += f * count[i];
        }
        clear();
    }

private:
    std::vector<float> w_;
};

}  // namespace strata::core::tier
