// src/spec/draft_switch.cpp - see include/strata/spec/draft_switch.hpp.
#include "strata/spec/draft_switch.hpp"

#include <algorithm>

namespace strata::spec {

double DraftSwitch::tok_s(Drafter d) const {
    const double x = std::clamp(held(), 0.0, 1.0) * kSteps - 0.5;   // (a step's number is its middle's)
    const int i = std::clamp((int) x, 0, kSteps - 2);
    const double f = std::clamp(x - i, 0.0, 1.0);
    return (kTokS[d][i] * (1.0 - f) + kTokS[d][i + 1] * f) * speeds_.factor(d);
}

DraftSwitch::Drafter DraftSwitch::next() {
    ++round_;
    if (const Drafter f = faster(); f != best_) {
        best_ = f;
        ++switches_;
    }
    const Drafter other = best_ == kMtp ? kDflash2 : kMtp;
    if (round_ - last_[other] >= kTryEvery && round_ % kTryEvery < kTryRounds) return other;
    last_[best_] = round_;
    return best_;
}

void DraftSwitch::observe(Drafter d, int held, bool failed, double ms) {
    if (ms > 0.0) {
        const int i = std::min((int) (this->held() * kSteps), kSteps - 1);
        speeds_.tokens[d] = speeds_.tokens[d] * kSpeedKeep + held + 1;
        speeds_.expected[d] = speeds_.expected[d] * kSpeedKeep + kTokS[d][i] / 1000.0 * ms;
    }
    held_ = held_ * kKeep + held;
    failed_ = failed_ * kKeep + (failed ? 1.0 : 0.0);
    ++rounds_[d];
    written_[d] += held + 1;
}

}  // namespace strata::spec
