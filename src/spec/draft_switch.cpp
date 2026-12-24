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
    const Drafter other = best_ == kMtp ? kDflash2 : kMtp;
    if (tok_s(other) > tok_s(best_) * (1.0 + kLead)) {
        best_ = other;
        ++switches_;
    }
    return best_;
}

void DraftSwitch::observe(Drafter d, int rows, int held, double ms) {
    if (ms > 0.0) {
        const double expected = kMs[d][std::clamp(rows, 1, kRows) - 1];
        speeds_.expected[d] = speeds_.expected[d] * kSpeedKeep + expected;
        speeds_.took[d] = speeds_.took[d] * kSpeedKeep + std::min(ms, 4.0 * expected);   // (a stall is not the drafter's)
    }
    held_ = held_ * kKeep + held;
    failed_ = failed_ * kKeep + (held < rows - 1 ? 1.0 : 0.0);
    ++rounds_[d];
    written_[d] += held + 1;
}

}  // namespace strata::spec
