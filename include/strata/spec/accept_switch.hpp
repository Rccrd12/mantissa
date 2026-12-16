// include/strata/spec/accept_switch.hpp - Drafting Auto by each drafter's own acceptance (MANTISSA_DRAFT_RULE=accept).
//
// Each drafter reports, free, the tokens its rounds commit; on the laptop (2026-12-11, both drafters loaded, trace-1)
// they tell which one is the faster on the text being written, with no shadow and no probe of the other:
//   DFlash 2 a round   code 4.0-4.6, math 4.6-5.2, JSON 7.5 (it is the faster)   chat 1.9-2.2, prose 1.9-2.0 (the MTP)
//   the MTP a round    code 2.6-2.7, math 2.7, JSON 2.7-2.9 (DFlash 2 faster)     chat 1.9-2.0, prose 1.8-1.9, long
//                      conversation 2.0-2.2 (the MTP as fast or faster)
// DFlash 2 is home.  It hands over when its tokens a round, over its rounds since the switch (the last kWin), are below
// kOut by kZ standard errors; the MTP hands back when its own are above kBack by kZ.  kStay rounds at least between two
// switches (each costs a few slower rounds).  On code, math and JSON it never leaves DFlash 2.
//
// kOut and kBack: the centres of the plateaus of a sweep in replay with the measured switch costs (accept_replay,
// trace-1: out 2.1-2.4, back 1.7-2.2), fixed before any held-out run.  They encode this laptop's ratio of the two
// drafters' round times: another GPU may need its own (a known limit; the setup's speed test measures both).
#pragma once
#include <cmath>
#include <cstdint>
#include <deque>

namespace strata::spec {
class AcceptSwitch {
public:
    static constexpr double kOut = 2.25, kBack = 2.0, kZ = 2.0;
    static constexpr int kWin = 64, kStay = 16, kMin = 8;
    /// The drafter of the next round: DFlash 2 (true) or the MTP.
    bool dflash2() const { return df_; }
    /// After a round: who drafted it and the tokens it committed (accepted drafts + 1).  A round of the drafter not
    /// current (chosen before the switch) is not evidence.
    void observe(bool dflash2, int tokens) {
        if (dflash2 != df_ || tokens < 1) return;
        w_.push_back(tokens);
        sum_ += tokens, sum2_ += (double) tokens * tokens;
        if ((int) w_.size() > kWin) {
            const int t = w_.front();
            w_.pop_front();
            sum_ -= t, sum2_ -= (double) t * t;
        }
        if (++since_ < kStay || (int) w_.size() < kMin) return;
        const double n = (double) w_.size(), mean = sum_ / n;
        const double se = std::sqrt(std::fmax(1e-6, sum2_ / n - mean * mean) / n);
        if ((df_ && mean + kZ * se < kOut) || (!df_ && mean - kZ * se > kBack)) {
            df_ = !df_;
            w_.clear();
            sum_ = sum2_ = 0.0;
            since_ = 0;
            ++switches_;
        }
    }
    double per_round() const { return w_.empty() ? 0.0 : sum_ / (double) w_.size(); }
    int64_t switches() const { return switches_; }

private:
    bool df_ = true;
    std::deque<int> w_;
    double sum_ = 0.0, sum2_ = 0.0;
    int since_ = 0;
    int64_t switches_ = 0;
};
}  // namespace strata::spec
