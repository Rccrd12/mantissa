// src/spec/rate_switch.cpp - see include/strata/spec/rate_switch.hpp.
#include "strata/spec/rate_switch.hpp"

#include <cmath>

namespace strata::spec {

void RateSwitch::Window::add(int t, double m) {
    r.emplace_back(t, m);
    tok += t;
    ms += m;
    fresh += t;
    while (r.size() > 1 && tok - r.front().first >= cap) {   // (the most recent rounds that still make `cap` tokens)
        tok -= r.front().first;
        ms -= r.front().second;
        r.pop_front();
    }
}

// the rate's standard error, as a ratio estimator's: sqrt(sum (t_i - R m_i)^2 / (n (n - 1))) / mean m
double RateSwitch::Window::se() const {
    const size_t n = r.size();
    if (n < 2 || ms <= 0.0) return 0.0;
    const double R = tok / ms, mbar = ms / (double) n;
    double ss = 0.0;
    for (const auto& [t, m] : r) ss += (t - R * m) * (t - R * m);
    return std::sqrt(ss / ((double) n * (double) (n - 1))) / mbar;
}

// a - b is a difference beyond the noise of the two windows (kZ standard errors)
static bool beyond(double a, double sa, double b, double sb, double z) { return a - b > z * std::sqrt(sa * sa + sb * sb); }

// `now` (recent rounds) moved by 2 kM from `all`, beyond the noise of both
bool RateSwitch::moved(const Window& now, const Window& all) {
    const double a = now.rate(), b = all.rate();
    return b > 0.0 && std::fabs(a / b - 1.0) > 2.0 * kM &&
           (beyond(a, now.se(), b, all.se(), kZ) || beyond(b, all.se(), a, now.se(), kZ));
}

RateSwitch::Drafter RateSwitch::next() {
    ++used_[mode_];
    return mode_;
}

void RateSwitch::go(Drafter d, bool early) {
    if (d == mode_) return;
    mode_ = d;
    ++switches_;
    if (early) ++early_;
    if (d == kMtp) {
        on_mtp_ = 0.0;
        mtp_first_ = 0.0;
        df_last_ = real_[kDflash2].rate();
        df_last_se_ = real_[kDflash2].se();
        real_[kMtp].fresh = 0.0;
    } else {
        // home: DFlash 2 and the shadow measured afresh over the same text before the next comparison
        real_[kDflash2].clear();
        shadow_.clear();
    }
}

void RateSwitch::observe(Drafter d, int tokens, double ms) {
    if (tokens < 1) tokens = 1;
    if (d == kMtp && mode_ == kMtp) on_mtp_ += tokens;
    if (ms > 0.0) real_[d].add(tokens, ms);
    if (ms > 0.0 && d == kDflash2) df_now_.add(tokens, ms);
    decide();
}

void RateSwitch::observe_shadow(int tokens, double ms) {
    if (ms <= 0.0) return;
    shadow_.add(tokens < 1 ? 1 : tokens, ms);
    decide();
}

void RateSwitch::decide() {
    if (mode_ == kDflash2) {
        const Window& d = real_[kDflash2];
        // the text has changed at home (DFlash 2's last kH tokens moved by 2 kM from all since home, beyond the
        // noise): the evidence starts again from here, so what came before does not hold the choice
        if (d.fresh >= 2.0 * kH && df_now_.fresh >= kH && moved(df_now_, d)) {
            real_[kDflash2].clear();
            shadow_.clear();
            df_now_.fresh = 0.0;
            ++restarts_;
            return;
        }
        if (shadow_.fresh >= kH && d.fresh >= kH && shadow_.rate() > d.rate() * (1.0 + kM) &&
            beyond(shadow_.rate(), shadow_.se(), d.rate(), d.se(), kZEnter))
            go(kMtp, false);
        return;
    }
    const Window& m = real_[kMtp];
    if (m.fresh >= kH) {
        if (mtp_first_ <= 0.0) mtp_first_ = m.rate(), mtp_first_se_ = m.se();
        // behind DFlash 2's last rate, or the text has changed (its rate moved by 2 kM): home to measure again - each
        // beyond the windows' noise
        const double r = m.rate(), se = m.se();
        const bool behind = beyond(df_last_, df_last_se_, r, se, kZ);
        const bool changed = std::fabs(r / mtp_first_ - 1.0) > 2.0 * kM &&
                             (beyond(r, se, mtp_first_, mtp_first_se_, kZ) || beyond(mtp_first_, mtp_first_se_, r, se, kZ));
        if (behind || changed) {
            go(kDflash2, true);
            return;
        }
    }
    if (on_mtp_ >= kLease) go(kDflash2, false);
}

}  // namespace strata::spec
