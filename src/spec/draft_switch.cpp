// src/spec/draft_switch.cpp - see include/strata/spec/draft_switch.hpp.
#include "strata/spec/draft_switch.hpp"

namespace strata::spec {

DraftSwitch::Drafter DraftSwitch::next() {
    ++round_;
    Drafter d = best_;
    if (probe_left_ > 0) {
        --probe_left_;
        d = probing_;
    } else if (probe_out_ == 0) {
        const Drafter other = best_ == kMtp ? kDflash2 : kMtp;
        const int64_t since = round_ - last_[other];
        const bool probe = seen_[other] == 0 || since >= kProbeEvery ||
                           (best_ == kMtp && full_streak_ >= kFullStreak && since >= kFullGap);
        if (probe) {
            d = probing_ = other;
            probe_left_ = kProbeRounds - 1;
            probe_tok_ = probe_ms_ = 0.0;
            probe_seen_ = 0;
            full_streak_ = 0;
        }
    }
    if (d != best_) ++probe_out_;
    if (pend_n_ < 64) pend_probe_ |= (uint64_t) (d != best_ ? 1 : 0) << pend_n_++;
    last_[d] = round_;
    ++used_[d];
    return d;
}

void DraftSwitch::observe(Drafter d, int tokens, double ms, bool all_held) {
    // was this round a probe when it was chosen? (best_ may have moved since: a round can be observed after the
    // next one was chosen)
    bool probe = d != best_;
    if (pend_n_ > 0) {
        probe = (pend_probe_ & 1) != 0;
        pend_probe_ >>= 1;
        --pend_n_;
    }
    if (probe && probe_out_ > 0) --probe_out_;   // (a probe round, counted even when not measured)
    if (ms > 0.0 && tokens > 0) {
        ++seen_[d];
        if (d == kMtp) full_streak_ = all_held ? full_streak_ + 1 : 0;
        if (!probe) {
            const double w = seen_[d] == 1 ? 1.0 : kAlpha;
            tok_[d] += w * ((double) tokens - tok_[d]);
            ms_[d] += w * (ms - ms_[d]);
        } else {
            probe_tok_ += tokens;
            probe_ms_ += ms;
            ++probe_seen_;
        }
    }
    if (probe && probe_left_ == 0 && probe_out_ == 0 && probe_seen_ > 0) {   // the probe is over: its rate
        tok_[d] = probe_tok_ / probe_seen_;
        ms_[d] = probe_ms_ / probe_seen_;
        probe_seen_ = 0;
        settle();
    } else if (!probe && d == best_ && probe_left_ == 0 && probe_out_ == 0) {
        settle();
    }
}

void DraftSwitch::settle() {
    const Drafter other = best_ == kMtp ? kDflash2 : kMtp;
    if (seen_[other] == 0 || seen_[best_] == 0) return;
    const double mine = rate(best_), theirs = rate(other);
    const bool go = best_ == kMtp ? tok_[kDflash2] >= kBlockTokens && theirs > mine * (1.0 + kToBlock)
                                  : tok_[kDflash2] < kBackTokens || theirs >= mine * (1.0 - kToMtp);
    if (go) {
        best_ = other;
        ++switches_;
    }
}

}  // namespace strata::spec
