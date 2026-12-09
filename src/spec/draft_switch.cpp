// src/spec/draft_switch.cpp - see include/strata/spec/draft_switch.hpp.
#include "strata/spec/draft_switch.hpp"

#include <algorithm>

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
        // (the timer and the full-streak trigger back off apart: failed timer probes must not slow the switch to
        //  DFlash 2 when the text turns predictable)
        const bool timer = since >= (int64_t) kProbeEvery * every_x_;
        // (a full-streak probe that changed nothing: the next one waits for a longer streak - long streaks are common
        //  only where DFlash 2 pays)
        const bool full = best_ == kMtp && full_streak_ >= (full_long_ ? kFullStreakLong : kFullStreak) &&
                          since >= kFullGap;
        // DFlash 2's rounds falling to prose-like lengths: the MTP is tried soon (later after probes that kept DFlash 2
        // on a far lead, until its rate falls)
        if (short_x_ > 1 && (rate_now() < hold_rate_ * (1.0 - kToMtp) || df_len_ < kProseTokens)) short_x_ = 1;
        const bool short_df = best_ == kDflash2 && seen_[kDflash2] >= kProbeRounds && df_len_ < kBackTokens &&
                              since >= (int64_t) kShortGap * short_x_;
        // (the first probe once the drafting drafter has a rate of its own to compare with)
        // (started on DFlash 2: not before its rate means something - a few all-or-little rounds do not)
        const bool first = seen_[other] == 0 && seen_[best_] >= (best_ == kDflash2 ? kProbeEvery : kProbeRounds);
        if (first || (seen_[other] > 0 && (timer || full || short_df))) {
            d = probing_ = other;
            // (DFlash 2's rounds are all or little on structured text: its probes are longer)
            probe_left_ = (other == kDflash2 ? kProbeRoundsDf : kProbeRounds) - 1;
            probe_tok_ = probe_ms_ = 0.0;
            probe_seen_ = 0;
            probe_full_ = full && !timer && seen_[other] > 0;
            probe_short_ = short_df && !timer && seen_[other] > 0;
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
        if (d == kDflash2) {   // (its rounds' length and its rates now and over ~60 rounds, probes too)
            df_len_ = seen_[d] == 1 ? (double) tokens : df_len_ + kAlphaLen * ((double) tokens - df_len_);
            const double wn = now_ms_ == 0.0 ? 1.0 : kAlphaNow;
            now_tok_ += wn * ((double) tokens - now_tok_);
            now_ms_ += wn * (ms - now_ms_);
            const double wl = long_ms_ == 0.0 ? 1.0 : kAlphaLong;
            long_tok_ += wl * ((double) tokens - long_tok_);
            long_ms_ += wl * (ms - long_ms_);
        }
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
    // the probe is over: the other drafter's rate from its rounds, and the one choice (the drafting drafter's own
    // rate drifts with every round: comparing it each round with a probe's old figure went back and forth)
    // (with the probe before it, when nothing switched since: a few rounds of DFlash 2 on structured text are all or
    //  little, and its lead there may be only ~20%)
    if (probe && probe_left_ == 0 && probe_out_ == 0 && probe_seen_ > 0) {
        pooled_ = prev_seen_ > 0;
        tok_[d] = (probe_tok_ + prev_tok_) / (probe_seen_ + prev_seen_);
        ms_[d] = (probe_ms_ + prev_ms_) / (probe_seen_ + prev_seen_);
        prev_tok_ = probe_tok_;
        prev_ms_ = probe_ms_;
        prev_seen_ = probe_seen_;
        probe_seen_ = 0;
        settle();
    }
}

void DraftSwitch::settle() {
    const Drafter other = best_ == kMtp ? kDflash2 : kMtp;
    if (seen_[other] == 0 || seen_[best_] == 0) return;
    const double mine = rate(best_), theirs = rate(other);
    // both ways only on a clear lead (kToBlock, kToMtp): on text where the two are close the MTP stays, and DFlash 2
    // keeps the predictable stretches where the MTP's full rounds come near its rate; DFlash 2 gives way at once to
    // rounds as short as the MTP's
    // (a far lead overrides the lengths: DFlash 2 on two probes pooled whatever its rounds' length; on short rounds
    //  over its last ~60, kept while its rate over them leads by kToBlock - unless they are as short as prose's)
    const bool far_in = pooled_ && theirs > mine * (1.0 + kToBlockFar);
    const bool far = best_ == kDflash2 && short_text();
    const double df = far ? rate_long() : mine;   // (DFlash 2 drafting short all-or-little rounds: ~60 of them)
    const bool go = best_ == kMtp
        ? theirs > mine * (1.0 + kToBlock) && (tok_[kDflash2] >= kBlockTokens || far_in)
        : df_len_ < kProseTokens || (df_len_ < kBackTokens && !(far && df * (1.0 + kToBlock) >= theirs)) ||
              theirs > df * (1.0 + kToMtp);
    if (go) {
        best_ = other;
        ++switches_;
        prev_tok_ = prev_ms_ = 0.0;   // (the other drafter is now the one drafting: its probes start again)
        prev_seen_ = 0;
        every_x_ = 1;
        short_x_ = 1;
        full_long_ = false;
    } else if (probe_short_) {
        short_x_ = std::min(short_x_ * 2, kBackoffMax);
        hold_rate_ = mine;
    } else if (probe_full_) {
        full_long_ = true;
    } else {
        every_x_ = std::min(every_x_ * 2, kBackoffMax);
    }
}

}  // namespace strata::spec
