// include/strata/spec/draft_switch.hpp - which drafter drafts the next round: the MTP layer, or DFlash 2's block?
//
// Qwen4-35B-A3B has two drafters that win on different text (the 8 GB laptop, GSQ-RCO IQ3_XXS, tok/s): the MTP layer
// Qwen updated on 2026-12-07, 2 drafts a round, wins on code (88.8 against 82.9), chat (73.3 / 67.1) and prose
// (79.3 / 73.3); DFlash 2's block of 8 wins on structured output, JSON (171.9 / 107.0), where it commits ~7.4 tokens a
// round against ~2.7.  Its rounds cost more (26-48 ms against 20-30), so it pays only where most of its block holds.
// With both loaded (--draft-switch) this picks the drafter round by round from what each has just done:
//
//   rate   tokens committed a millisecond of round - the drafting drafter's as two EMAs (tokens, ms), the other's
//          from its last probe's rounds together (a lookup window or a round that captured its graph not counted)
//   probe  the other drafter drafts kProbeRounds rounds every kProbeEvery rounds (its rate goes stale as the text
//          changes), and DFlash 2 at once when the MTP has held every draft kFullStreak rounds running (the text has
//          become predictable: JSON, a list, code copied back) and was not tried in the last kFullGap rounds
//   switch DFlash 2 takes over when its probe committed kBlockTokens or more a round and its rate is kToBlock above
//          the MTP's; the MTP takes back when DFlash 2's rounds fall under kBackTokens, or its rate is within kToMtp
//          of DFlash 2's.  On most text the two are close and a round's tokens vary a lot; DFlash 2 wins clearly only
//          where most of its block holds (structured output: ~7.4 tokens a round, against ~2 on prose and ~4 on
//          code, where the MTP is faster), which its own acceptance tells with little noise
//
// Both drafters follow every committed token whichever drafts (the engine keeps their caches), so a switch costs no
// catch-up.  It only chooses who drafts: every draft is verified, the output is unchanged.
#pragma once

#include <cstdint>

namespace strata::spec {

class DraftSwitch {
public:
    enum Drafter { kMtp = 0, kDflash2 = 1 };
    static constexpr double kAlpha = 0.15;     // EMA weight of the drafting drafter's new round
    static constexpr double kToBlock = 0.10;   // DFlash 2 drafts when its rate is this much above the MTP's
    static constexpr double kBlockTokens = 4.5; // ... and its probe committed this many tokens a round,
    static constexpr double kBackTokens = 3.5;  // the MTP again when DFlash 2's rounds commit fewer than this,
    static constexpr double kToMtp = 0.05;     // or the MTP's rate is at most this much below DFlash 2's
    static constexpr int kProbeEvery = 48;
    static constexpr int kProbeRounds = 3;
    static constexpr int kFullStreak = 4;
    static constexpr int kFullGap = 32;

    explicit DraftSwitch(Drafter start = kMtp) : best_(start) {}

    /// The drafter of the next round (once a round, when its draft is launched).
    Drafter next();
    /// After a round `d` drafted: the tokens it committed (accepted drafts + 1), its time, and whether every draft held.
    /// Once for every next(), in the same order, and it may come a round late (the engine chooses the next round's
    /// drafter before this round's time is known); `ms` 0: a round not to measure (a lookup window, a graph capture).
    void observe(Drafter d, int tokens, double ms, bool all_held);

    Drafter best() const { return best_; }
    double rate(Drafter d) const { return ms_[d] > 0.0 ? tok_[d] / ms_[d] : 0.0; }
    double tokens(Drafter d) const { return tok_[d]; }   // tokens a round (the rate's numerator)
    int64_t rounds(Drafter d) const { return used_[d]; }
    int64_t switches() const { return switches_; }

private:
    void settle();
    double tok_[2] = {0.0, 0.0}, ms_[2] = {0.0, 0.0};   // the rate: tok_ / ms_
    double probe_tok_ = 0.0, probe_ms_ = 0.0;           // the probe's rounds so far
    int probe_seen_ = 0;
    int64_t seen_[2] = {0, 0};     // rounds observed
    int64_t used_[2] = {0, 0};     // rounds chosen
    int64_t last_[2] = {0, 0};     // the round each was last chosen
    int64_t round_ = 0, switches_ = 0;
    Drafter best_;
    Drafter probing_ = kMtp;
    int probe_left_ = 0;           // probe rounds still to be chosen
    int probe_out_ = 0;            // probe rounds chosen and not observed yet
    int full_streak_ = 0;
    uint64_t pend_probe_ = 0;      // next()'s choices not observed yet, oldest in bit 0: 1 = a probe round
    int pend_n_ = 0;
};

}  // namespace strata::spec
