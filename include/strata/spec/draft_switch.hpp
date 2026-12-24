// include/strata/spec/draft_switch.hpp - which drafter drafts the next round: the MTP layer, or DFlash 2's block?
//
// Qwen4-35B-A3B has two drafters that win on different text.  The MTP guesses 2 tokens a round and its rounds are cheap;
// DFlash 2 guesses a block of 7 and its rounds cost more, so it pays where the text is predictable.  With both loaded
// (--draft-switch, the app's Drafting: Auto) this chooses round by round:
//
//   how predictable   the share of the guesses that held lately, whoever made them (kKeep a round): prose ~45%, code and
//                     maths 85% and more
//   what each writes  its tokens a second on text that predictable, measured once (kTokS), times how fast its rounds are on
//                     this PC against that one's (kMs, Speeds: kept from an answer to the next)
//
// and the faster of the two drafts, once it leads by kLead.  Both drafters follow every committed token whichever drafts
// (the engine keeps their caches), so a switch costs nothing.  It only chooses who drafts: every draft is verified, the
// output is unchanged.
//
// Until 2.1.0 it compared the two drafters' own rates in this answer, a few rounds of each at a time: rounds swing by half,
// so an answer of 200 tokens was over before it knew.  Replayed on nine kinds of text (bench/drafting-modes.md) that rule
// lost 4.6% to the better drafter alone, this one loses 1.5%; where a drafter's rounds are 25% slower, 5.4% and 3.7%.
// (What a drafter wrote here against kTokS would not do as the correction: a drafter is chosen where its text looks best,
// so it always writes a little less than expected, and the rule talked itself out of it.  The rounds' times do not know.)
#pragma once

#include <cstdint>

namespace strata::spec {

class DraftSwitch {
public:
    enum Drafter { kMtp = 0, kDflash2 = 1 };
    static constexpr double kKeep = 0.94;       // what a round leaves of the guesses counted before it
    static constexpr double kHeld = 0.8;        // an answer starts as if this share had held
    static constexpr double kHeldJson = 0.95;   // ... and one that is JSON from its first token, this
    static constexpr double kGuesses = 6.0;     // ... of this many guesses
    static constexpr double kLead = 0.07;       // the other drafter takes over when it is this much faster
    static constexpr double kTrustMs = 2000.0;  // rounds' time before this PC's own speeds count as much as kMs
    static constexpr double kSpeedKeep = 0.999; // what a round leaves of the times counted in Speeds

    /// The RTX 5070 Laptop 8 GB, Qwen4-35B-A3B GSQ-RCO IQ3_XXS, nine kinds of text (bench/drafting-modes.md):
    /// tokens a second by the share of the guesses that hold, in steps of 5%,
    static constexpr int kSteps = 20;
    static constexpr double kTokS[2][kSteps] = {
        {76, 76, 76, 76, 77, 77, 79, 79, 79, 79, 79, 80, 81, 85, 92, 99, 103, 105, 106, 108},
        {59, 59, 59, 64, 65, 68, 69, 70, 70, 72, 73, 76, 79, 88, 99, 109, 117, 123, 126, 134}};
    /// and the ms of a round by its rows (the last token and the guesses): 1, 2, ... (the MTP's have 3 at most).
    static constexpr int kRows = 8;
    static constexpr double kMs[2][kRows] = {{16.3, 18.3, 21.6, 21.6, 21.6, 21.6, 21.6, 21.6},
                                             {18.3, 20.8, 22.9, 25.8, 28.8, 31.7, 34.1, 35.7}};

    /// The rounds' time on this PC, and what kMs says of the same rounds.
    struct Speeds {
        double expected[2] = {0.0, 0.0}, took[2] = {0.0, 0.0};
        double factor(int d) const { return (expected[d] + kTrustMs) / (took[d] + kTrustMs); }
    };

    /// `held`: how predictable the answer is taken to be before its first guesses.
    explicit DraftSwitch(Speeds& speeds, double held = kHeld)
        : speeds_(speeds), held_(held * kGuesses), failed_((1.0 - held) * kGuesses),
          best_(tok_s(kDflash2) >= tok_s(kMtp) ? kDflash2 : kMtp) {}

    /// The drafter of the next round (when its draft is launched).
    Drafter next();
    /// After a round `d` drafted: its rows, how many of its guesses held, and its time.  It may come a round late (the engine
    /// chooses the next round's drafter before this round's time is known); `ms` 0: a time not to count (a round that captured
    /// its graph).
    void observe(Drafter d, int rows, int held, double ms);

    Drafter best() const { return best_; }
    double held() const { return held_ + failed_ > 0.0 ? held_ / (held_ + failed_) : 0.0; }
    double tok_s(Drafter d) const;   // what is expected of it now
    int64_t rounds(Drafter d) const { return rounds_[d]; }
    double tokens(Drafter d) const { return rounds_[d] > 0 ? (double) written_[d] / (double) rounds_[d] : 0.0; }   // a round
    int64_t switches() const { return switches_; }

private:
    Speeds& speeds_;
    double held_, failed_;   // the guesses that held and the rounds where one did not, fading by kKeep
    Drafter best_;
    int64_t switches_ = 0;
    int64_t rounds_[2] = {0, 0}, written_[2] = {0, 0};   // observed, and the tokens they committed
};

}  // namespace strata::spec
