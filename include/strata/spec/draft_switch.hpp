// include/strata/spec/draft_switch.hpp - which drafter drafts the next round: the MTP layer, or DFlash 2's block?
//
// Qwen4-35B-A3B has two drafters that win on different text.  The MTP guesses 2 tokens a round and its rounds are cheap;
// DFlash 2 guesses a block of 7 and its rounds cost more, so it pays where the text is predictable.  With both loaded
// (--draft-switch, the app's Drafting: Auto) this chooses round by round:
//
//   how predictable   the share of the guesses that held lately, whoever made them (kKeep a round): prose ~45%, code and
//                     JSON 85% and more
//   what each writes  its tokens a second on text that predictable, measured once (kTokS) and corrected by what it wrote on
//                     this PC so far (Speeds, kept from an answer to the next)
//
// and the faster of the two drafts.  Both drafters follow every committed token whichever drafts (the engine keeps their
// caches), so a switch costs nothing, and the one not chosen is tried for kTryRounds rounds every kTryEvery to keep its
// correction honest.  It only chooses who drafts: every draft is verified, the output is unchanged.
//
// Until 2.1.0 it compared the two drafters' rates of this answer alone, from a few rounds of each at a time: rounds swing
// by half, so an answer of 200 tokens was over before it knew, and it lost 6.6% to the better drafter alone (nine kinds
// of text on the RTX 5070 Laptop 8 GB, the rounds of each drafter replayed: bench/drafting-modes.md); this loses 3.9%.
#pragma once

#include <cstdint>

namespace strata::spec {

class DraftSwitch {
public:
    enum Drafter { kMtp = 0, kDflash2 = 1 };
    static constexpr double kKeep = 0.9;        // what a round leaves of the guesses counted before it
    static constexpr double kHeld = 0.8;        // an answer starts as if this share had held
    static constexpr double kHeldJson = 0.95;   // ... and one that is JSON from its first token, this
    static constexpr double kGuesses = 6.0;     // ... of this many guesses
    static constexpr int kTryEvery = 64;        // the other drafter's turn, at most this often
    static constexpr int kTryRounds = 3;
    static constexpr double kTrust = 100.0;     // tokens' worth of trust in kTokS before this PC's own rounds count more
    static constexpr double kSpeedKeep = 0.999; // what a round leaves of the tokens counted in Speeds

    /// Tokens a second by the share of the guesses that hold, in steps of 5% (the RTX 5070 Laptop 8 GB, Qwen4-35B-A3B
    /// GSQ-RCO IQ3_XXS, nine kinds of text; bench/drafting-modes.md).
    static constexpr int kSteps = 20;
    static constexpr double kTokS[2][kSteps] = {
        {72, 72, 72, 79, 79, 79, 79, 79, 79, 79, 79, 79, 79, 79, 82, 86, 90, 92, 93, 96},
        {58, 58, 61, 62, 62, 62, 63, 65, 66, 67, 68, 70, 72, 78, 90, 99, 105, 108, 110, 111}};

    /// What each drafter wrote and what kTokS expected of it in that time, over this PC's answers.
    struct Speeds {
        double tokens[2] = {0.0, 0.0}, expected[2] = {0.0, 0.0};
        double factor(int d) const { return (tokens[d] + kTrust) / (expected[d] + kTrust); }
    };

    /// `held`: how predictable the answer is taken to be before its first guesses.
    explicit DraftSwitch(Speeds& speeds, double held = kHeld)
        : speeds_(speeds), held_(held * kGuesses), failed_((1.0 - held) * kGuesses), best_(faster()) {}

    /// The drafter of the next round (once a round, when its draft is launched).
    Drafter next();
    /// After a round `d` drafted: how many of its guesses held, whether one failed, and its time.  It may come a round late (the
    /// engine chooses the next round's drafter before this round's time is known); `ms` 0: a time not to count (a round that
    /// captured its graph).
    void observe(Drafter d, int held, bool failed, double ms);

    Drafter best() const { return best_; }
    double held() const { return held_ + failed_ > 0.0 ? held_ / (held_ + failed_) : 0.0; }
    int64_t rounds(Drafter d) const { return rounds_[d]; }
    double tokens(Drafter d) const { return rounds_[d] > 0 ? (double) written_[d] / (double) rounds_[d] : 0.0; }   // a round
    double tok_s(Drafter d) const;   // what is expected of it now
    int64_t switches() const { return switches_; }

private:
    Drafter faster() const { return tok_s(kDflash2) >= tok_s(kMtp) ? kDflash2 : kMtp; }
    Speeds& speeds_;
    double held_, failed_;   // the guesses that held and the rounds where one did not, fading by kKeep
    Drafter best_;
    int64_t round_ = 0, switches_ = 0;
    int64_t last_[2] = {0, 0};      // the round each was last the faster
    int64_t rounds_[2] = {0, 0}, written_[2] = {0, 0};   // observed, and the tokens they committed
};

}  // namespace strata::spec
