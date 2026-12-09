// include/strata/spec/draft_switch.hpp - which drafter drafts the next round: the MTP layer, or DFlash 2's block?
//
// Qwen4-35B-A3B has two drafters that win on different text (the 8 GB laptop, GSQ-RCO IQ3_XXS, tok/s): the MTP layer
// Qwen updated on 2026-12-07, 2 drafts a round, wins on code (88.8 against 82.9), chat (73.3 / 67.1) and prose
// (79.3 / 73.3); DFlash 2's block of 8 wins on structured output, JSON (171.9 / 107.0), where it commits ~7.4 tokens a
// round against ~2.7.  Its rounds cost more (26-48 ms against 20-30), so it pays only where most of its block holds.
// With both loaded (--draft-switch) this picks the drafter round by round from what each has just done:
//
//   rate   tokens committed a millisecond of round - the drafting drafter's as two EMAs (tokens, ms; kAlpha), the
//          other's from its last two probes' rounds together (a lookup window or a round that captured its graph
//          not counted)
//   probe  the other drafter drafts a few rounds (the MTP kProbeRounds, DFlash 2 kProbeRoundsDf: its rounds on
//          structured text are all or little) every kProbeEvery rounds, twice as far apart after each probe that
//          changed nothing (up to kBackoffMax times); DFlash 2 also when the MTP has held every draft kFullStreak
//          rounds running (the text has become predictable: JSON, a list, code copied back; kFullStreakLong after one
//          such probe that changed nothing) and was not tried in the last kFullGap rounds; the MTP also when DFlash
//          2's rounds have shortened under kBackTokens (kAlphaLen) and it was not tried in the last kShortGap rounds
//   switch only when a probe ends, on the rates then: DFlash 2 takes over when its probes committed kBlockTokens or
//          more a round and its rate is kToBlock above the MTP's; the MTP takes back when DFlash 2's rounds are
//          under kBackTokens, or the MTP's rate is kToMtp above DFlash 2's.  The token lengths decide most of it:
//          DFlash 2 wins only where most of its block holds (structured output: ~6-7.4 tokens a round, against ~2
//          on prose and ~4 on code, where the MTP is faster).  A far lead (kToBlockFar) overrides the lengths:
//          DFlash 2 takes over whatever its rounds' length (on two probes pooled: a first probe against the MTP's
//          first rounds is noise).  Where its rounds are short over its last ~60 (kAlphaLong, under kBlockTokens),
//          it keeps drafting under kBackTokens while its rate over those rounds leads by kToBlock, and gives way on
//          that rate (kToMtp) rather than on its last ~25 rounds' (all or little: they swing); its short-rounds
//          probes then twice as far apart each time (up to kBackoffMax), and soon again once its rate now
//          (kAlphaNow) falls by kToMtp; rounds as short as prose's (kProseTokens) give the MTP the text back at
//          once.  Started on DFlash 2 (an answer that is JSON from its first token), the MTP
//          is first tried after kProbeEvery of its rounds, not 3
//
// JSON asked for in words (no response_format; the laptop, 2026-12-08): the MTP's rounds 2.7 tokens at 0.072 tok/ms,
// DFlash 2's probes 3.6 tokens at 0.118 - under kBlockTokens, so the MTP drafted the whole answer, 59.9 tok/s against
// 91.3 on DFlash 2 (draft_switch_test: "JSON in words").  Then JSON with response_format (2026-12-09), started on
// DFlash 2: its rounds 3.8-4.4 tokens at 0.110-0.120 tok/ms against the MTP's 0.082-0.089, and the first short-rounds
// probe gave the answer back to the MTP for 137-253 of its rounds, 2-5 switches, 107-112 tok/s (draft_switch_test:
// "JSON, started on DFlash 2")
//
// The first policy compared the drafting drafter's EMA with the other's last probe every round, and on the laptop's
// JSON (the MTP's rounds nearly always full, 0.10-0.11 tok/ms; DFlash 2's all or little, 0.11-0.14) it switched 31
// times in one answer, 442 of its rounds on the MTP: 94 tok/s against DFlash 2's 153 (draft_switch_test: "laptop
// JSON").
//
// Both drafters follow every committed token whichever drafts (the engine keeps their caches), so a switch costs no
// catch-up.  It only chooses who drafts: every draft is verified, the output is unchanged.
#pragma once

#include <cstdint>

namespace strata::spec {

class DraftSwitch {
public:
    enum Drafter { kMtp = 0, kDflash2 = 1 };
    static constexpr double kAlpha = 0.08;     // EMA weight of the drafting drafter's new round
    static constexpr double kToBlock = 0.05;   // DFlash 2 drafts when its rate is this much above the MTP's
    static constexpr double kBlockTokens = 4.5; // ... and its probe committed this many tokens a round,
    static constexpr double kBackTokens = 3.5;  // the MTP again when DFlash 2's rounds commit fewer than this,
    static constexpr double kToMtp = 0.15;     // or the MTP's rate is this much above DFlash 2's (its EMA is noisy)
    static constexpr double kToBlockFar = 0.30; // a lead this large: DFlash 2 drafts whatever its rounds' length,
                                                // and keeps drafting when they are short
    static constexpr int kProbeEvery = 48;
    static constexpr int kProbeRounds = 3;     // the MTP's probes
    static constexpr int kProbeRoundsDf = 5;   // DFlash 2's
    static constexpr int kFullStreak = 4;
    static constexpr int kFullGap = 32;
    static constexpr int kBackoffMax = 8;      // a timer probe that changed nothing: the next twice as far, up to 8x
    static constexpr int kFullStreakLong = 6;  // a full-streak one: the next after a streak this long
    static constexpr int kShortGap = 12;       // DFlash 2's rounds short: the MTP tried if not in the last 12 rounds
    static constexpr double kAlphaLen = 0.08;  // DFlash 2's round length (kBlockTokens, kBackTokens): a slower EMA
    static constexpr double kProseTokens = 2.5; // DFlash 2's rounds this short (prose: ~2, as the MTP's): the MTP
                                                // takes back whatever the rates (its rounds cost more)
    static constexpr double kAlphaNow = 0.15;  // DFlash 2's rate now, for a far lead kept (kToBlockFar): a fast EMA
    static constexpr double kAlphaLong = 0.03; // ... and over its last ~60 rounds, to keep it on short ones (all or
                                               // little: kAlpha's ~25 rounds swing 0.08-0.14 tok/ms at 0.115)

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
    double prev_tok_ = 0.0, prev_ms_ = 0.0;   // the probe before (pooled with the next: kept until a switch)
    int prev_seen_ = 0;
    bool pooled_ = false;     // the rate settle() compares pools two probes
    int64_t seen_[2] = {0, 0};     // rounds observed
    int64_t used_[2] = {0, 0};     // rounds chosen
    int64_t last_[2] = {0, 0};     // the round each was last chosen
    int64_t round_ = 0, switches_ = 0;
    Drafter best_;
    Drafter probing_ = kMtp;
    int probe_left_ = 0;           // probe rounds still to be chosen
    int probe_out_ = 0;            // probe rounds chosen and not observed yet
    int full_streak_ = 0;
    int every_x_ = 1;               // the timer's backoff
    bool full_long_ = false;        // the full-streak trigger's: kFullStreakLong
    bool probe_full_ = false;       // the probe going on was the full-streak trigger's
    bool probe_short_ = false;      // ... the short-rounds trigger's
    int short_x_ = 1;               // the short-rounds trigger's backoff (DFlash 2 kept by a far lead)
    double hold_rate_ = 0.0;        // DFlash 2's rate when it was last kept so: a fall of kToMtp tries the MTP again
    double now_tok_ = 0.0, now_ms_ = 0.0;   // DFlash 2's rate now (kAlphaNow): the slow EMA lags a turn of the text
    double rate_now() const { return now_ms_ > 0.0 ? now_tok_ / now_ms_ : 0.0; }
    double long_tok_ = 0.0, long_ms_ = 0.0;  // DFlash 2's rate over its last ~60 rounds (kAlphaLong)
    double rate_long() const { return long_ms_ > 0.0 ? long_tok_ / long_ms_ : 0.0; }
    // DFlash 2's rounds short over its last ~60 (under kBlockTokens: not the 6-7.4 of repetitive JSON), with enough of
    // them to tell: then short rounds alone do not give the MTP the text back, a rate behind DFlash 2's does
    bool short_text() const { return seen_[kDflash2] >= 2 * kProbeRoundsDf && long_tok_ < kBlockTokens; }
    double df_len_ = 0.0;           // DFlash 2's tokens a round, every round of it (kAlphaLen)
    uint64_t pend_probe_ = 0;      // next()'s choices not observed yet, oldest in bit 0: 1 = a probe round
    int pend_n_ = 0;
};

}  // namespace strata::spec
