// include/strata/spec/rate_switch.hpp - Drafting Auto, by measured rates: DFlash 2 drafts unless the MTP is faster.
//
// Qwen4-35B-A3B has two drafters (--draft-switch loads both): DFlash 2's block of 8 and the MTP layer's 2 drafts.
// Warm, on the 8 GB laptop (2026-12-11, tok/s, each alone): DFlash 2 leads on code (106 / 98), math (130 / 97) and
// JSON (180 / 114); the MTP on chat (75 / 67) and prose (82 / 74).  DFlash 2's worst case is ~-10% (chat, prose), the
// MTP's ~-37% (JSON).  So DFlash 2 is home: every answer starts on it, and the MTP drafts only where it is measured
// faster.  No length of round decides anything, only rates: DraftSwitch (draft_switch.hpp, the previous policy, still
// selectable) keyed on DFlash 2's tokens a round, set from cold runs, and kept the MTP on warm code where DFlash 2 was
// 9% faster.
//
//   rates     tokens committed a millisecond, a ratio of sums over the last kH tokens of rounds (rounds not measured
//             left out), reset at every answer (the text's kind changes between requests).  Three windows:
//               DFlash 2   its real rounds
//               shadow     the MTP on DFlash 2's rounds (observe_shadow): it drafts from the round's last verified row
//                          as it would have, its drafts scored against the tokens committed after, its time the
//                          engine's estimate of its round (the same cost model as DFlash 2's: verify of its window +
//                          its draft + the rounds' common overhead)
//               MTP        its real rounds
//   to MTP    at home, once DFlash 2 and the shadow both have kH fresh tokens: the shadow kM above DFlash 2.  Only
//             shadow figures decide this (a biased shadow then errs the same way every time, and the lease exits
//             below catch it on real rounds).
//   lease     the MTP drafts at most kLease tokens, then DFlash 2 again (both measured afresh, side by side).  Earlier
//             when its real rate, once it has kH tokens of its own, falls under DFlash 2's last, or moves more than
//             2 kM from its first full window in either direction: the text has changed, and DFlash 2 may now be the
//             faster (code or JSON after prose, where the MTP gets faster too but DFlash 2 much more).
//
// Two parameters, neither tied to a prompt: kH, the evidence (~20 rounds of 2-5 tokens: a rate's noise there is a few
// percent) and kM, the smallest lead worth a switch.  The lease (8 kH) costs ~1/9 of the tokens at home where the MTP
// leads by ~10%: ~1%.
//
// Both drafters follow every committed token whichever drafts (the engine keeps their caches), so a switch costs no
// catch-up.  It only chooses who drafts: every draft is verified, the output is unchanged.
#pragma once

#include <cstdint>
#include <deque>
#include <utility>

namespace strata::spec {

class RateSwitch {
public:
    enum Drafter { kMtp = 0, kDflash2 = 1 };
    static constexpr double kH = 64.0;          // tokens of evidence (each rate's window)
    static constexpr double kM = 0.05;          // the MTP drafts when its shadow is this much faster
    static constexpr double kLease = 8.0 * kH;  // the MTP's tokens before DFlash 2 is measured again
    // a difference counts beyond this many standard errors of the two windows: to the MTP on one (a wrong switch costs
    // little, the lease exits catch it; a missed one costs the MTP's lead for as long as it is missed), and everything
    // that ends a lease or restarts the evidence on two
    static constexpr double kZEnter = 1.0, kZ = 2.0;

    RateSwitch() = default;

    /// The drafter of the next round (once a round, when its draft is launched).
    Drafter next();
    /// After a round `d` drafted: the tokens it committed (accepted drafts + 1) and its time.  Once for every next(),
    /// in the same order; it may come a round late (the engine chooses the next round's drafter before this round's
    /// time is known); `ms` 0: a round not to measure (a lookup window, a graph capture, a long catch-up).
    void observe(Drafter d, int tokens, double ms);
    /// A shadow round of the MTP, scored: the tokens its round would have committed (1 + its drafts that matched the
    /// committed tokens, in order) and its estimated time.
    void observe_shadow(int tokens, double ms);

    Drafter best() const { return mode_; }
    double rate(Drafter d) const { return real_[d].rate(); }
    double shadow_rate() const { return shadow_.rate(); }
    double tokens(Drafter d) const { return real_[d].per_round(); }   // tokens a round in the window
    int64_t rounds(Drafter d) const { return used_[d]; }
    int64_t switches() const { return switches_; }
    int64_t early_exits() const { return early_; }
    int64_t restarts() const { return restarts_; }   // the evidence started again at home (the text changed)

private:
    struct Window {   // the most recent rounds that make up `cap` tokens: a ratio of sums
        explicit Window(double c) : cap(c) {}
        double cap;
        std::deque<std::pair<int, double>> r;
        double tok = 0.0, ms = 0.0, fresh = 0.0;   // fresh: tokens measured since the last reset of the evidence
        void add(int t, double m);
        void clear() { r.clear(); tok = ms = fresh = 0.0; }
        double rate() const { return ms > 0.0 ? tok / ms : 0.0; }
        double per_round() const { return r.empty() ? 0.0 : tok / (double) r.size(); }
        double se() const;   // the rate's standard error over its rounds
    };
    void go(Drafter d, bool early);
    static bool moved(const Window& now, const Window& all);
    void decide();
    // DFlash 2 and the shadow: everything since home (up to a lease's tokens), so a small lead shows once enough is
    // measured; the MTP's real rounds: its last kH tokens, to see the text change under it
    Window real_[2] = {Window(kH), Window(kLease)}, shadow_{kLease};
    Window df_now_{kH};   // DFlash 2's last kH tokens: the text changing at home
    double on_mtp_ = 0.0;      // tokens the MTP drafted in this lease
    double df_last_ = 0.0;     // DFlash 2's rate when the lease began
    double df_last_se_ = 0.0;
    double mtp_first_ = 0.0;   // the MTP's rate over its first full window of this lease (0 until then)
    double mtp_first_se_ = 0.0;
    Drafter mode_ = kDflash2;
    int64_t used_[2] = {0, 0};
    int64_t switches_ = 0, early_ = 0, restarts_ = 0;
};

}  // namespace strata::spec
