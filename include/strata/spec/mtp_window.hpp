// include/strata/spec/mtp_window.hpp - how many guesses the MTP makes in a round, and how many of them are checked.
//
// The MTP makes its guesses one after the other and says how likely each is.  It says far too much: with Qwen4 35B A3B, of
// the guesses it called 70 to 80% likely 41% held (nine prompts, 12,000 rounds, 2026-12-24).  So its figure is put right
// first, by what that series held and by how the last guesses did on this text.  Then a guess is checked while the chance
// that it holds, with all those before it, pays for its row:
//
//   chance >= the ms a checked row adds x the tokens a ms this text is being written at
//
// Both are measured as the rounds go, so a PC where a row is cheap checks more of them.  The first guess is always checked:
// its row is the cheapest, and how it does keeps the figures right.  The answer is the same whatever is checked.
#pragma once

#include <algorithm>
#include <cmath>

namespace strata::spec {

class MtpWindow {
public:
    /// The chance a guess holds when those before it did, from the one the MTP states.
    double chance(double stated) const {
        if (!(stated > 0.0)) return 0.0;
        const double z = std::log(held(stated) / (1.0 - held(stated))) + shift_;
        return 1.0 / (1.0 + std::exp(-z));
    }
    /// After `n` guesses: is another one worth making?
    bool more(const float* stated, int n) const { return all(stated, n) >= kAsk * price(); }
    /// The rows to check (1 + the guesses) of a round with room for `n` guesses; one not made is stated 0.
    int rows(const float* stated, int n) const {
        int k = std::min(n, 1);
        while (k < n && all(stated, k + 1) >= price()) ++k;
        return k + 1;
    }
    /// After a round: the first `kept` of the `checked` guesses held.
    void guesses(const float* stated, int checked, int kept) {
        for (int i = 0; i < checked && i <= kept; ++i)
            shift_ = std::clamp(shift_ + kLearn * ((i < kept ? 1.0 : 0.0) - chance(stated[i])), -3.0, 3.0);
    }
    /// ... and what it took: its rows, the tokens it wrote and its ms.
    void round(int rows, int tokens, double ms) {
        if (!(ms > 0.0)) return;
        ms = std::min(ms, 2.0 * ms_ / n_);   // (a stall says nothing of the row)
        n_ = kFade * n_ + 1.0;
        tokens_ = kFade * tokens_ + tokens;
        ms_ = kFade * ms_ + ms;
        const double r = rows - rows_, m = ms - ms_ / n_;
        rows_ += r / n_;
        rr_ = kSlow * rr_ + r * r;
        rm_ = kSlow * rm_ + r * m;
    }
    /// The ms a checked row adds to a round.
    double row_ms() const {
        const double mean = ms_ / n_;
        return std::clamp((rm_ + kPrior * kRow * mean) / (rr_ + kPrior), 0.03 * mean, 0.4 * mean);
    }
    /// The chance a guess needs to be worth its row.
    double price() const { return row_ms() * tokens_ / ms_; }

private:
    /// What held of the guesses stated at this chance.
    static double held(double stated) {
        constexpr double x[] = {0.0, 0.5, 0.55, 0.65, 0.75, 0.85, 0.935, 0.985, 1.0};
        constexpr double y[] = {0.01, 0.28, 0.31, 0.35, 0.41, 0.53, 0.64, 0.93, 0.985};
        int i = 1;
        while (i < 8 && stated > x[i]) ++i;
        return y[i - 1] + (y[i] - y[i - 1]) * (std::min(stated, 1.0) - x[i - 1]) / (x[i] - x[i - 1]);
    }
    double all(const float* stated, int n) const {
        double c = 1.0;
        for (int i = 0; i < n; ++i) c *= chance(stated[i]);
        return c;
    }

    static constexpr double kLearn = 0.1;    // how far one guess moves the odds
    static constexpr double kAsk = 1.3;      // making a guess adds about a third of what checking it does
    static constexpr double kFade = 0.97;    // of the speed, a round
    static constexpr double kSlow = 0.995;   // of a row's ms, a round
    static constexpr double kRow = 0.13;     // a row's share of a round, before any is measured,
    static constexpr double kPrior = 20.0;   // and what that is worth, in rounds a row from the mean

    double shift_ = 0.0;                                   // the odds, against the series'
    double n_ = 10.0, tokens_ = 18.0, ms_ = 210.0;         // the last rounds, fading
    double rows_ = 2.0, rr_ = 0.0, rm_ = 0.0;              // the mean rows; the ms by the rows, both from their means
};

}  // namespace strata::spec
