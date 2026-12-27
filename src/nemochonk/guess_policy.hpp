// guess_policy.hpp - how many guesses of the next tokens a step of mantissa-nemochonk checks, and whose.
//
// A step that checks guesses gives more tokens and takes longer: each row picks experts of its own.  Two sources guess:
// the MTP head, whose guess costs a layer of its own, and the text so far (the tokens that followed the last ones the
// time before: free, and right mostly on code and quotations).  What a choice is worth is
//
//     the tokens it is expected to give - R x the milliseconds it is expected to take
//
// R the tokens a millisecond gives lately.  With R the best rate there is, the choices worth most are the ones that reach
// it, so R follows them up.  Everything else is learned as it goes: a step's time by its rows, the head's time, how often
// a guess of that confidence held, how often a copy after that many equal tokens did.  It only chooses what to check: the
// tokens are the trunk's own.
#pragma once

#include <algorithm>
#include <cstdio>
#include <string>

namespace nemo {

class GuessPolicy {
public:
    static constexpr int kRows = 4;       // a step's most rows
    static constexpr int kRest = 16, kRestMost = 64;   // steps the head rests when it doesn't pay, more each time
    static constexpr int kTries = 3;      // and those it then has to show it does
    static constexpr int kFirst = 6;      // its first steps, before it is judged

    // no head: only copies
    void headless() { has_head_ = false; }

    // ---- what to do
    // a copy of k tokens is at hand, after `match` equal ones: how many to check in place of the head's guesses (0: none)
    int copied(int k, int match) {
        k = std::min(k, kRows - 1);
        if (k <= 0) return 0;
        const double q = rate(copy_[bin(match)], kCopyPrior[bin(match)], 4);
        if (q > 0.5 && due(k + 1)) return k;
        const double other = std::max(alone(), resting() || !has_head_ ? -1e9 : head_worth());
        double best = other + 0.03;
        int n = 0;
        for (int j = 1; j <= k; ++j) {
            const double w = kept(q, j) - R() * step_ms(j + 1);
            if (w > best) best = w, n = j;
        }
        if (n > 0) { refused_ = 0; return n; }
        // (turned down a few times in a row, one is tried again: more of them the more is known)
        if (++refused_ < 4 + 2 * std::min(14.0, copy_[bin(match)].all)) return 0;
        refused_ = 0;
        return 1;
    }
    // whether the head guesses this step (called once a step that has no copy)
    bool head() {
        if (!has_head_) return false;
        if (head_n_ < kFirst && !tries_) return true;
        if (due(1)) return false;
        if (rest_ > 0) {
            if (--rest_ == 0) {   // (what it did before weighs as one try)
                tries_ = kTries;
                const double f = 1.0 / std::max(1.0, head_n_);
                head_n_ *= f, head_tok_ *= f, head_all_ms_ *= f;
            }
            return false;
        }
        if (tries_ > 0) return true;
        if (head_worth() > alone()) { long_ = kRest; return true; }
        rest_ = long_ - 1;
        long_ = std::min(2 * long_, kRestMost);
        return false;
    }
    bool resting() const { return rest_ > 0; }
    // the head's guesses so far, of these confidences: whether one more is worth its time
    bool another(const float* conf, int n) const {
        if (n >= kRows - 1) return false;
        double q = 1;
        for (int i = 0; i < n; ++i) q *= held_rate(conf[i]);
        // (its confidence as the later guesses' have been, and checked only where that pays)
        const double row = R() * (step_ms(n + 2) - step_ms(n + 1));
        double w = 0, all = 0;
        for (int i = 0; i < 10; ++i) {
            w += (later_[i] + 0.2) * std::max(0.0, q * held_rate((i + 0.5f) / 10) - row);
            all += later_[i] + 0.2;
        }
        return w / all > R() * head_ms_;
    }
    // how many of the head's n guesses to check
    int checked(const float* conf, int n) const {
        double e = 1, q = 1, best = e - R() * step_ms(1);
        int k = 0;
        for (int i = 0; i < std::min(n, kRows - 1); ++i) {
            q *= held_rate(conf[i]);
            e += q;
            const double w = e - R() * step_ms(i + 2);
            if (w > best || (q > 0.5 && due(i + 2))) best = std::max(best, w), k = i + 1;
        }
        return k;
    }

    // ---- what happened
    // the head's i-th guess, of this confidence, took ms
    void head_took(int i, float conf, double ms) {
        if (i > 0) {
            for (double& x : later_) x *= 0.97;
            later_[at(conf)] += 1;
        }
        head_ms_ = head_ms_ > 0 ? head_ms_ + 0.1 * (std::min(ms, 3 * head_ms_) - head_ms_) : ms;
    }
    // a step of `rows` rows took ms (the trunk alone), the whole of it all_ms (the head's guesses too), and gave `tokens`
    void step_took(int rows, double ms, double all_ms, int tokens) {
        rows = std::max(1, std::min(rows, kRows));
        if (seen_[rows]++ == 0) return;   // (its first: the graphs' capture)
        ++round_;
        if (n_[rows] > 0) {   // (a stall counts as twice what the size takes)
            const double most = 2 * ms_[rows], extra = all_ms - ms;
            ms = std::min(ms, most);
            all_ms = ms + extra;
        }
        if (due(rows)) n_[rows] = 0;   // (what it took long ago: with other experts in the cache)
        at_round_[rows] = round_;
        last_[rows][n_[rows]++ % kLast] = ms;
        double v[kLast];
        const int n = std::min(n_[rows], kLast);
        std::copy(last_[rows], last_[rows] + n, v);
        std::sort(v, v + n);
        double sum = 0;
        for (int i = n / 4; i < n - n / 4; ++i) sum += v[i];
        ms_[rows] = sum / (n - n / 4 * 2);
        tok_ = 0.98 * tok_ + tokens;
        time_ = 0.98 * time_ + all_ms;
    }
    // a step with the head's guesses, k of them checked and `held` kept (all_ms: as above)
    void head_held(const float* conf, int k, int held, double all_ms) {
        for (int i = 0; i < k && i <= held; ++i) {
            add(conf_[at(conf[i])], i < held);
            add(head_, i < held);
        }
        if (head_n_ > 0) all_ms = std::min(all_ms, 3 * head_all_ms_ / head_n_);
        head_n_ = 0.95 * head_n_ + 1;
        head_tok_ = 0.95 * head_tok_ + 1 + held;
        head_all_ms_ = 0.95 * head_all_ms_ + all_ms;
        if (tries_ > 0) --tries_;
    }
    // a guess of the head's that wasn't checked, but whose place the step's last token took
    void head_unchecked(float conf, bool right) {
        add(conf_[at(conf)], right);
        add(head_, right);
    }
    // a step with k copies, `held` of them kept
    void copies_held(int k, int held, int match) {
        for (int i = 0; i < k && i <= held; ++i) add(copy_[bin(match)], i < held);
    }

    // ---- what it knows
    double step_ms(int rows) const {
        if (n_[rows] > 0) return ms_[rows];
        for (int d = 1; d < kRows; ++d)
            for (int t : {rows - d, rows + d})
                if (t >= 1 && t <= kRows && n_[t] > 0) return ms_[t] * (1 + kRow * (rows - 1)) / (1 + kRow * (t - 1));
        return 0;
    }
    double R() const { return time_ > 0 ? tok_ / time_ : 0; }
    std::string text() const {
        char b[256];
        std::snprintf(b, sizeof b, "%.1f %.1f %.1f %.1f ms by rows, the head's guess %.1f ms, %.0f%% of its guesses held and "
                      "%.0f%% of the copies", step_ms(1), step_ms(2), step_ms(3), step_ms(4), head_ms_,
                      100 * rate(head_, 0, 0), 100 * rate(copy_[0].all + copy_[1].all + copy_[2].all + copy_[3].all > 0 ?
                      Rate{copy_[0].ok + copy_[1].ok + copy_[2].ok + copy_[3].ok,
                           copy_[0].all + copy_[1].all + copy_[2].all + copy_[3].all} : Rate{}, 0, 0));
        std::string s = b;
        if (head_.all > 0) s += "; by the head's confidence, how many held (of so many lately):";
        for (int i = 0; i < 10; ++i)
            if (conf_[i].all >= 1) {
                std::snprintf(b, sizeof b, " %.1f %.0f%% (%.0f)", i / 10.0, 100 * rate(conf_[i], 0, 0), conf_[i].all);
                s += b;
            }
        return s;
    }

private:
    struct Rate { double ok = 0, all = 0; };
    static void add(Rate& r, bool ok) { r.ok = 0.98 * r.ok + ok; r.all = 0.98 * r.all + 1; }
    static double rate(const Rate& r, double prior, double weight) {
        return r.all + weight > 0 ? (r.ok + prior * weight) / (r.all + weight) : 0;
    }
    static constexpr double kCopyPrior[4] = {0.42, 0.7, 0.85, 0.93};
    static constexpr double kRow = 0.35;   // (a row more, as a part of a step of one, until it is measured)
    static int bin(int match) { return match < 5 ? 0 : match < 8 ? 1 : match < 14 ? 2 : 3; }
    static int at(float conf) { return std::max(0, std::min(9, (int) (conf * 10))); }
    double held_rate(float conf) const { return rate(conf_[at(conf)], conf, 10); }
    static double kept(double q, int k) {
        double e = 1, p = 1;
        for (int i = 0; i < k; ++i) e += p *= q;
        return e;
    }
    // a size not measured for a while, or never yet
    bool due(int rows) const { return round_ > at_round_[rows] + kAgain; }
    double alone() const { return 1 - R() * step_ms(1); }
    double head_worth() const { return head_n_ > 0 ? (head_tok_ - R() * head_all_ms_) / head_n_ : 0; }

    static constexpr int kLast = 16, kAgain = 64;
    bool has_head_ = true;
    long round_ = 0, at_round_[kRows + 1] = {};
    double ms_[kRows + 1] = {}, last_[kRows + 1][kLast] = {};   // a size's time: its last ones' middle half on average
    int n_[kRows + 1] = {}, seen_[kRows + 1] = {};
    double tok_ = 0, time_ = 0;
    double head_ms_ = 0, head_n_ = 0, head_tok_ = 0, head_all_ms_ = 0;
    int rest_ = 0, long_ = kRest, tries_ = 0, refused_ = 0;
    Rate conf_[10], head_, copy_[4];   // by confidence, all of them, by the match's length
    double later_[10] = {};            // the confidences of the guesses after a first one
};

}  // namespace nemo
