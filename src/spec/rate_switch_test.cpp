// src/spec/rate_switch_test.cpp - RateSwitch: does each kind of text end up near its faster drafter, and does a
// text that changes kind move with it?
//
// Simulated rounds at the laptop's warm means (2026-12-11, each drafter alone, through the server): tokens a round and
// ms a round.  The MTP's rounds commit 1-3 tokens, DFlash 2's are all or little (8, or 1-4).  The engine's shadow
// of the MTP on a DFlash 2 round is drawn from the MTP's own distribution, its time the MTP's mean (`bias` scales its
// rate: a shadow that over- or underestimates the MTP).
//   prose  MTP 1.95 / 24.0 ms (81 tok/s)   DFlash 2 1.95 / 26.3 (74)
//   chat   MTP 1.82 / 24.9 (73)            DFlash 2 1.80 / 26.4 (68)
//   code   MTP 2.73 / 27.7 (99)            DFlash 2 4.24 / 39.6 (107)
//   math   MTP 2.60 / 26.7 (97)            DFlash 2 4.60 / 35.7 (129)
//   JSON   MTP 2.74 / 23.9 (115)           DFlash 2 7.50 / 42.2 (178)
// checks that
//   1. every text is within 5% of its faster drafter (the MTP's texts pay the time at home: ~1-3%);
//   2. prose -> JSON -> prose: both pieces near their faster drafter (JSON after prose not held by a lease);
//   3. a shadow 10% optimistic on code (DFlash 2's text by 9%) costs under 5%: the MTP's real rounds end the lease;
//      10% pessimistic on prose, no worse than DFlash 2 alone;
//   4. rounds observed a round late, and every 5th round not measured, change none of it.
// Each over 20 seeds: the speeds checked on their mean; how fast a switch follows the text reported (median, 90th
// percentile), with loose bounds against regressions only.
#include "strata/spec/rate_switch.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

using strata::spec::RateSwitch;

namespace {
constexpr int kSeeds = 20;
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-72s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}
struct Text {
    const char* name;
    double mtp_tok, mtp_ms, df_tok, df_ms;
    double rate(bool df) const { return df ? df_tok / df_ms : mtp_tok / mtp_ms; }
    double best() const { return rate(true) > rate(false) ? rate(true) : rate(false); }
};
constexpr Text kProse{"prose", 1.95, 24.0, 1.95, 26.3};
constexpr Text kChat{"chat", 1.82, 24.9, 1.80, 26.4};
constexpr Text kCode{"code", 2.73, 27.7, 4.24, 39.6};
constexpr Text kMath{"math", 2.60, 26.7, 4.60, 35.7};
constexpr Text kJson{"JSON", 2.74, 23.9, 7.50, 42.2};

struct Rng {
    unsigned s;
    double u() {
        s = s * 1103515245u + 12345u;
        return ((s >> 8) & 0xffff) / 65536.0;
    }
};
// the MTP: 1, 2 or 3 tokens with the given mean (its second draft holds only after its first)
int mtp_round(double mean, Rng& r) {
    const double x = mean - 1.0, p3 = x * x / 4.0, p2 = x - p3;   // P(>= 2) = p2, P(3) = p3, 1 + p2 + p3 = mean
    const double u = r.u();
    return u < p3 ? 3 : u < p2 ? 2 : 1;
}
// DFlash 2: all 8, or a few (1 + 3 coin flips) with the mean that leaves
int df_round(double mean, Rng& r) {
    const double low = mean < 2.5 ? mean : 2.5, pf = (mean - low) / (8.0 - low), q = (low - 1.0) / 3.0;
    if (r.u() < pf) return 8;
    int n = 1;
    for (int k = 0; k < 3; ++k) n += r.u() < q;
    return n;
}
double jitter(Rng& r) { return 0.85 + 0.30 * r.u(); }

struct Run {
    double tok = 0, ms = 0;
    int df_rounds = 0, rounds = 0, first_df = -1, first_mtp = -1;
    double rate() const { return tok / ms; }
};
struct Sim {
    RateSwitch s;
    RateSwitch::Drafter cur = s.next();
    int skip = 0, n = 0;
    double bias = 1.0;
};
// `tokens` of text `t`, as the engine calls it: the next round's drafter chosen before this round is observed
Run run(Sim& sim, const Text& t, double tokens, Rng& rng) {
    Run r;
    while (r.tok < tokens) {
        const RateSwitch::Drafter d = sim.cur;
        sim.cur = sim.s.next();
        const bool df = d == RateSwitch::kDflash2;
        const int tok = df ? df_round(t.df_tok, rng) : mtp_round(t.mtp_tok, rng);
        const double ms = (df ? t.df_ms : t.mtp_ms) * jitter(rng);
        const bool measured = sim.skip == 0 || ++sim.n % sim.skip != 0;
        sim.s.observe(d, tok, measured ? ms : 0.0);
        if (df) {
            sim.s.observe_shadow(mtp_round(t.mtp_tok, rng), t.mtp_ms * jitter(rng) / sim.bias);
            if (r.first_df < 0) r.first_df = r.rounds;
            ++r.df_rounds;
        } else if (r.first_mtp < 0) {
            r.first_mtp = r.rounds;
        }
        r.tok += tok;
        r.ms += ms;
        ++r.rounds;
    }
    return r;
}
// (a fraction of seeds, and the p-th smallest of a list)
double frac(const std::vector<bool>& v) {
    int n = 0;
    for (bool b : v) n += b;
    return v.empty() ? 0.0 : (double) n / (double) v.size();
}
int pct(std::vector<int> v, double q) {
    std::sort(v.begin(), v.end());
    return v.empty() ? -1 : v[(size_t) std::min<double>((double) v.size() - 1, q * (double) v.size())];
}
double mean(const std::vector<double>& v) {
    double s = 0;
    for (double x : v) s += x;
    return v.empty() ? 0.0 : s / (double) v.size();
}
}  // namespace

int main() {
    std::printf("rate_switch_test (%d seeds: speeds on their mean, timings reported)\n", kSeeds);
    char what[160];
    for (const Text& t : {kProse, kChat, kCode, kMath, kJson}) {
        std::vector<double> rate;
        int sw = 0;
        for (int seed = 1; seed <= kSeeds; ++seed) {
            Rng rng{(unsigned) seed * 7919u};
            Sim sim;
            rate.push_back(run(sim, t, 600, rng).rate());
            sw += (int) sim.s.switches();
        }
        std::snprintf(what, sizeof what, "%s: %.3f tok/ms, within 5%% of the faster's %.3f (%.1f switches an answer)", t.name,
                      mean(rate), t.best(), (double) sw / kSeeds);
        check(mean(rate) > 0.95 * t.best(), what);
    }
    for (const int skip : {0, 5}) {
        if (skip) std::printf("  (every %dth round not measured)\n", skip);
        std::vector<bool> prose_mtp, few_sw, to_df, to_mtp;
        std::vector<double> json_rate, prose_rate;
        std::vector<int> lag_df, lag_mtp;
        for (int seed = 1; seed <= kSeeds; ++seed) {
            Rng rng{(unsigned) seed * 104729u};
            Sim sim;
            sim.skip = skip;
            const Run p0 = run(sim, kProse, 600, rng);
            prose_mtp.push_back(p0.rounds - p0.df_rounds > p0.rounds / 2);
            few_sw.push_back(sim.s.switches() <= 4);
            const Run j = run(sim, kJson, 1200, rng);
            lag_df.push_back(j.first_df < 0 ? 9999 : j.first_df);
            to_df.push_back(j.first_df >= 0 && j.first_df < 40);
            json_rate.push_back(j.rate());
            const Run p = run(sim, kProse, 1200, rng);
            lag_mtp.push_back(p.first_mtp < 0 ? 9999 : p.first_mtp);
            to_mtp.push_back(p.first_mtp >= 0 && p.first_mtp < 80);
            prose_rate.push_back(p.rate());
        }
        // (how fast it follows the text: a report, not a check - the criterion is speed, checked above and below;
        //  a ~10% lead under ~7% noise a 64-token window takes ~130 tokens to show.  Loose bounds guard regressions.)
        std::printf("  report: prose, the MTP drafts most rounds of 600 tokens in %.0f%% of seeds; 4 switches or fewer "
                    "in %.0f%%\n", 100 * frac(prose_mtp), 100 * frac(few_sw));
        std::printf("  report: prose -> JSON, DFlash 2 after a median %d rounds, 90th percentile %d (within 40 in %.0f%%)\n",
                    pct(lag_df, 0.5), pct(lag_df, 0.9), 100 * frac(to_df));
        std::printf("  report: JSON -> prose, the MTP after a median %d rounds, 90th percentile %d (within 80 in %.0f%%)\n",
                    pct(lag_mtp, 0.5), pct(lag_mtp, 0.9), 100 * frac(to_mtp));
        std::snprintf(what, sizeof what, "prose -> JSON: 90th percentile under 100 rounds (a regression guard)");
        check(pct(lag_df, 0.9) < 100, what);
        std::snprintf(what, sizeof what, "JSON -> prose: 90th percentile under 300 rounds (a regression guard)");
        check(pct(lag_mtp, 0.9) < 300, what);
        std::snprintf(what, sizeof what, "prose -> JSON: %.3f tok/ms, within 7%% of %.3f", mean(json_rate), kJson.best());
        check(mean(json_rate) > 0.93 * kJson.best(), what);
        std::snprintf(what, sizeof what, "JSON -> prose: %.3f tok/ms, within 5%% of %.3f", mean(prose_rate), kProse.best());
        check(mean(prose_rate) > 0.95 * kProse.best(), what);
    }
    for (const double bias : {1.10, 0.90}) {
        const Text& t = bias > 1.0 ? kCode : kProse;
        std::vector<double> rate;
        for (int seed = 1; seed <= kSeeds; ++seed) {
            Rng rng{(unsigned) seed * 15485863u};
            Sim sim;
            sim.bias = bias;
            rate.push_back(run(sim, t, 600, rng).rate());
        }
        // (a shadow 10% pessimistic hides most of the MTP's lead on prose: no better than DFlash 2 alone there, which
        //  is why the shadow is calibrated against the MTP alone before it is trusted)
        const double within = bias > 1.0 ? 0.05 : 0.10;
        std::snprintf(what, sizeof what, "%s, shadow %+.0f%%: %.3f tok/ms, within %.0f%% of %.3f", t.name,
                      100 * (bias - 1.0), mean(rate), 100 * within, t.best());
        check(mean(rate) > (1.0 - within) * t.best(), what);
    }
    std::printf(g_fail ? "rate_switch_test: %d FAILED\n" : "rate_switch_test: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
