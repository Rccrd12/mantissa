// src/spec/draft_switch_test.cpp - DraftSwitch: does each kind of text end up with its faster drafter?
//
// Simulated rounds at the laptop's measured means (GSQ-RCO IQ3_XXS: tokens a round / ms a round, from the tok/s and the
// tokens per round of tools/dflash2_bench.py), as the engine calls it - the next round's drafter chosen before this
// round's time is known:
//   prose  MTP 1.92 / 24.2 ms (79.3 tok/s)    DFlash 2 1.96 / 26.7 ms (73.3)
//   code   MTP 2.64 / 29.7 ms (88.8)          DFlash 2 4.01 / 48.4 ms (82.9)
//   JSON   MTP 2.72 / 25.4 ms (107.0)                                 DFlash 2 7.41 / 43.1 ms (171.9)
//   JSON asked in words  MTP 2.70 / 37.5 ms (72.0)                     DFlash 2 3.60 / 30.5 ms (118.0)
// (the MTP's rounds where both its drafts held: as often as its mean needs - 3 tokens those, 1-2 the others)
// checks that
//   1. prose and code are drafted by the MTP (DFlash 2's probes aside), JSON by DFlash 2 (3/4 of its rounds), each within 5% of its best drafter's speed (8% on the
//      laptop's JSON, where DFlash 2 leads by ~20% only; 10% on JSON asked in words, where DFlash 2 takes over only
//      on its second probe, ~50 rounds in), switching at most 3 times in 400 rounds;
//   2. prose -> JSON -> prose switches both ways within a few dozen rounds;
//   3. the probes of the other drafter cost little: prose loses < 2% to the MTP alone;
//   4. rounds observed a round late, and rounds not measured, change none of it;
//   5. JSON asked for in words goes to DFlash 2 on its far lead, and JSON started on DFlash 2 stays there, though
//      their rounds are short (and the text turning to prose after it goes back to the MTP).
#include "strata/spec/draft_switch.hpp"

#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <tuple>

using strata::spec::DraftSwitch;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-66s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}
struct Text {
    double mtp_tok, mtp_ms, df_tok, df_ms, mtp_full;
    double df_full = 0.0;   // DFlash 2's rounds that commit its whole block (8), the others 1 .. what the mean leaves
};
constexpr Text kProse{1.92, 24.2, 1.96, 26.7, 0.30};
constexpr Text kCode{2.64, 29.7, 4.01, 48.4, 0.70};
constexpr Text kJson{2.72, 25.4, 7.41, 43.1, 0.75};
// basalt-bench's structured output as the laptop's first --draft-switch run saw it (the MTP's rounds 2.7-3.0 tokens,
// 0.098-0.109 tok/ms; DFlash 2's 6.15, 0.113-0.136): the MTP's rounds nearly always full, DFlash 2's all or little -
// where the first policy went back and forth 31 times
constexpr Text kJsonLaptop{2.85, 27.0, 6.15, 47.0, 0.90, 0.70};
// JSON asked for in words, through the server (no response_format; the laptop, 2026-12-08): the MTP's rounds 2.7
// tokens at 0.072 tok/ms, DFlash 2's probes 3.6 tokens at 0.118 - its lead far, its rounds short
constexpr Text kJsonWords{2.70, 37.5, 3.60, 30.5, 0.75};
// JSON with response_format, invented names, emails and dates (the laptop, 2026-12-09): the engine starts on DFlash 2
// (draft_start=1); its rounds 3.8-4.4 tokens at 0.110-0.120 tok/ms, all or little, the MTP's 2.7 at 0.082-0.089
constexpr Text kJsonStart{2.70, 31.5, 4.10, 35.5, 0.75, 0.30};

// n rounds of `t`: the tokens and ms in all; `df_rounds` the rounds DFlash 2 drafted; `first_df` the first of them
struct Run {
    double tok = 0, ms = 0, mtp_tok = 0, mtp_ms = 0;
    int df_rounds = 0, first_df = -1, first_mtp = -1;
};
// (as the engine calls it: the round after this one gets its drafter before this one is observed, and every
// `skip`-th round is not measured - a lookup window, a graph capture)
struct Sim {
    DraftSwitch s;
    DraftSwitch::Drafter cur;
    int round = 0, skip = 0;
    explicit Sim(DraftSwitch::Drafter start = DraftSwitch::kMtp) : s(start), cur(s.next()) {}
};
Run run(Sim& sim, const Text& t, int n, unsigned& seed) {
    Run r;
    DraftSwitch& s = sim.s;
    for (int i = 0; i < n; ++i) {
        const DraftSwitch::Drafter d = sim.cur;
        sim.cur = s.next();
        const bool measured = sim.skip == 0 || ++sim.round % sim.skip != 0;
        seed = seed * 1103515245u + 12345u;
        const bool full = d == DraftSwitch::kMtp && (double) ((seed >> 16) % 1000) < t.mtp_full * 1000.0;
        // (a round's tokens: whole numbers whose mean is the measured one - the MTP's full rounds commit 3, its
        //  others 1 or 2 with the mean that leaves)
        const double u = ((seed >> 8) % 100) / 100.0;
        const double rest = (t.mtp_tok - 3.0 * t.mtp_full) / (1.0 - t.mtp_full);
        int tok = d == DraftSwitch::kMtp ? (full ? 3 : (int) (rest + u)) : (int) (t.df_tok + u);
        if (d == DraftSwitch::kDflash2 && t.df_full > 0.0) {
            seed = seed * 1103515245u + 12345u;
            const double low = (t.df_tok - 8.0 * t.df_full) / (1.0 - t.df_full);   // (the others' mean)
            tok = (double) ((seed >> 16) % 1000) < t.df_full * 1000.0 ? 8 : 1 + (int) (2.0 * (low - 1.0) * u + 0.5);
        }
        // (a round's time: +-15% around its mean - the laptop's rounds vary that much and more)
        seed = seed * 1103515245u + 12345u;
        const double jit = 0.85 + 0.30 * ((seed >> 16) % 1000) / 1000.0;
        const double ms = (d == DraftSwitch::kMtp ? t.mtp_ms : t.df_ms) * jit;
        s.observe(d, tok < 1 ? 1 : tok, measured ? ms : 0.0, full);
        r.tok += tok < 1 ? 1 : tok;
        r.ms += ms;
        if (d == DraftSwitch::kMtp) {
            r.mtp_tok += tok < 1 ? 1 : tok;
            r.mtp_ms += ms;
        }
        if (d == DraftSwitch::kDflash2) {
            ++r.df_rounds;
            if (r.first_df < 0) r.first_df = i;
        } else if (r.first_mtp < 0) {
            r.first_mtp = i;
        }
    }
    return r;
}
double best(const Text& t) {
    const double a = t.mtp_tok / t.mtp_ms, b = t.df_tok / t.df_ms;
    return a > b ? a : b;
}
}  // namespace

int main() {
    std::printf("draft_switch_test\n");
    unsigned seed = std::getenv("DS_SEED") ? (unsigned) std::atoi(std::getenv("DS_SEED")) : 7u;
    // (the laptop's JSON: DFlash 2 only ~20% ahead and its rounds all or little - within 8%)
    for (const auto& [name, t, want_df, within] :
         {std::tuple{"prose", kProse, false, 0.05}, std::tuple{"code", kCode, false, 0.05},
          std::tuple{"JSON", kJson, true, 0.05}, std::tuple{"laptop JSON", kJsonLaptop, true, 0.08}}) {
        Sim sim;
        DraftSwitch& s = sim.s;
        const Run r = run(sim, t, 400, seed);
        char what[96];
        std::snprintf(what, sizeof what, "%s: drafted by %s (DFlash 2 %d rounds of 400)", name,
                      want_df ? "DFlash 2" : "the MTP", r.df_rounds);
        check(want_df ? r.df_rounds > 300 : r.df_rounds < 60, what);
        std::snprintf(what, sizeof what, "%s: %.3f tok/ms, within %.0f%% of the best drafter's %.3f", name, r.tok / r.ms,
                      100.0 * within, best(t));
        check(r.tok / r.ms > (1.0 - within) * best(t), what);
        std::snprintf(what, sizeof what, "%s: %lld switches in 400 rounds", name, (long long) s.switches());
        check(s.switches() <= 3, what);
    }
    for (const int skip : {0, 5}) {
        Sim sim;
        sim.skip = skip;
        DraftSwitch& s = sim.s;
        if (skip) std::printf("  (every %dth round not measured)\n", skip);
        Run r = run(sim, kProse, 200, seed);
        r = run(sim, kJson, 200, seed);
        char what[96];
        std::snprintf(what, sizeof what, "prose -> JSON: DFlash 2 drafts %d rounds of the JSON's 200", r.df_rounds);
        check(s.best() == DraftSwitch::kDflash2 && r.df_rounds > 136, what);   // (switched within ~64 rounds)
        r = run(sim, kProse, 200, seed);
        std::snprintf(what, sizeof what, "JSON -> prose: the MTP again (%d DFlash 2 rounds of 200)", r.df_rounds);
        check(s.best() == DraftSwitch::kMtp && r.df_rounds < 40, what);
        check(s.switches() >= 2, "both switches counted");
    }
    {
        Sim sim;
        const Run r = run(sim, kProse, 1000, seed);
        const double alone = r.mtp_tok / r.mtp_ms;   // (the MTP's own rounds of this run)
        char what[96];
        std::snprintf(what, sizeof what, "prose: the probes (%d rounds of 1000) cost %.1f%% against the MTP alone",
                      r.df_rounds, 100.0 * (1.0 - r.tok / r.ms / alone));
        check(r.tok / r.ms > 0.98 * alone, what);
    }
    {   // (last: the checks above see the rounds they saw before this case was added)
        Sim sim;
        const Run r = run(sim, kJsonWords, 400, seed);
        char what[96];
        std::snprintf(what, sizeof what, "JSON in words: drafted by DFlash 2 (DFlash 2 %d rounds of 400)", r.df_rounds);
        check(r.df_rounds > 300, what);
        std::snprintf(what, sizeof what, "JSON in words: %.3f tok/ms, within 10%% of the best drafter's %.3f", r.tok / r.ms,
                      best(kJsonWords));
        check(r.tok / r.ms > 0.90 * best(kJsonWords), what);
        std::snprintf(what, sizeof what, "JSON in words: %lld switches in 400 rounds", (long long) sim.s.switches());
        check(sim.s.switches() <= 3, what);
    }
    {   // (an answer that is JSON from its first token: started on DFlash 2, its rounds short, its lead ~35%)
        Sim sim(DraftSwitch::kDflash2);
        const Run r = run(sim, kJsonStart, 400, seed);
        char what[96];
        std::snprintf(what, sizeof what, "JSON, started on DFlash 2: kept (MTP %d rounds of 400)", 400 - r.df_rounds);
        check(r.df_rounds > 340, what);
        // (all or little: 400 of its rounds commit +-5% around their mean)
        std::snprintf(what, sizeof what, "JSON, started on DFlash 2: %.3f tok/ms, within 8%% of %.3f", r.tok / r.ms,
                      best(kJsonStart));
        check(r.tok / r.ms > 0.92 * best(kJsonStart), what);
        std::snprintf(what, sizeof what, "JSON, started on DFlash 2: %lld switches", (long long) sim.s.switches());
        check(sim.s.switches() <= 2, what);
        // and the text turning to prose after it: the MTP again
        const Run p = run(sim, kProse, 200, seed);
        std::snprintf(what, sizeof what, "  ... then prose: the MTP again (%d DFlash 2 rounds of 200)", p.df_rounds);
        check(sim.s.best() == DraftSwitch::kMtp && p.df_rounds < 60, what);
    }
    std::printf(g_fail ? "draft_switch_test: %d FAILED\n" : "draft_switch_test: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
