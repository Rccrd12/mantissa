// src/spec/draft_policy_test.cpp - DraftPolicy: when does a lookup window beat the MTP's?
//
// Simulated rounds with the costs measured on the RTX 5070 (window-cost: ~10 ms more per token) check that
//   1. with no lookup proposal the MTP window is kept;
//   2. lookup drafts that are mostly rejected stop being taken (their bucket's rate falls);
//   3. lookup drafts that are always accepted are taken, and the window grows with them;
//   4. match-length buckets learn separately (short matches failing does not stop long ones);
//   5. the policy never proposes a window beyond its cap;
//   6. a copy goes on at the full window after a slow round, and comes back to it after a slow stretch.
#include "strata/spec/draft_policy.hpp"

#include <cstdio>

using strata::spec::DraftPolicy;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-66s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}
double cost(int t) { return 19.0 + 10.5 * (t - 1); }   // ms per round, measured shape
}  // namespace

int main() {
    std::printf("draft_policy_test\n");
    {
        DraftPolicy p(6);
        for (int i = 0; i < 50; ++i) p.observe(false, 4, 2, 0, cost(4));   // MTP windows of 4: 3 tokens each
        const DraftPolicy::Pick k = p.choose(4, 0, 0);
        check(!k.lookup && k.t == 4, "no proposal: the MTP window");
    }
    {
        DraftPolicy p(6);
        for (int i = 0; i < 50; ++i) p.observe(false, 4, 2, 0, cost(4));
        for (int t = 2; t <= 6; ++t) p.observe(false, t, 0, 0, cost(t));
        for (int i = 0; i < 40; ++i) p.observe(true, 6, 0, 4, cost(6));      // short matches, all rejected
        check(p.lookup_rate(4) < 0.15, "rejected short-match drafts: their rate falls below 0.15");
        check(!p.choose(4, 5, 4).lookup, "rejected short-match drafts: no longer taken");
        for (int i = 0; i < 40; ++i) p.observe(true, 6, 5, 30, cost(6));     // long matches, all accepted
        check(p.lookup_rate(30) > 0.9, "accepted long-match drafts: their rate rises above 0.9");
        const DraftPolicy::Pick k = p.choose(4, 5, 30);
        check(k.lookup && k.t == 6, "accepted long matches: the full lookup window is taken");
        check(!p.choose(4, 5, 4).lookup, "buckets are separate: short matches still not taken");
        check(p.choose(4, 20, 30).t <= 6, "never beyond the window cap");
    }
    {
        DraftPolicy p(8);
        for (int i = 0; i < 50; ++i) p.observe(false, 3, 2, 0, cost(3));      // a very good MTP: 3 of 3 tokens
        for (int t = 2; t <= 8; ++t) p.observe(false, t, t - 1, 0, cost(t));
        for (int i = 0; i < 40; ++i) p.observe(true, 4, 2, 8, cost(4));       // lookup at q ~ 0.67
        check(!p.choose(3, 7, 8).lookup, "a mediocre lookup does not replace a strong MTP window");
    }
    {
        DraftPolicy p(6);
        for (int i = 0; i < 50; ++i) p.observe(false, 4, 3, 0, cost(4));      // a near-perfect MTP, only size 4 seen
        const DraftPolicy::Pick k = p.choose(4, 5, 40);
        check(k.lookup && k.t == 6, "an unmeasured size is probed for a confident lookup");
        // it turns out very expensive (the first of them, over twice the guess, counts as a stall: a fourth is needed)
        for (int i = 0; i < 4; ++i) p.observe(true, 6, 5, 40, 3.0 * cost(6));
        check(!p.choose(4, 5, 40).lookup, "after the probes, the measured cost decides");
    }
    {
        DraftPolicy p(16);
        for (int i = 0; i < 50; ++i) p.observe(false, 4, 2, 0, cost(4));      // the drafter: 3 tokens a round
        for (int t = 2; t <= 16; ++t) p.observe(false, t, 1, 0, cost(t));
        check(!p.trust(4, 15, 40), "trust: not from the prior alone (no lookup window measured)");
        for (int i = 0; i < 8; ++i) p.observe(true, 16, 15, 40, cost(16));   // long matches, all held
        check(p.trust(4, 15, 40), "trust: measured long matches that hold are verified alone");
        check(!p.trust(4, 15, 8), "trust: never for a match under kTrustMatch");
        check(!p.trust(4, 1, 40), "trust: never for a one-token proposal");
        for (int i = 0; i < 30; ++i) p.observe(true, 16, 2, 40, cost(16));   // then they stop holding
        check(!p.trust(4, 15, 40), "trust: withdrawn once its drafts stop holding");
    }
    {
        // a file written again with the MTP's drafts: every copy holds, 34.6 ms for 8 rows and 3 less a row (the laptop)
        const auto ms = [](int t) { return 34.6 - 3.0 * (8 - t); };
        DraftPolicy p(8);
        for (int i = 0; i < 60; ++i) p.observe(false, 2 + i % 3, 1, 0, ms(2 + i % 3));   // an answer before it
        const auto copy = [&](int n, double slow) {   // n rounds of copies (8 rows take `slow` when > 0): how many at 8
            int full = 0;
            for (int i = 0; i < n; ++i) {
                const DraftPolicy::Pick k = p.choose(2, 7, 40);
                if (k.lookup && k.t == 8) ++full;
                p.observe(k.lookup, k.t, k.t - 1, 40, slow > 0 && k.t == 8 ? slow : ms(k.t));
            }
            return full;
        };
        check(copy(40, 0) == 40, "copies: the full window from the first round");
        p.observe(true, 7, 6, 40, ms(7));                                    // (narrower copies are known too)
        p.observe(true, 6, 5, 40, ms(6));
        copy(1, 365.0);
        check(copy(40, 0) == 40, "copies: one slow round leaves them at the full window");
        copy(12, 120.0);
        check(p.choose(2, 7, 40).t < 8, "copies: a slow stretch makes them narrower");
        copy(40, 0);
        check(copy(40, 0) >= 39, "copies: the full window again once it is quick again");
    }
    {
        DraftPolicy p(8);
        for (int i = 0; i < 20; ++i) p.observe(true, 6, 5, 40, 28.6);
        p.observe(true, 8, 7, 40, 283.0, true);
        for (int i = 0; i < 3; ++i) p.observe(true, 8, 7, 40, 34.6);
        check(p.cost_ms(8) < 35.0, "a round that captured its graph is not a cost");
    }
    std::printf(g_fail ? "FAIL\n" : "PASS\n");
    return g_fail ? 1 : 0;
}
