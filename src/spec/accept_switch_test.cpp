// src/spec/accept_switch_test.cpp - AcceptSwitch on synthetic rounds drawn like the laptop's (20 seeds).
#include "strata/spec/accept_switch.hpp"

#include <algorithm>
#include <cstdio>
#include <vector>
#include <random>

using strata::spec::AcceptSwitch;

namespace {
int fails = 0;
void check(bool ok, const char* what, int seed) {
    if (!ok) {
        std::printf("FAIL %s (seed %d)\n", what, seed);
        ++fails;
    }
}
// a round's committed tokens: 1 + its drafts accepted in order, each with the same chance q, at most `cap` - 1 drafts
// (DFlash 2's block of 8, the MTP's 2); q set so the mean is the one asked
double mean_of(double q, int drafts) {
    double e = 1.0, p = 1.0;
    for (int k = 0; k < drafts; ++k) e += (p *= q);
    return e;
}
int draw(std::mt19937& g, double mean, int cap) {
    double lo = 0.0, hi = 1.0;
    for (int i = 0; i < 40; ++i) (mean_of((lo + hi) / 2, cap - 1) < mean ? lo : hi) = (lo + hi) / 2;
    std::bernoulli_distribution acc(lo);
    int t = 1;
    while (t < cap && acc(g)) ++t;
    return t;
}
// rounds until a switch, drafting `n` rounds of each drafter's text at its own means
struct Text { double df, mtp; };
int run(std::mt19937& g, AcceptSwitch& s, Text t, int n, int* switches_at = nullptr) {
    const int64_t s0 = s.switches();
    int first = -1;
    for (int i = 0; i < n; ++i) {
        const bool d = s.dflash2();
        s.observe(d, draw(g, d ? t.df : t.mtp, d ? 9 : 3));
        if (first < 0 && s.switches() > s0) first = i;
    }
    if (switches_at) *switches_at = (int) (s.switches() - s0);
    return first;
}
}  // namespace

int main() {
    // (the means of trace-1's rounds on the laptop: DFlash 2 alone, the MTP alone)
    const Text code{4.4, 2.7}, math{4.6, 2.7}, json{7.5, 2.8}, chat{1.75, 1.95}, prose{1.9, 1.85};
    // (on trace-1's real rounds the rule hands over on chat at round 16-18 and on prose at 73-127, of ~620)
    int many[2] = {0, 0};   // seeds with more than 3 switches: chat, prose
    std::vector<int> handover[2];   // the round it hands over at: chat, prose
    for (int seed = 1; seed <= 20; ++seed) {
        std::mt19937 g(seed);
        for (Text t : {code, math, json}) {   // DFlash 2's texts: never left
            AcceptSwitch s;
            int sw = 0;
            run(g, s, t, 400, &sw);
            check(sw == 0 && s.dflash2(), "stays on DFlash 2 on code, math and JSON", seed);
        }
        for (int k = 0; k < 2; ++k) {   // the MTP's: handed over, and kept
            AcceptSwitch s;
            int sw = 0;
            const int at = run(g, s, k == 0 ? chat : prose, 600, &sw);
            check(!s.dflash2() && at >= 0, "hands over to the MTP on chat and prose", seed);
            handover[k].push_back(at < 0 ? 9999 : at + 1);
            // (the MTP's own tokens a round on chat, 1.95, sit near kBack: a false return to DFlash 2 now and then, its
            //  cost ~16 rounds there; counted over the seeds below, not failed on one)
            if (sw > 3) ++many[k];
        }
        {   // the text changes: chat, then code - back to DFlash 2 within 48 rounds of code
            AcceptSwitch s;
            run(g, s, chat, 200);
            const int at = run(g, s, code, 200);
            check(s.dflash2() && at >= 0 && at < 48, "back to DFlash 2 within 48 rounds after chat turns to code", seed);
        }
    }
    // how fast it hands over: reported, guarded loosely (on trace-1's real rounds: chat 16-18, prose 73-127; here the
    // rounds vary more than the real ones)
    for (int k = 0; k < 2; ++k) {
        std::sort(handover[k].begin(), handover[k].end());
        std::printf("hands over on %s: median round %d, 90th percentile %d\n", k == 0 ? "chat" : "prose", handover[k][10],
                    handover[k][17]);
    }
    check(handover[0][17] < 64 && handover[1][17] < 150, "hands over by round 64 on chat, 150 on prose (90th percentile)", 0);
    std::printf("more than 3 switches in 600 rounds: chat %d of 20 seeds, prose %d of 20\n", many[0], many[1]);
    check(many[0] <= 3 && many[1] <= 1, "at most 3 switches in 600 rounds: chat in 17 seeds of 20, prose in 19", 0);
    if (fails) return 1;
    std::printf("accept_switch_test: all passed\n");
    return 0;
}
