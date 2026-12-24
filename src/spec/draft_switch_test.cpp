// src/spec/draft_switch_test.cpp - DraftSwitch: does each kind of text end up with its faster drafter?
//
// Rounds made up as the engine's are: every guess holds with the text's own chance until one fails, the MTP guesses 2 and
// DFlash 2 seven, and a round's time is what gives each drafter the speed of kTokS on such text (+-40%, as they swing), or
// that times a factor: another PC.  The next round's drafter is chosen before this one's time is known, as the engine does.
#include "strata/spec/draft_switch.hpp"

#include <cmath>
#include <cstdio>
#include <random>

using strata::spec::DraftSwitch;

namespace {
int g_fail = 0;
void check(bool ok, const char* what, double got) {
    std::printf("  %-70s %8.3f  %s\n", what, got, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

struct Pc {
    double speed[2] = {1.0, 1.0};   // against kTokS
};

struct Text {
    double p;   // a guess holds
    // the share of the guesses that hold as DraftSwitch counts them: those held against the rounds where one failed
    double held(int guesses) const {
        double h = 0.0, x = 1.0;
        for (int i = 0; i < guesses; ++i) h += x *= p;
        return h / (h + 1.0 - x);
    }
    static int guesses(int d) { return d == DraftSwitch::kMtp ? 2 : 7; }
    double tokens(int d) const {
        double h = 0.0, x = 1.0;
        for (int i = 0; i < guesses(d); ++i) h += x *= p;
        return h + 1.0;
    }
    double tok_s(int d, const Pc& pc) const {
        const double x = held(guesses(d)) * DraftSwitch::kSteps;
        const int i = std::min((int) x, DraftSwitch::kSteps - 1);
        return DraftSwitch::kTokS[d][i] * pc.speed[d];
    }
    int best(const Pc& pc) const { return tok_s(1, pc) >= tok_s(0, pc) ? 1 : 0; }
};

struct Answer {
    DraftSwitch s;
    DraftSwitch::Drafter cur;
    explicit Answer(DraftSwitch::Speeds& sp, double held = DraftSwitch::kHeld) : s(sp, held), cur(s.next()) {}
};

// `n` rounds of `t`: the speed over the better drafter's alone, and DFlash 2's share of the rounds
struct Run {
    double speed = 0.0, df = 0.0;
};
Run write(Answer& a, const Text& t, const Pc& pc, int n, std::mt19937& rng) {
    std::uniform_real_distribution<double> u(0.0, 1.0);
    double tokens = 0.0, ms = 0.0, df = 0.0;
    for (int i = 0; i < n; ++i) {
        const DraftSwitch::Drafter d = a.cur;
        a.cur = a.s.next();
        int held = 0;
        while (held < Text::guesses(d) && u(rng) < t.p) ++held;
        const double took = 1000.0 * t.tokens(d) / t.tok_s(d, pc) * (0.6 + 0.8 * u(rng));
        a.s.observe(d, held, held < Text::guesses(d), i % 9 == 0 ? 0.0 : took);
        tokens += held + 1;
        ms += took;
        df += d == DraftSwitch::kDflash2;
    }
    return {1000.0 * tokens / ms / t.tok_s(t.best(pc), pc), df / n};
}
}  // namespace

int main() {
    std::printf("draft_switch_test\n");
    std::mt19937 rng(7);
    const Text prose{0.45}, json{0.97};
    const Pc here;
    {   // each text by its own drafter, whatever the answer before it was; the loss over many short answers small
        DraftSwitch::Speeds sp;
        double df[2] = {0.0, 0.0}, speed[2] = {0.0, 0.0};
        const int n = 200;
        for (int i = 0; i < n; ++i)
            for (int k = 0; k < 2; ++k) {
                Answer a(sp);
                const Run r = write(a, k ? json : prose, here, 80, rng);
                df[k] += r.df / n;
                speed[k] += r.speed / n;
            }
        check(df[0] < 0.20, "prose: DFlash 2's share of 80 rounds", df[0]);
        check(df[1] > 0.90, "JSON: DFlash 2's share of 80 rounds", df[1]);
        check(speed[0] > 0.94, "prose: speed against the MTP alone", speed[0]);
        check(speed[1] > 0.96, "JSON: speed against DFlash 2 alone", speed[1]);
        check(std::abs(sp.factor(0) - 1.0) < 0.12 && std::abs(sp.factor(1) - 1.0) < 0.12, "the PC of the table: no correction",
              sp.factor(1) / sp.factor(0));
    }
    {   // an answer that changes text
        DraftSwitch::Speeds sp;
        Answer a(sp);
        write(a, prose, here, 150, rng);
        const Run r = write(a, json, here, 150, rng);
        check(r.df > 0.85, "prose, then JSON: DFlash 2's share of the JSON", r.df);
        const Run p = write(a, prose, here, 150, rng);
        check(p.df < 0.20, "... then prose: DFlash 2's share of it", p.df);
        check(a.s.switches() >= 2 && a.s.switches() < 40, "switches in 450 rounds", (double) a.s.switches());
    }
    for (const int slow : {0, 1}) {   // another PC: a drafter 40% slower than the table says is found out, and stays found out
        Pc pc;
        pc.speed[slow] = 0.6;
        DraftSwitch::Speeds sp;
        const Text& t = slow ? json : prose;
        double speed = 0.0;
        for (int i = 0; i < 40; ++i) {
            Answer a(sp);
            const Run r = write(a, t, pc, 80, rng);
            if (i >= 20) speed += r.speed / 20;
        }
        check(speed > 0.90, slow ? "DFlash 2 at 60%, JSON: speed against the better" : "the MTP at 60%, prose: speed against the better",
              speed);
    }
    {   // an answer that is JSON from its first token starts on DFlash 2
        DraftSwitch::Speeds sp;
        const Answer a(sp, DraftSwitch::kHeldJson);
        check(a.cur == DraftSwitch::kDflash2, "JSON from the first token: DFlash 2 drafts first", a.s.held());
    }
    std::printf(g_fail ? "draft_switch_test: %d FAILED\n" : "draft_switch_test: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
