// src/spec/rate_switch_replay.cpp - RateSwitch (and the previous DraftSwitch) replayed on rounds measured with each
// drafter alone.
//
//     rate_switch_replay <trace dir>
//
// The trace dir is tools/draft_modes_warm.py --trace's: `<arm>-<cycle>-<prompt>.txt`, each line of a round
// "ST d=<mtp|df> tok=<n> ms=<t> full=<0|1> T=<window> m=<measured>" (MANTISSA_SWITCH_TRACE).  For every prompt and
// cycle with both a DFlash 2 alone (`df`) and an MTP alone (`mtp3p`) trace, each policy drafts the answer again: each
// round it picks, the picked drafter's own round at that point of the answer (the one that began last at or before
// it) gives the tokens and the time.  RateSwitch's shadow on a DFlash 2 round is the MTP's round at that point, its
// time the MTP's measured one (in the engine, an estimate).  Greedy answers are the same text whichever drafter
// drafts; sampled ones (bprose) differ, and the replay is an estimate there.
//
// Spliced answers test a text that changes kind: the same cycle's traces of two prompts, one after the other
// (prose then JSON, JSON then prose, chat then code), and code and prose alternating every 128 tokens.  Printed: tokens
// a millisecond of rounds for each policy and each drafter alone, and the policy against the better drafter alone;
// on spliced answers the better drafter is the better one on each piece (what a perfect choice per piece reaches).
// The choice alone, without what keeping both drafters costs.
#include "strata/spec/draft_switch.hpp"
#include "strata/spec/rate_switch.hpp"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <vector>

using strata::spec::DraftSwitch;
using strata::spec::RateSwitch;
namespace fs = std::filesystem;

namespace {
struct Round {
    int64_t start = 0;   // the answer's token it began at
    int tok = 0;
    double ms = 0.0;
    bool full = false, measured = false;
};
struct Trace {
    std::vector<Round> r;
    int64_t tokens = 0;
    double rate() const {
        double t = 0, m = 0;
        for (const Round& x : r)
            if (x.measured) t += x.tok, m += x.ms;
        return m > 0 ? t / m : 0.0;
    }
};

bool read_trace(const fs::path& p, Trace& t) {
    std::ifstream f(p);
    if (!f) return false;
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("ST d=", 0) != 0) continue;
        Round x;
        char d[8] = {0};
        int full = 0, T = 0, m = 0;
        if (std::sscanf(line.c_str(), "ST d=%7s tok=%d ms=%lf full=%d T=%d m=%d", d, &x.tok, &x.ms, &full, &T, &m) != 6)
            continue;
        x.full = full != 0;
        x.measured = m != 0 && x.ms > 0;
        x.start = t.tokens;
        t.tokens += x.tok;
        t.r.push_back(x);
    }
    return !t.r.empty();
}

// the rounds of `t` that began in [a, b), their starts moved to `at`
void append(Trace& out, const Trace& t, int64_t a, int64_t b) {
    for (const Round& x : t.r) {
        if (x.start < a || x.start >= b) continue;
        Round y = x;
        y.start = out.tokens;
        out.tokens += y.tok;
        out.r.push_back(y);
    }
}

const Round& at(const Trace& t, int64_t pos) {
    auto it = std::upper_bound(t.r.begin(), t.r.end(), pos, [](int64_t v, const Round& x) { return v < x.start; });
    return it == t.r.begin() ? t.r.front() : *(it - 1);
}

struct Result {
    double tok = 0, ms = 0;
    int64_t df_rounds = 0, rounds = 0, switches = 0, early = 0;
    double rate() const { return ms > 0 ? tok / ms : 0.0; }
};

template <class Policy, class Pick, class Obs, class Shadow>
Result replay(const Trace& mtp, const Trace& df, Policy& s, Pick pick, Obs obs, Shadow shadow) {
    Result res;
    bool cur_df = pick(s);
    const int64_t end = std::min(mtp.tokens, df.tokens);
    int64_t pos = 0;
    while (pos < end) {
        const bool d = cur_df;
        cur_df = pick(s);   // (as the engine: the next round's drafter chosen before this one's time is known)
        const Round& x = at(d ? df : mtp, pos);
        obs(s, d, x.tok, x.measured ? x.ms : 0.0, x.full);
        if (d) {
            const Round& y = at(mtp, pos);   // the MTP's shadow from here
            if (y.measured) shadow(s, y.tok, y.ms);
        }
        pos += x.tok;
        ++res.rounds;
        if (d) ++res.df_rounds;
        if (x.measured) res.tok += x.tok, res.ms += x.ms;
    }
    return res;
}

Result run_rate(const Trace& mtp, const Trace& df) {
    RateSwitch s;
    Result r = replay(
        mtp, df, s, [](RateSwitch& s) { return s.next() == RateSwitch::kDflash2; },
        [](RateSwitch& s, bool d, int tok, double ms, bool) { s.observe(d ? RateSwitch::kDflash2 : RateSwitch::kMtp, tok, ms); },
        [](RateSwitch& s, int tok, double ms) { s.observe_shadow(tok, ms); });
    r.switches = s.switches();
    r.early = s.early_exits();
    return r;
}

Result run_old(const Trace& mtp, const Trace& df) {
    DraftSwitch s;
    Result r = replay(
        mtp, df, s, [](DraftSwitch& s) { return s.next() == DraftSwitch::kDflash2; },
        [](DraftSwitch& s, bool d, int tok, double ms, bool full) {
            s.observe(d ? DraftSwitch::kDflash2 : DraftSwitch::kMtp, tok, ms, full);
        },
        [](DraftSwitch&, int, double) {});
    r.switches = s.switches();
    return r;
}

// the better drafter on each piece: its rounds' tokens and time over the piece, summed
struct Piece {
    const Trace *mtp, *df;
    int64_t a, b;
};
double best_by_piece(const std::vector<Piece>& pieces) {
    double tok = 0, ms = 0;
    for (const Piece& p : pieces) {
        double t[2] = {0, 0}, m[2] = {0, 0};
        const Trace* tr[2] = {p.mtp, p.df};
        for (int k = 0; k < 2; ++k)
            for (const Round& x : tr[k]->r)
                if (x.start >= p.a && x.start < p.b && x.measured) t[k] += x.tok, m[k] += x.ms;
        const int w = t[0] / std::max(m[0], 1e-9) > t[1] / std::max(m[1], 1e-9) ? 0 : 1;
        tok += t[w];
        ms += m[w];
    }
    return ms > 0 ? tok / ms : 0.0;
}

struct Totals {
    double rate_sum = 0, old_sum = 0, worst = 9, old_worst = 9;
    int n = 0;
};

void line(const char* name, const char* cyc, const Trace& mtp, const Trace& df, double best, Totals& tot) {
    const Result r = run_rate(mtp, df), o = run_old(mtp, df);
    const double m = mtp.rate(), d = df.rate();
    if (best <= 0) best = std::max(m, d);
    std::printf("%-16s %-2s %7.3f %7.3f %7.3f %7.3f %7.3f | %6.3f %6.3f | %4lld/%-4lld %2lld sw %2lld early\n", name, cyc,
                r.rate(), o.rate(), m, d, best, r.rate() / best, o.rate() / best, (long long) r.df_rounds,
                (long long) r.rounds, (long long) r.switches, (long long) r.early);
    tot.rate_sum += r.rate() / best;
    tot.old_sum += o.rate() / best;
    tot.worst = std::min(tot.worst, r.rate() / best);
    tot.old_worst = std::min(tot.old_worst, o.rate() / best);
    ++tot.n;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: rate_switch_replay <trace dir>\n");
        return 2;
    }
    std::map<std::string, std::map<std::string, std::map<std::string, Trace>>> by;   // cycle -> prompt -> arm
    for (const auto& e : fs::directory_iterator(argv[1])) {
        const std::string n = e.path().stem().string();
        const size_t a = n.find('-'), b = a == std::string::npos ? a : n.find('-', a + 1);
        if (b == std::string::npos) continue;
        const std::string arm = n.substr(0, a), cyc = n.substr(a + 1, b - a - 1), prompt = n.substr(b + 1);
        if (arm != "df" && arm != "mtp3p") continue;
        Trace t;
        if (read_trace(e.path(), t)) by[cyc][prompt][arm] = t;
    }
    std::printf("%-16s %-2s %7s %7s %7s %7s %7s | %6s %6s | %s\n", "answer", "c", "rate", "old", "mtp", "df", "best",
                "rate/b", "old/b", "rate's DFlash 2 rounds/rounds, switches, early exits");
    Totals single, spliced;
    for (auto& [cyc, prompts] : by) {
        for (auto& [prompt, arms] : prompts)
            if (arms.count("df") && arms.count("mtp3p")) line(prompt.c_str(), cyc.c_str(), arms["mtp3p"], arms["df"], 0, single);
        auto has = [&](const std::string& p) { return prompts.count(p) && prompts[p].count("df") && prompts[p].count("mtp3p"); };
        // two prompts one after the other
        const std::pair<const char*, const char*> pairs[] = {{"bprose", "bstruct"}, {"bstruct", "bprose"}, {"chat", "code"},
                                                             {"code", "chat"},      {"chat", "math"},     {"bconv", "bstruct"}};
        for (const auto& [p1, p2] : pairs) {
            if (!has(p1) || !has(p2)) continue;
            Trace m, d;
            const int64_t e1 = std::min(prompts[p1]["mtp3p"].tokens, prompts[p1]["df"].tokens);
            const int64_t e2 = std::min(prompts[p2]["mtp3p"].tokens, prompts[p2]["df"].tokens);
            append(m, prompts[p1]["mtp3p"], 0, e1);
            append(d, prompts[p1]["df"], 0, e1);
            append(m, prompts[p2]["mtp3p"], 0, e2);
            append(d, prompts[p2]["df"], 0, e2);
            const double best = best_by_piece({{&prompts[p1]["mtp3p"], &prompts[p1]["df"], 0, e1},
                                               {&prompts[p2]["mtp3p"], &prompts[p2]["df"], 0, e2}});
            const std::string name = std::string(p1) + ">" + p2;
            line(name.c_str(), cyc.c_str(), m, d, best, spliced);
        }
        // code and prose alternating every 128 tokens (as far as the shorter goes)
        if (has("code") && has("bprose")) {
            Trace m, d;
            std::vector<Piece> pieces;
            const char* seq[] = {"code", "bprose"};
            const int64_t endc = std::min(prompts["code"]["mtp3p"].tokens, prompts["code"]["df"].tokens);
            const int64_t endp = std::min(prompts["bprose"]["mtp3p"].tokens, prompts["bprose"]["df"].tokens);
            for (int64_t a = 0; a + 128 <= std::min(endc, endp); a += 128)
                for (const char* p : seq) {
                    append(m, prompts[p]["mtp3p"], a, a + 128);
                    append(d, prompts[p]["df"], a, a + 128);
                    pieces.push_back({&prompts[p]["mtp3p"], &prompts[p]["df"], a, a + 128});
                }
            line("code/prose x128", cyc.c_str(), m, d, best_by_piece(pieces), spliced);
        }
    }
    auto sum = [](const char* what, const Totals& t) {
        if (t.n)
            std::printf("%s: %d answers, against the best: RateSwitch mean %.3f worst %.3f, DraftSwitch mean %.3f worst %.3f\n",
                        what, t.n, t.rate_sum / t.n, t.worst, t.old_sum / t.n, t.old_worst);
    };
    sum("single prompts", single);
    sum("spliced", spliced);
    return 0;
}
