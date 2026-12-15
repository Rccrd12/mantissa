// src/spec/accept_replay.cpp - candidate rules for Drafting Auto without the MTP's shadow, replayed on rounds measured
// with each drafter alone (as rate_switch_replay, whose trace reading and splicing this reuses), with the switch costs
// measured on the laptop (2026-12-11) charged to every policy alike:
//   a DFlash 2 round k rounds after a switch: k <= 5 +9%, k <= 19 +4%, then +1%; an MTP round: k <= 5 +7%, then +4%
//   (both drafters loaded: these are against each drafter alone, so the best drafter alone is never charged).
//
//   ideal  RateSwitch with the MTP's true round at each point as its shadow (no engine can have it: the ceiling)
//   old    DraftSwitch, the previous policy
//   A      each drafter's own tokens a round (AcceptSwitch, accept_switch.hpp): DFlash 2 left when below kOut, the MTP
//          left when above kBack (z = 2 over its rounds since the switch, at most 64), 16 rounds at least between
//          switches; ACCEPT_OUT, ACCEPT_BACK, ACCEPT_Z and ACCEPT_STAY override them for a sweep
//   B      RateSwitch with an estimated shadow on DFlash 2's rounds: min(its tokens, 3) at the MTP's round time / c,
//          c and the time learned from the other prompts of the cycle (loo: their mean; adv: the MTP's fastest time and
//          its largest c among them, the worst case)
//
//     accept_replay <trace dir>
#include "strata/spec/accept_switch.hpp"
#include "strata/spec/draft_switch.hpp"
#include "strata/spec/rate_switch.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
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
    double per_round() const {
        double t = 0, n = 0;
        for (const Round& x : r)
            if (x.measured) t += x.tok, ++n;
        return n > 0 ? t / n : 0.0;
    }
    double ms_round() const {
        double m = 0, n = 0;
        for (const Round& x : r)
            if (x.measured) m += x.ms, ++n;
        return n > 0 ? m / n : 0.0;
    }
    double capped(int cap) const {   // tokens a round, each round's counted up to `cap`
        double t = 0, n = 0;
        for (const Round& x : r)
            if (x.measured) t += std::min(x.tok, cap), ++n;
        return n > 0 ? t / n : 0.0;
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

// the switch costs measured on the laptop, against each drafter alone (k: the round's place since the last switch)
double cost(bool df, int64_t k, bool switched) {
    if (df) return !switched ? 1.01 : k <= 5 ? 1.09 : k <= 19 ? 1.04 : 1.01;
    return !switched ? 1.04 : k <= 5 ? 1.07 : 1.04;
}

struct Result {
    double tok = 0, ms = 0, worst = 0;   // worst: the slowest 128-token stretch, tokens a millisecond
    int64_t df_rounds = 0, rounds = 0, switches = 0;
    double rate() const { return ms > 0 ? tok / ms : 0.0; }
};

// candidate A: each drafter's own tokens a round decide
class AcceptSwitch {   // (the engine's strata::spec::AcceptSwitch, its constants overridable for a sweep)
public:
    // (ACCEPT_OUT, ACCEPT_BACK, ACCEPT_Z, ACCEPT_STAY: a sensitivity check, not a fit)
    static double env(const char* n, double d) { const char* v = std::getenv(n); return v ? std::atof(v) : d; }
    using E = strata::spec::AcceptSwitch;
    const double kOut = env("ACCEPT_OUT", E::kOut), kBack = env("ACCEPT_BACK", E::kBack), kZ = env("ACCEPT_Z", E::kZ);
    const int kWin = E::kWin, kStay = (int) env("ACCEPT_STAY", E::kStay), kMin = E::kMin;
    bool df() const { return df_; }
    void observe(bool d, int tok) {
        if (d != df_) return;   // (a round of the other drafter, chosen before the switch: not this one's evidence)
        w_.push_back(tok);
        if ((int) w_.size() > kWin) w_.erase(w_.begin());
        ++since_;
        if (since_ < kStay || (int) w_.size() < kMin) return;
        double s = 0, s2 = 0;
        for (int t : w_) s += t, s2 += (double) t * t;
        const double n = (double) w_.size(), mean = s / n, var = std::max(1e-6, s2 / n - mean * mean);
        const double se = std::sqrt(var / n);
        if ((df_ && mean + kZ * se < kOut) || (!df_ && mean - kZ * se > kBack)) {
            df_ = !df_;
            w_.clear();
            since_ = 0;
            ++switches_;
        }
    }
    int64_t switches() const { return switches_; }
private:
    bool df_ = true;
    std::vector<int> w_;
    int since_ = 0;
    int64_t switches_ = 0;
};

// one answer drafted again: `pick` the next round's drafter, `obs` its round, `shadow` on DFlash 2's rounds
template <class Pick, class Obs, class Shadow>
Result replay(const Trace& mtp, const Trace& df, Pick pick, Obs obs, Shadow shadow) {
    Result res;
    bool cur = pick();
    const int64_t end = std::min(mtp.tokens, df.tokens);
    int64_t pos = 0, k = 0;
    bool switched = false, last = cur;
    std::vector<std::pair<int, double>> seq;
    while (pos < end) {
        const bool d = cur;
        if (d != last) switched = true, k = 0, ++res.switches;
        last = d;
        ++k;
        cur = pick();
        const Round& x = at(d ? df : mtp, pos);
        const double ms = x.measured ? x.ms * cost(d, k, switched) : 0.0;
        obs(d, x.tok, ms, x.full);
        if (d) shadow(x, at(mtp, pos));
        pos += x.tok;
        ++res.rounds;
        if (d) ++res.df_rounds;
        if (x.measured) res.tok += x.tok, res.ms += ms, seq.push_back({x.tok, ms});
    }
    double t = 0, m = 0;
    size_t i = 0;
    for (size_t j = 0; j < seq.size(); ++j) {
        t += seq[j].first, m += seq[j].second;
        while (t - seq[i].first >= 128) t -= seq[i].first, m -= seq[i].second, ++i;
        if (t >= 128 && m > 0) res.worst = res.worst == 0 ? t / m : std::min(res.worst, t / m);
    }
    return res;
}

// a drafter alone, charged nothing: the reference (its slowest stretch too)
Result alone(const Trace& t) {
    Result res;
    std::vector<std::pair<int, double>> seq;
    for (const Round& x : t.r)
        if (x.measured) res.tok += x.tok, res.ms += x.ms, seq.push_back({x.tok, x.ms});
    double a = 0, m = 0;
    size_t i = 0;
    for (size_t j = 0; j < seq.size(); ++j) {
        a += seq[j].first, m += seq[j].second;
        while (a - seq[i].first >= 128) a -= seq[i].first, m -= seq[i].second, ++i;
        if (a >= 128 && m > 0) res.worst = res.worst == 0 ? a / m : std::min(res.worst, a / m);
    }
    return res;
}

Result run_ideal(const Trace& mtp, const Trace& df) {
    RateSwitch s;
    return replay(
        mtp, df, [&] { return s.next() == RateSwitch::kDflash2; },
        [&](bool d, int tok, double ms, bool) { s.observe(d ? RateSwitch::kDflash2 : RateSwitch::kMtp, tok, ms); },
        [&](const Round&, const Round& y) { if (y.measured) s.observe_shadow(y.tok, y.ms); });
}

Result run_old(const Trace& mtp, const Trace& df) {
    DraftSwitch s;
    return replay(
        mtp, df, [&] { return s.next() == DraftSwitch::kDflash2; },
        [&](bool d, int tok, double ms, bool full) { s.observe(d ? DraftSwitch::kDflash2 : DraftSwitch::kMtp, tok, ms, full); },
        [](const Round&, const Round&) {});
}

Result run_a(const Trace& mtp, const Trace& df) {
    AcceptSwitch s;
    return replay(
        mtp, df, [&] { return s.df(); }, [&](bool d, int tok, double, bool) { s.observe(d, tok); },
        [](const Round&, const Round&) {});
}

// B: the shadow estimated from DFlash 2's own round - min(tokens, 3) - at the MTP's learned round time over c
Result run_b(const Trace& mtp, const Trace& df, double c, double mtp_ms) {
    RateSwitch s;
    return replay(
        mtp, df, [&] { return s.next() == RateSwitch::kDflash2; },
        [&](bool d, int tok, double ms, bool) { s.observe(d ? RateSwitch::kDflash2 : RateSwitch::kMtp, tok, ms); },
        [&](const Round& x, const Round&) { if (x.measured) s.observe_shadow(std::min(x.tok, 3), mtp_ms * 1.04 / c); });
}

struct Learned {
    double c = 1.0, ms = 0.0;
};
struct Totals {
    double sum[5] = {}, worst[5] = {9, 9, 9, 9, 9}, sworst[5] = {9, 9, 9, 9, 9};
    int n = 0;
};
const char* kNames[5] = {"ideal", "old", "A", "B-loo", "B-adv"};

void line(const char* name, const char* cyc, const Trace& mtp, const Trace& df, double best, double best_w,
          const Learned& loo, const Learned& adv, Totals& tot) {
    const Result r[5] = {run_ideal(mtp, df), run_old(mtp, df), run_a(mtp, df), run_b(mtp, df, loo.c, loo.ms),
                         run_b(mtp, df, adv.c, adv.ms)};
    const Result m = alone(mtp), d = alone(df);
    if (best <= 0) best = std::max(m.rate(), d.rate());
    if (best_w <= 0) best_w = m.rate() >= d.rate() ? m.worst : d.worst;
    std::printf("%-16s %-2s best %.3f |", name, cyc, best);
    for (int i = 0; i < 5; ++i) {
        std::printf(" %5.3f %5.3f %2lldsw |", r[i].rate() / best, best_w > 0 ? r[i].worst / best_w : 0.0,
                    (long long) r[i].switches);
        tot.sum[i] += r[i].rate() / best;
        tot.worst[i] = std::min(tot.worst[i], r[i].rate() / best);
        if (best_w > 0) tot.sworst[i] = std::min(tot.sworst[i], r[i].worst / best_w);
    }
    std::printf(" mtp %.3f df %.3f\n", m.rate() / best, d.rate() / best);
    ++tot.n;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: accept_replay <trace dir>\n");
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
    std::printf("each policy: rate/best, slowest-128-token-stretch/best's, switches\n%-16s %-2s %10s |", "answer", "c", "");
    for (const char* n : kNames) std::printf(" %-15s|", n);
    std::printf("\n");
    Totals single, spliced;
    for (auto& [cyc, prompts] : by) {
        auto has = [&](const std::string& p) { return prompts.count(p) && prompts[p].count("df") && prompts[p].count("mtp3p"); };
        // what B learns for each prompt: from the others of the cycle (c = the MTP's tokens a round over DFlash 2's
        // capped at 3; its round time)
        std::map<std::string, Learned> own;
        for (auto& [p, arms] : prompts)
            if (has(p)) own[p] = {arms["mtp3p"].per_round() / std::max(1e-9, arms["df"].capped(3)), arms["mtp3p"].ms_round()};
        auto learn = [&](const std::vector<std::string>& exclude, bool adv) {
            Learned l{0, 0};
            int n = 0;
            double cmax = 0, msmin = 1e9;
            for (auto& [p, o] : own) {
                if (std::find(exclude.begin(), exclude.end(), p) != exclude.end()) continue;
                l.c += o.c, l.ms += o.ms, ++n;
                cmax = std::max(cmax, o.c), msmin = std::min(msmin, o.ms);
            }
            if (n == 0) return Learned{1.0, 25.0};
            return adv ? Learned{cmax, msmin} : Learned{l.c / n, l.ms / n};
        };
        for (auto& [prompt, arms] : prompts)
            if (has(prompt))
                line(prompt.c_str(), cyc.c_str(), arms["mtp3p"], arms["df"], 0, 0, learn({prompt}, false),
                     learn({prompt}, true), single);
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
            // the best on each piece, and its slowest stretch: the faster drafter's on each piece, the slower of the two
            double tok = 0, ms = 0, bw = 0;
            for (const char* pp : {p1, p2}) {
                const Result a = alone(prompts[pp]["mtp3p"]), b = alone(prompts[pp]["df"]);
                const Result& w = a.rate() > b.rate() ? a : b;
                tok += w.tok, ms += w.ms;
                bw = bw == 0 ? w.worst : std::min(bw, w.worst);
            }
            const std::string name = std::string(p1) + ">" + p2;
            line(name.c_str(), cyc.c_str(), m, d, ms > 0 ? tok / ms : 0, bw, learn({p1, p2}, false), learn({p1, p2}, true),
                 spliced);
        }
    }
    auto sum = [](const char* what, const Totals& t) {
        if (!t.n) return;
        std::printf("%s, %d answers, against the best:\n", what, t.n);
        for (int i = 0; i < 5; ++i)
            std::printf("  %-6s worst %.3f  mean %.3f  slowest stretch's worst %.3f\n", kNames[i], t.worst[i], t.sum[i] / t.n,
                        t.sworst[i]);
    };
    sum("single prompts", single);
    sum("spliced", spliced);
    return 0;
}
