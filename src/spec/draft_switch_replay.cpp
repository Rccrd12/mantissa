// src/spec/draft_switch_replay.cpp - DraftSwitch replayed on rounds measured with each drafter alone.
//
//     draft_switch_replay <trace dir> [prompt ...]
//
// The trace dir is tools/draft_modes_warm.py --trace's: `<arm>-<cycle>-<prompt>.txt`, each line of a round
// "ST d=<mtp|df> tok=<n> ms=<t> full=<0|1> T=<window> m=<measured>" (MANTISSA_SWITCH_TRACE).  For every prompt and
// cycle that has both a DFlash 2 alone (`df`) and an MTP alone (`mtp3p`) trace, the switch drafts the answer again: each
// round it picks, the picked drafter's own round at that point of the answer (the one that began last at or before
// it) gives the tokens and the time.  The answers are the same text whichever drafter drafts (greedy: the target
// verifies every draft); at temperature > 0 they differ, and the replay is an estimate.  Printed: tokens a millisecond
// of rounds for the switch and for each drafter alone, the switch's rounds on DFlash 2 and its switches - the choice
// alone, without what keeping both drafters costs (an `auto` trace, when there is one, shows that).
#include "strata/spec/draft_switch.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <string>
#include <vector>

using strata::spec::DraftSwitch;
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
    double ms = 0.0;   // (measured rounds)
    int64_t mtok = 0;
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
        x.measured = m != 0;
        x.start = t.tokens;
        t.tokens += x.tok;
        if (x.measured) {
            t.ms += x.ms;
            t.mtok += x.tok;
        }
        t.r.push_back(x);
    }
    return !t.r.empty();
}

// the round of `t` that began last at or before token `pos`
const Round& at(const Trace& t, int64_t pos) {
    auto it = std::upper_bound(t.r.begin(), t.r.end(), pos, [](int64_t v, const Round& x) { return v < x.start; });
    return it == t.r.begin() ? t.r.front() : *(it - 1);
}

struct Result {
    double tok = 0, ms = 0;
    int64_t df_rounds = 0, rounds = 0, switches = 0;
};

Result replay(const Trace& mtp, const Trace& df) {
    Result res;
    DraftSwitch s;
    DraftSwitch::Drafter cur = s.next();
    const int64_t end = std::min(mtp.tokens, df.tokens);
    int64_t pos = 0;
    while (pos < end) {
        const DraftSwitch::Drafter d = cur;
        cur = s.next();   // (as the engine: the next round's drafter chosen before this one's time is known)
        const Round& x = at(d == DraftSwitch::kMtp ? mtp : df, pos);
        s.observe(d, x.tok, x.measured ? x.ms : 0.0, x.full);
        pos += x.tok;
        ++res.rounds;
        if (d == DraftSwitch::kDflash2) ++res.df_rounds;
        if (x.measured) {
            res.tok += x.tok;
            res.ms += x.ms;
        }
    }
    res.switches = s.switches();
    return res;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: draft_switch_replay <trace dir> [prompt ...]\n");
        return 2;
    }
    const fs::path dir = argv[1];
    std::set<std::string> want;
    for (int i = 2; i < argc; ++i) want.insert(argv[i]);
    // <arm>-<cycle>-<prompt>.txt
    std::map<std::string, std::map<std::string, std::map<std::string, fs::path>>> by;   // prompt -> cycle -> arm
    for (const auto& e : fs::directory_iterator(dir)) {
        const std::string n = e.path().stem().string();
        const size_t a = n.find('-'), b = a == std::string::npos ? a : n.find('-', a + 1);
        if (b == std::string::npos) continue;
        const std::string arm = n.substr(0, a), cyc = n.substr(a + 1, b - a - 1), prompt = n.substr(b + 1);
        if (!want.empty() && !want.count(prompt)) continue;
        by[prompt][cyc][arm] = e.path();
    }
    std::printf("%-8s %-3s %8s %8s %8s %8s  %s\n", "prompt", "cyc", "switch", "mtp", "df", "auto", "(tok/ms of rounds; "
                "the switch's DFlash 2 rounds / rounds, switches)");
    double sum_sw = 0, sum_best = 0;
    int n = 0;
    for (const auto& [prompt, cycles] : by) {
        for (const auto& [cyc, arms] : cycles) {
            Trace mtp, df, aut;
            if (!arms.count("mtp3p") || !arms.count("df") || !read_trace(arms.at("mtp3p"), mtp) ||
                !read_trace(arms.at("df"), df))
                continue;
            const bool has_auto = arms.count("auto") && read_trace(arms.at("auto"), aut) && aut.ms > 0;
            const Result r = replay(mtp, df);
            const double sw = r.tok / std::max(r.ms, 1e-9), m = mtp.mtok / std::max(mtp.ms, 1e-9),
                         d = df.mtok / std::max(df.ms, 1e-9);
            char au[16] = "-";
            if (has_auto) std::snprintf(au, sizeof au, "%.3f", aut.mtok / aut.ms);
            std::printf("%-8s %-3s %8.3f %8.3f %8.3f %8s  (%lld / %lld, %lld)\n", prompt.c_str(), cyc.c_str(), sw, m, d, au,
                        (long long) r.df_rounds, (long long) r.rounds, (long long) r.switches);
            sum_sw += sw / std::max(m, d);
            sum_best += 1.0;
            ++n;
        }
    }
    if (n) std::printf("the switch against the better drafter alone, mean over %d answers: %.3f\n", n, sum_sw / sum_best);
    return 0;
}
