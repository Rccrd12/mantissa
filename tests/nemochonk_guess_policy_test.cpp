// nemochonk_guess_policy_test.cpp - src/nemochonk/guess_policy.hpp on made-up texts: steps whose times and guesses follow
// known chances, the policy's tokens a second against fixed rules' on the same ones.
#include "guess_policy.hpp"

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

namespace {

struct World {
    const char* name;
    double c1, row, head_ms;     // a step of one row, each further row as a part of it, a guess of the head
    double sure;                 // how often the head is confident
    double calib;                // a guess of confidence p holds with chance p * calib
    double copies, copy_q;       // how often a copy is at hand, the chance each of its tokens holds
};

// one step's luck, the same for every rule
struct Step {
    float conf[3];
    bool ok[3], copy_ok[3], copy;
    int match;
    double noise;
};

std::vector<Step> steps(const World& w, int n, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> u(0, 1);
    std::normal_distribution<double> g(0, 0.12);
    std::vector<Step> v(n);
    for (Step& s : v) {
        for (int i = 0; i < 3; ++i) {
            s.conf[i] = (float) (u(rng) < w.sure ? 0.9 + 0.1 * u(rng) : 0.15 + 0.6 * u(rng));
            s.ok[i] = u(rng) < s.conf[i] * w.calib;
        }
        s.copy = u(rng) < w.copies;
        s.match = w.copy_q > 0.7 ? 6 + (int) (u(rng) * 20) : 3 + (int) (u(rng) * 4);
        for (bool& ok : s.copy_ok) ok = u(rng) < w.copy_q;
        s.noise = std::exp(g(rng)) * (u(rng) < 0.01 ? 6 : 1);
    }
    return v;
}

int held(const bool* ok, int k) {
    int h = 0;
    while (h < k && ok[h]) ++h;
    return h;
}

struct Run { double tok = 0, ms = 0; long head = 0, copied = 0; double rate() const { return 1e3 * tok / ms; } };

double step_cost(const World& w, const Step& s, int rows) { return w.c1 * (1 + w.row * (rows - 1)) * s.noise; }

// always k copies when there are any (copies), else the head up to n guesses, each checked above `least`
Run fixed(const World& w, const std::vector<Step>& v, bool copies, int n, float least) {
    Run r;
    for (const Step& s : v) {
        int k = 0, h = 0;
        double ms = 0;
        if (copies && s.copy) {
            k = 3, h = held(s.copy_ok, 3);
        } else {
            for (; k < n; ++k) {
                ms += w.head_ms;
                if (s.conf[k] < least) break;
            }
            h = held(s.ok, k);
        }
        r.tok += 1 + h;
        r.ms += ms + step_cost(w, s, k + 1);
    }
    return r;
}

Run policy(nemo::GuessPolicy& p, const World& w, const std::vector<Step>& v) {
    Run r;
    for (const Step& s : v) {
        const int c = s.copy ? p.copied(3, s.match) : 0;
        if (c > 0) {
            const int h = held(s.copy_ok, c);
            const double ms = step_cost(w, s, c + 1);
            p.step_took(c + 1, ms, ms, 1 + h);
            p.copies_held(c, h, s.match);
            r.tok += 1 + h, r.ms += ms, ++r.copied;
            continue;
        }
        int n = 0, k = 0;
        double head = 0;
        const bool guess = p.head();
        if (guess) {
            do { head += w.head_ms, p.head_took(n, s.conf[n], w.head_ms), ++n; } while (n < 3 && p.another(s.conf, n));
            k = p.checked(s.conf, n);
            ++r.head;
        }
        const int h = held(s.ok, k);
        const double ms = step_cost(w, s, k + 1);
        p.step_took(k + 1, ms, head + ms, 1 + h);
        if (guess) p.head_held(s.conf, k, h, head + ms);
        r.tok += 1 + h, r.ms += head + ms;
    }
    return r;
}

}  // namespace

int main() {
    int bad = 0;
    const auto check = [&](bool ok, const char* what) {
        if (!ok) ++bad;
        std::printf("%s: %s\n", ok ? "ok" : "FAIL", what);
    };
    const World worlds[] = {
        {"code, the head right", 20, 0.35, 3, 0.7, 1.0, 0.3, 0.9},
        {"prose, the head at a loss", 20, 0.35, 3, 0.12, 0.9, 0.05, 0.3},
        {"prose, a dear row", 20, 0.6, 5, 0.3, 0.9, 0.15, 0.35},
        {"a text copied", 18, 0.3, 3, 0.5, 1.0, 0.95, 0.97},
        {"copies that never hold", 18, 0.4, 3, 0.5, 1.0, 0.6, 0.05},
        {"an overconfident head", 18, 0.4, 3, 0.6, 0.5, 0.0, 0.0},
        {"cheap rows", 15, 0.12, 1.2, 0.5, 1.0, 0.3, 0.8},
    };
    for (const World& w : worlds) {
        double best = 0, mine = 0, old = 0, sum[9] = {};
        for (unsigned seed = 1; seed <= 6; ++seed) {
            const auto v = steps(w, 1500, seed);
            int i = 0;
            for (int copies = 0; copies < 2; ++copies)
                for (auto [n, least] : {std::pair<int, float>{0, 0.f}, {2, 0.85f}, {3, 0.85f}, {3, 0.5f}}) {
                    const double r = fixed(w, v, copies, n, least).rate();
                    sum[i++] += r / 6;
                    if (!copies && n == 2) old += r / 6;
                }
            nemo::GuessPolicy p;
            mine += policy(p, w, v).rate() / 6;
        }
        for (double r : sum) best = std::max(best, r);
        std::printf("%-28s %5.1f tok/s, the best fixed rule %5.1f, two guesses above 0.85 %5.1f, no guesses %5.1f\n", w.name, mine,
                    best, old, sum[0]);
        check(mine > 0.96 * best, "within 4% of the best fixed rule");
    }
    {   // a text that changes: prose for a while, then code
        nemo::GuessPolicy p;
        const auto a = steps(worlds[1], 600, 11), b = steps(worlds[0], 300, 12);
        const Run ra = policy(p, worlds[1], a), rb = policy(p, worlds[0], b);
        nemo::GuessPolicy q;
        const Run rc = policy(q, worlds[0], b);
        std::printf("the head in %.0f%% of prose's steps; code after prose %.1f tok/s, code alone %.1f\n", 100.0 * ra.head / a.size(),
                    rb.rate(), rc.rate());
        check(rb.rate() > 0.95 * rc.rate(), "the head comes back when the text changes");
        check(ra.head < 300, "the head rests on prose");
    }
    {   // before anything is known
        nemo::GuessPolicy p;
        const float c[3] = {0.95f, 0.9f, 0.9f};
        check(p.head() && p.checked(c, 2) == 2 && p.copied(3, 20) == 3 && p.copied(0, 20) == 0, "the first steps guess");
        check(!p.text().empty(), "the log's line");
    }
    std::printf("%s\n", bad ? "FAILED" : "all ok");
    return bad != 0;
}
