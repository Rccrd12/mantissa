// src/core/expert_tier_test.cpp - which experts the VRAM cache takes (expert_tier.hpp).
#include "strata/core/expert_tier.hpp"

#include <cstdio>
#include <random>
#include <set>

using namespace strata::core::tier;

static int bad = 0;
static void check(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "expert_tier_test: %s\n", what); ++bad; }
}

int main() {
    std::mt19937 rng(3);
    const int E = 32, L = 6;
    // random counts: the swaps are the best ones, no expert twice, no slot across groups, the limits hold
    for (int it = 0; it < 3000; ++it) {
        std::vector<int32_t> group((size_t) L);
        const int n_groups = 1 + (int) (rng() % L);
        for (int32_t& g : group) g = (int32_t) (rng() % (unsigned) n_groups);
        std::vector<float> count((size_t) (L * E));
        std::vector<int> who(count.size());
        for (size_t i = 0; i < count.size(); ++i) {
            count[i] = (float) (rng() % 40) * 0.25f;
            who[i] = (int) (rng() % 3) - 1;
        }
        const size_t most = rng() % 60;
        const std::vector<Swap> s = plan(count, group, E, [&](size_t i) { return who[i]; }, 2.0f, 1.5f, most);
        check(s.size() <= most, "more swaps than asked");
        std::set<int32_t> seen;
        float last = 1e9f;
        bool ok = true;
        for (const Swap& x : s) {
            ok = ok && who[(size_t) x.in] == 1 && who[(size_t) x.out] == -1 && seen.insert(x.in).second && seen.insert(x.out).second &&
                 group[(size_t) (x.in / E)] == group[(size_t) (x.out / E)] && count[(size_t) x.in] >= 2.0f && x.gain >= 1.5f &&
                 x.gain <= last && x.gain == count[(size_t) x.in] - count[(size_t) x.out];
            last = x.gain;
        }
        check(ok, "a swap that should not be there");
        // against every pair by hand: the i-th best arrival with the i-th worst resident of each group
        std::vector<float> want;
        for (int g = 0; g < n_groups; ++g) {
            std::vector<float> a, b;
            for (size_t i = 0; i < count.size(); ++i)
                if (group[i / E] == g) (who[i] == 1 ? a : b).push_back(who[i] == 0 ? 1e9f : count[i]);
            std::sort(a.rbegin(), a.rend());
            std::sort(b.begin(), b.end());
            for (size_t k = 0; k < std::min(a.size(), b.size()) && a[k] >= 2.0f && a[k] - b[k] >= 1.5f; ++k) want.push_back(a[k] - b[k]);
        }
        std::sort(want.rbegin(), want.rend());
        if (want.size() > most) want.resize(most);
        bool same = want.size() == s.size();
        for (size_t k = 0; same && k < s.size(); ++k) same = want[k] == s[k].gain;
        check(same, "not the best swaps");
    }

    // fading by token: three tokens at once as one at a time
    std::vector<float> a(4, 8.0f), b(4, 8.0f);
    fade(a, 3);
    for (int i = 0; i < 3; ++i) fade(b, 1);
    check(std::abs(a[0] - b[0]) < 1e-4f && a[0] < 8.0f, "the fading depends on the rounds");

    // a prompt's picks weigh kSeedTokens tokens whatever its length, its last tokens the most
    for (const int64_t tokens : {5, 100, 512, 3000}) {
        PromptPicks p;
        p.count.assign((size_t) (2 * E), 0.0f);
        const int64_t n = std::min<int64_t>(tokens, kPromptTokens);
        std::vector<int32_t> ids((size_t) (n * 2));
        for (int64_t t = 0; t < n; ++t) {
            ids[(size_t) (2 * t)] = 1;                    // expert 1: every token
            ids[(size_t) (2 * t + 1)] = t < n / 2 ? 2 : 3;   // 2: the first half, 3: the second
        }
        p.chunk(tokens);
        p.layer(1, E, ids.data(), 2);
        std::vector<float> c((size_t) (2 * E), 1.0f);
        p.seed(c);
        check(std::abs(c[E + 1] - 1.0f - kSeedTokens) < 0.01f, "the prompt's weight");
        check(c[E + 3] > c[E + 2] && c[1] == 1.0f, "the last tokens weigh most");
        check(p.weight == 0.0 && p.count[E + 1] == 0.0f, "the picks counted once");
        const std::vector<float> before = c;
        p.seed(c);
        check(c == before, "nothing left to count");
    }
    // two chunks: the first fades by the second's length
    PromptPicks p;
    p.count.assign((size_t) E, 0.0f);
    std::vector<int32_t> first(100, 4), second(400, 5);
    p.chunk(100);
    p.layer(0, E, first.data(), 1);
    p.chunk(400);
    p.layer(0, E, second.data(), 1);
    check(p.count[4] < 100.0f * std::pow(1.0f - 1.0f / kPromptTokens, 400.0f) && p.count[4] > 0.0f && p.count[5] > p.count[4],
          "an earlier chunk fades");

    if (bad) { std::fprintf(stderr, "expert_tier_test: %d failed\n", bad); return 1; }
    std::printf("expert_tier_test: ok\n");
    return 0;
}
