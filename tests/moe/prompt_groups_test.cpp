// tests/moe/prompt_groups_test.cpp - a prompt pass's experts cut into launches, and the tables a launch reads
// (include/strata/moe/prompt_groups.hpp): every row once, and each token's experts added in the list's order give the sums
// an expert a launch gives, bit for bit.  Host code only.
#include "strata/moe/prompt_groups.hpp"

#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static int fails = 0;
#define CHECK(x)                                                              \
    do {                                                                      \
        if (!(x)) { std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #x); ++fails; } \
    } while (0)

using namespace strata::moe;

// the experts' rows of a pass of T tokens, one expert after another
struct Pass {
    int T = 0;
    std::vector<int> rows, tok;
    std::vector<float> wt;
};
static Pass random_pass(std::mt19937& r, int T, int n) {
    Pass p;
    p.T = T;
    for (int e = 0; e < n; ++e) {
        const unsigned one_in = 1 + r() % 20;   // (busy experts and idle ones)
        const size_t before = p.tok.size();
        for (int t = 0; t < T; ++t)
            if (r() % one_in == 0) { p.tok.push_back(t); p.wt.push_back((float) (r() % 100000) / 1e5f); }
        if (p.tok.size() == before) { p.tok.push_back((int) (r() % (unsigned) T)); p.wt.push_back(0.5f); }
        p.rows.push_back((int) (p.tok.size() - before));
    }
    return p;
}

// each group's launch as the GPU does it, from the tables alone, against an expert at a time
static void check(const Pass& p, std::vector<Group> groups, int group_n, int rows_max) {
    const size_t np = p.tok.size();
    std::vector<int> row(np, -1), ints(5 * np + 3 * p.rows.size() + 8, -1);
    std::vector<float> wt(np, -1.0f), out(np);
    for (size_t i = 0; i < np; ++i) out[i] = (float) (i * 7919 % 1009) / 97.0f - 5.0f;   // (the products' rows)
    const int ni = group_tables(groups, p.rows, p.T, p.tok.data(), p.wt.data(), row.data(), wt.data(), ints.data());
    CHECK(ni >= 0 && (size_t) ni < ints.size());
    std::vector<float> sum((size_t) p.T, 0.0f), plain((size_t) p.T, 0.0f);
    int next = 0, at = 0;
    for (const Group& g : groups) {
        CHECK(g.i0 == next && g.at == at && g.n >= 1 && g.n <= group_n && (g.rows <= rows_max || g.n == 1));
        const int* bnd = ints.data() + g.bnd;
        int most = 0;
        for (int k = 0; k < g.n; ++k) {
            const int n = p.rows[(size_t) (g.i0 + k)];
            CHECK(bnd[k + 1] - bnd[k] == n);
            most = std::max(most, n);
        }
        CHECK(bnd[0] == 0 && bnd[g.n] == g.rows && g.most == most);
        const int *tok = ints.data() + g.tok, *first = tok + g.n_tok;
        CHECK(first[0] == 0 && first[g.n_tok] == g.rows);
        for (int b = 0; b < g.n_tok; ++b)
            for (int r = first[b]; r < first[b + 1]; ++r) {
                const int q = row[(size_t) (g.at + r)];
                CHECK(q >= 0 && q < g.rows && p.tok[(size_t) (g.at + q)] == tok[b]);
                sum[(size_t) tok[b]] += wt[(size_t) (g.at + r)] * out[(size_t) (g.at + q)];
            }
        next += g.n;
        at += g.rows;
    }
    CHECK(next == (int) p.rows.size() && at == (int) np);
    for (size_t i = 0; i < np; ++i) plain[(size_t) p.tok[i]] += p.wt[i] * out[i];
    CHECK(std::memcmp(sum.data(), plain.data(), sum.size() * 4) == 0);
}

int main() {
    // two experts of three tokens, by hand
    {
        const Pass p{3, {2, 3}, {0, 2, 0, 1, 2}, {1, 2, 3, 4, 5}};
        std::vector<Group> g;
        add_groups(g, p.rows, 0, 2, 16, 16);
        CHECK(g.size() == 1 && g[0].n == 2 && g[0].rows == 5 && g[0].most == 3 && g[0].tile == 8);
        std::vector<int> row(5), ints(16);
        std::vector<float> wt(5);
        CHECK(group_tables(g, p.rows, p.T, p.tok.data(), p.wt.data(), row.data(), wt.data(), ints.data()) == 10);
        ints.resize(10);
        CHECK((ints == std::vector<int>{0, 2, 5, /* tokens */ 0, 2, 1, /* first rows */ 0, 2, 4, 5}));
        CHECK((row == std::vector<int>{0, 2, 1, 4, 3}));
        CHECK((wt == std::vector<float>{1, 3, 2, 5, 4}));
    }
    // a call's experts are never in a launch with another's; tiles of a width MMQ has; an expert with too many rows alone
    {
        const std::vector<int> rows{90, 80, 9, 8, 90, 7};
        std::vector<Group> g;
        add_groups(g, rows, 0, 4, 16, 256);
        const size_t n = g.size();
        add_groups(g, rows, 4, 6, 16, 256);
        CHECK(n >= 1 && g.size() > n && g[n].i0 == 4 && g[n].at == 187);
        for (const Group& q : g) CHECK(q.tile >= 8 && q.tile <= 128 && q.tile % 8 == 0);
        add_groups(g, rows, 6, 6, 16, 256);   // (no experts: nothing)
        CHECK(g.back().i0 + g.back().n == 6);
        g.clear();
        add_groups(g, {300, 5, 5, 5}, 0, 4, 2, 256);
        CHECK(g.size() == 3 && g[0].n == 1 && g[0].rows == 300);
    }
    // an expert alone without tables, when the engine runs it by itself
    {
        const Pass p{4, {4, 1, 1}, {0, 1, 2, 3, 2, 2}, {1, 1, 1, 1, 2, 3}};
        std::vector<Group> g;
        add_groups(g, p.rows, 0, 3, 2, 4);
        CHECK(g.size() == 2 && g[0].n == 1 && g[1].n == 2);
        std::vector<int> row(6, -1), ints(16, -1);
        std::vector<float> wt(6, -1.0f);
        CHECK(group_tables(g, p.rows, p.T, p.tok.data(), p.wt.data(), row.data(), wt.data(), ints.data(), false) == 6);
        CHECK(row[0] == -1 && wt[0] == -1.0f && g[1].bnd == 0 && g[1].n_tok == 1 && ints[3] == 2);
    }
    // experts of few rows: every launch within its experts, rows and parts, and full before the next begins
    {
        const std::vector<int> rows{40, 15, 9, 9, 8, 1, 1, 1, 12};
        std::vector<Group> g;
        add_groups(g, rows, 0, 1, 16, 64);
        add_few_groups(g, rows, 1, 8, 4, 40, 6, 8);   // (15 | 9 9 are 6 parts, 8 opens the next)
        add_few_groups(g, rows, 8, 9, 4, 40, 6, 8);
        CHECK(g.size() == 4 && g[1].i0 == 1 && g[1].n == 3 && g[1].at == 40 && g[1].rows == 33 && g[1].most == 15);
        CHECK(g[2].i0 == 4 && g[2].n == 4 && g[2].rows == 11 && g[3].i0 == 8 && g[3].n == 1 && g[3].at == 84);
    }
    std::mt19937 r(5);
    for (int it = 0; it < 400; ++it) {
        const Pass p = random_pass(r, 1 + (int) (r() % 200), 1 + (int) (r() % 60));
        const int n = (int) p.rows.size(), group_n = 1 + (int) (r() % 32), rows_max = 1 + (int) (r() % 400), cut = (int) (r() % (unsigned) (n + 1));
        std::vector<Group> g;
        add_groups(g, p.rows, 0, cut, group_n, rows_max);
        add_groups(g, p.rows, cut, n, group_n, rows_max);
        check(p, std::move(g), group_n, rows_max);
    }
    std::printf(fails ? "%d checks failed\n" : "moe_prompt_groups_test: all checks passed\n", fails);
    return fails ? 1 : 0;
}
