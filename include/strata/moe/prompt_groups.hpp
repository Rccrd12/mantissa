// include/strata/moe/prompt_groups.hpp - a prompt pass's experts, several a launch: which ones go together, and the tables
// the launch reads.  What mantissa-gemma4 and mantissa-nemochonk had each its own copy of.
//
// The engine lists the experts in the order it wants them run, each with its rows (the tokens that picked it, in order)
// one after another; add_groups cuts the list into launches, group_tables writes for each one where every expert's rows
// begin (what MMQ asks) and the same rows by token, so one kernel adds a token's experts in the list's order: the sums
// an expert a launch gives, bit for bit.  How an expert's weights get side by side, and what comes between its two
// products, is the engine's (group_launch.cuh).  Host code only: tests/moe/prompt_groups_test.cpp runs it.
#pragma once

#include "strata/prefill/tile_groups.hpp"

#include <algorithm>
#include <cstddef>
#include <vector>

namespace strata::moe {

struct Group {
    int i0 = 0, n = 0;                 // its experts: the first one's place in the list, how many
    int at = 0, rows = 0;              // its rows: the first of all the groups', how many
    int most = 0;                      // the rows of its busiest expert
    int tile = 0;                      // the width of MMQ's tiles (tile_groups.hpp)
    int bnd = 0, tok = 0, n_tok = 0;   // in group_tables' ints: the experts' bounds; its tokens, then their first rows
    int place = 0;                     // for the engine: where the experts' weights are
};

// The experts i0 .. i1 - 1 of the list, rows[i] their rows, into launches of at most group_n experts and rows_max rows (one
// expert may have more), cut where the tiles cost least (sort the experts by their rows first), after the ones `out` has
inline void add_groups(std::vector<Group>& out, const std::vector<int>& rows, int i0, int i1, int group_n, int rows_max) {
    int at = out.empty() ? 0 : out.back().at + out.back().rows;
    const std::vector<int> part(rows.begin() + i0, rows.begin() + i1);
    for (const auto& q : strata::prefill::tiles::plan(part, group_n, rows_max)) {
        Group g;
        g.i0 = i0 + q.first;
        g.n = q.n;
        g.at = at;
        g.tile = q.j;
        for (int i = g.i0; i < g.i0 + g.n; ++i) {
            g.rows += rows[(size_t) i];
            g.most = std::max(g.most, rows[(size_t) i]);
        }
        at += g.rows;
        out.push_back(g);
    }
}

// The same for experts of a few rows on kernels that take them as they come: in the list's order, a launch full at group_n
// experts, rows_max rows or `parts` parts, an expert being one part for every part_rows of its rows
inline void add_few_groups(std::vector<Group>& out, const std::vector<int>& rows, int i0, int i1, int group_n, int rows_max,
                           int parts, int part_rows) {
    int used = 0;
    bool open = false;
    for (int i = i0; i < i1; ++i) {
        const int r = rows[(size_t) i], p = (r + part_rows - 1) / part_rows;
        if (!open || out.back().n == group_n || out.back().rows + r > rows_max || used + p > parts) {
            Group g;
            g.i0 = i;
            g.at = out.empty() ? 0 : out.back().at + out.back().rows;
            out.push_back(g);
            open = true;
            used = 0;
        }
        Group& g = out.back();
        ++g.n;
        g.rows += r;
        g.most = std::max(g.most, r);
        used += p;
    }
}

// The groups' tables.  tok, wt: every row's token (under T) and weight, in the list's order.  For a group's rows from its
// `at` on, row and wt_by_token get them by token: the row's number in the group, and its weight; ints gets the groups'
// bounds, tokens and first rows, and the return value is how many.  singles false: nothing for a group of one expert.
// wt and wt_by_token are not the same memory
inline int group_tables(std::vector<Group>& groups, const std::vector<int>& rows, int T, const int* tok, const float* wt,
                        int* row, float* wt_by_token, int* ints, bool singles = true) {
    int ni = 0;
    std::vector<int> cnt((size_t) T, 0), seen;
    for (Group& g : groups) {
        if (g.n == 1 && !singles) continue;
        g.bnd = ni;
        int b = 0;
        for (int i = g.i0; i < g.i0 + g.n; ++i) { ints[ni++] = b; b += rows[(size_t) i]; }
        ints[ni++] = b;
        const int* tk = tok + g.at;
        seen.clear();
        for (int q = 0; q < g.rows; ++q)
            if (cnt[(size_t) tk[q]]++ == 0) seen.push_back(tk[q]);
        g.n_tok = (int) seen.size();
        g.tok = ni;
        for (int t : seen) ints[ni++] = t;
        int f = 0;
        for (int t : seen) { ints[ni++] = f; const int n = cnt[(size_t) t]; cnt[(size_t) t] = f; f += n; }   // (cnt: the next place)
        ints[ni++] = f;
        for (int q = 0; q < g.rows; ++q) {
            const int o = cnt[(size_t) tk[q]]++;
            row[g.at + o] = q;
            wt_by_token[g.at + o] = wt[g.at + q];
        }
        for (int t : seen) cnt[(size_t) t] = 0;
    }
    return ni;
}

}  // namespace strata::moe
