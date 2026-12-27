// pick_counts.hpp - what an expert's pick counts for, where the counts choose the experts the cache and the pinned RAM keep
// (nemochonk_main.cu, expert_store.inc).  Host code alone: tests/nemochonk_pick_counts_test.cpp.
//
// The counts are for the answer.  A chat's system prompt and tools are thousands of tokens in the language and the terms of
// their own, read as the model loads: counted as the others they left the cache with their experts, 24% of an Italian
// answer's picks where the experts of earlier answers have 60%.  So a pick of theirs weighs 1, any other PICK.
#pragma once

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <vector>

namespace nemo {

constexpr uint32_t PICK = 64;

// a prompt's tokens that say nothing of the answer: those before the first `user` token ([INST]), and from a `tools` one
// ([AVAILABLE_TOOLS]) to the next user's.  None without a user token
inline std::vector<char> aside_tokens(const std::vector<int>& ids, int user, int tools) {
    std::vector<char> aside(ids.size(), 0);
    if (user < 0 || std::find(ids.begin(), ids.end(), user) == ids.end()) return aside;
    bool off = true;
    for (size_t i = 0; i < ids.size(); ++i) {
        off = ids[i] != user && (off || (tools >= 0 && ids[i] == tools));
        aside[i] = off;
    }
    return aside;
}

// n experts' counts so far as counts worth `most` picks at the most, `one` for each
inline void known_picks(const uint32_t* seen, int n, uint64_t most, uint32_t one, uint32_t* out) {
    const uint64_t sum = std::accumulate(seen, seen + n, (uint64_t) 0);
    const uint64_t worth = std::min(sum, most) * one;
    for (int e = 0; e < n; ++e) out[e] = sum == 0 ? 0 : (uint32_t) ((seen[e] * worth + sum / 2) / sum);
}

}  // namespace nemo
