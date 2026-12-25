// include/strata/moe/answer_slot.hpp - which checkpoint an answer's next one replaces, for an engine whose recurrence
// can't go back (mantissa-nemochonk).  Host code only: tests/moe/answer_slot_test.cpp runs it.
#pragma once

#include <vector>

namespace strata::moe {

// An answer keeps this many checkpoints of its own: the loop guard goes back 64 tokens at most, less than the 128
// between two of them, so one of the last two is always at or before the place.
inline constexpr int kAnswerCheckpoints = 2;

// pos: where each checkpoint is, 0 or less for a free one.  start: where the answer started, the end of its prompt.
// The next message goes back there (Mistral's history drops the thinking), so that checkpoint is never the one; the
// answer's own take turns, and until there are enough of them a free one goes first, then the oldest.  -1: none
inline int answer_slot(const std::vector<int>& pos, int start) {
    int own = 0, oldest_own = -1, other = -1;
    for (int i = 0; i < (int) pos.size(); ++i) {
        const int p = pos[(size_t) i];
        if (p > start) {
            ++own;
            if (oldest_own < 0 || p < pos[(size_t) oldest_own]) oldest_own = i;
        } else if (p != start && (other < 0 || p < pos[(size_t) other])) {
            other = i;
        }
    }
    return own >= kAnswerCheckpoints || other < 0 ? oldest_own : other;
}

}  // namespace strata::moe
