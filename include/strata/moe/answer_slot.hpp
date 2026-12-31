// include/strata/moe/answer_slot.hpp - which checkpoint a new one replaces, for an engine whose recurrence can't go back
// (mantissa-nemochonk).  Host code only: tests/moe/answer_slot_test.cpp runs it.
#pragma once

#include <algorithm>
#include <vector>

namespace strata::moe {

// An answer keeps this many checkpoints of its own: the loop guard goes back 64 tokens at most, less than the 128
// between two of them, so one of the last two is always at or before the place.
inline constexpr int kAnswerCheckpoints = 2;

// The one a new checkpoint at position p takes the place of.  pos: where each is, 0 or less for a free one.  keep: the
// ones that stay (as many as pos).  A free one goes first, then the one whose loss costs least: a prompt that parts
// between it and the next one would go back to the one before, so the tokens read again times the room it could part in,
// over how far back that is (a chat changes near its end more often than far back; `close_by`: from there on it counts
// the same).  So they thin out going back, and a prompt that parts far back still finds one.  -1: they all stay
inline int spare_slot(const std::vector<int>& pos, const std::vector<char>& keep, int p, int close_by = 128) {
    int end = p, best = -1;
    for (int q : pos) end = std::max(end, q);
    double least = 0;
    for (int i = 0; i < (int) pos.size(); ++i) {
        const int at = pos[(size_t) i];
        if (keep[(size_t) i]) continue;
        if (at <= 0) return i;
        int before = 0, after = p > at ? p : at;
        for (int k = 0; k < (int) pos.size(); ++k) {
            const int q = pos[(size_t) k];
            if (k == i || q <= 0) continue;
            if (q == at) before = at;   // (another one there: nothing is lost)
            else if (q < at) before = std::max(before, q);
            else if (after == at || q < after) after = q;
        }
        const double cost = (double) (at - before) * (after - at) / (end - at + close_by);
        if (best < 0 || cost < least || (cost == least && at < pos[(size_t) best])) {
            best = i;
            least = cost;
        }
    }
    return best;
}

// The last one before the end of the turn's prompt, at `turn`: it stays too, as a long text with another question under it
// parts just before that end, and spare_slot alone finds it cheap, so close to it.  (Closer than `close_by`, it would
// save next to nothing: the one before it.)  0: none, or too few of them to hold one back
inline int before_end(const std::vector<int>& pos, int turn, int close_by = 128) {
    int last = 0;
    if (pos.size() < 2 + (size_t) kAnswerCheckpoints) return 0;
    for (int q : pos) if (q <= turn - close_by) last = std::max(last, q);
    return last;
}

// The one that the next checkpoint of an answer, at position p, takes the place of.  start: where the answer started, the
// end of its prompt.  turn: the end of the prompt the server sent, where start is a prompt the engine only went on from
// (the loop guard's "keep going": the prompt, what was written, a note).  The next message goes back to turn (Mistral's
// history drops the thinking), so neither is ever the one, nor the last before turn (before_end); the answer's own take
// turns, and until there are enough of them another goes (spare_slot).  -1: none
inline int answer_slot(const std::vector<int>& pos, int start, int turn, int p) {
    int own = 0, oldest_own = -1;
    const int last = before_end(pos, turn);
    std::vector<char> keep(pos.size());
    for (int i = 0; i < (int) pos.size(); ++i) {
        const int at = pos[(size_t) i];
        keep[(size_t) i] = at > 0 && (at >= start || at == turn || at == last);
        if (at <= start) continue;
        ++own;
        if (oldest_own < 0 || at < pos[(size_t) oldest_own]) oldest_own = i;
    }
    const int other = own >= kAnswerCheckpoints ? -1 : spare_slot(pos, keep, p);
    return other < 0 ? oldest_own : other;
}

}  // namespace strata::moe
