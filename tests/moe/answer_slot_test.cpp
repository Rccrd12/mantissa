// tests/moe/answer_slot_test.cpp - the checkpoints an answer leaves (include/strata/moe/answer_slot.hpp).  Host code only.
#include <algorithm>
#include <cstdio>
#include <vector>

// (as windows.h leaves them, which the engine includes first on Windows: no name in the header may be one of these)
#define near
#define far
#include "strata/moe/answer_slot.hpp"

static int fails = 0;
#define CHECK(x)                                                              \
    do {                                                                      \
        if (!(x)) { std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #x); ++fails; } \
    } while (0)

static bool has(const std::vector<int>& pos, int p) { return std::find(pos.begin(), pos.end(), p) != pos.end(); }
// the latest checkpoint at or before limit, as the engine goes back to it; 0: none
static int back_to(const std::vector<int>& pos, int limit) {
    int best = 0;
    for (int p : pos) if (p <= limit) best = std::max(best, p);
    return best;
}
// an answer of n tokens after a prompt of start: a checkpoint each time a round of the drafter crosses a multiple of 128
static void answer(std::vector<int>& pos, int start, int n, int round, int turn = 0) {
    for (int p = start; p < start + n;) {
        const int q = p + round;
        if (q / 128 != p / 128) {
            const int i = strata::moe::answer_slot(pos, start, turn > 0 ? turn : start, q);
            if (i >= 0) pos[(size_t) i] = q;
        }
        p = q;
        // the loop guard: 64 tokens back at most, never far to read again
        if (p >= start + 64) CHECK(back_to(pos, p - 64) >= std::max(start, p - 64 - 128 - round));
    }
}

// a prompt's own checkpoints from token `from` to `to`: every 2048 tokens of a pass of 4096, and at its end
static void prompt(std::vector<int>& pos, int from, int to) {
    for (int p = from; p < to;) {
        const int t = std::min(4096, to - p);
        for (int q : {p + 2048, p + t}) {
            if ((q == p + 2048 && t <= 2048) || std::find(pos.begin(), pos.end(), q) != pos.end()) continue;
            const int i = strata::moe::spare_slot(pos, std::vector<char>(pos.size()), q);
            if (i >= 0) pos[(size_t) i] = q;
        }
        p += t;
    }
}

int main() {
    using strata::moe::answer_slot;
    using strata::moe::before_end;
    using strata::moe::spare_slot;
    // the last before the turn's end, not one a few tokens from it; none where there are too few
    CHECK(before_end({2048, 4096, 6144, 6500}, 6500) == 6144);
    CHECK(before_end({2048, 4096, 6400, 6500}, 6500) == 4096);
    CHECK(before_end({4096, 6144, 6500}, 6500) == 0);
    CHECK(before_end({-1, -1, -1, 100}, 100) == 0);
    // 258,564 tokens of text with a question at its end: the last pass ended 516 before it, and stays for the next question
    {
        std::vector<int> pos = {122880, 184320, 217088, 233472, 243712, 245760, 258048, 258564};
        answer(pos, 258564, 1000, 3);
        CHECK(has(pos, 258048));
        CHECK(has(pos, 258564));
    }
    // a free one first; never one that stays
    CHECK(spare_slot({100, -1, 300}, {0, 0, 0}, 400) == 1);
    CHECK(spare_slot({100, 0, 300}, {0, 1, 0}, 400) != 1);
    CHECK(spare_slot({100, 200}, {1, 1}, 300) == -1);
    CHECK(spare_slot({}, {}, 300) == -1);
    // two at one place: one of them, nothing is lost
    CHECK(spare_slot({1000, 3000, 3000, 9000}, {0, 0, 0, 0}, 12000) == 1);
    // the one with a near neighbour, not the oldest; of two alike the one further back
    CHECK(spare_slot({5000, 20000, 20100, 40000}, {0, 0, 0, 0}, 60000) == 1);
    CHECK(spare_slot({2048, 4096, 6144}, {0, 0, 0}, 8192) == 0);

    // a free one first, then the one that costs least; never the one at the prompt's end or at the turn's
    CHECK(answer_slot({-1, 100, -1}, 100, 100, 128) == 0);
    CHECK(answer_slot({300, 100, 200}, 300, 300, 384) == 1);
    CHECK(answer_slot({300, 100, 200}, 300, 100, 384) == 2);
    CHECK(answer_slot({1000, 700, 400, 100}, 1000, 1000, 1024) != 1);
    CHECK(answer_slot({300, 100}, 300, 100, 384) == -1);
    CHECK(answer_slot({100}, 100, 100, 128) == -1);
    CHECK(answer_slot({}, 100, 100, 128) == -1);
    // two of the answer's own: they take turns
    CHECK(answer_slot({50, 100, 256, 128}, 100, 100, 384) == 3);
    CHECK(answer_slot({100, 128}, 100, 100, 256) == 1);   // (no room for a second)

    // a chat read from its start: wherever the next prompt parts, a checkpoint is not far back for how far that is
    {
        std::vector<int> pos(8, -1);
        prompt(pos, 0, 88000);
        CHECK(has(pos, 88000));
        for (int part = 12000; part < 88000; part += 500) CHECK(88000 - back_to(pos, part) <= 3 * (88000 - part) + 8192);
    }
    // the loop guard has the engine go on three times: the turn's prompt still has its own, the next message needs it
    {
        std::vector<int> pos(8, -1);
        const int turn = 68899;
        prompt(pos, 0, turn);
        int start = turn;
        for (int go = 0; go < 4; ++go) {
            answer(pos, start, 1500, 3, turn);
            CHECK(has(pos, turn));
            const int to = start + 1500 + 40;
            const int i = spare_slot(pos, [&] { std::vector<char> k; for (int q : pos) k.push_back(q == turn); return k; }(), to);
            CHECK(i >= 0 && pos[(size_t) i] != turn);
            pos[(size_t) i] = to;
            start = to;
        }
    }

    for (int round : {1, 2, 3, 4}) {
        // a long answer after a chat's first prompt: the next message goes back to the prompt's end
        std::vector<int> pos(8, -1);
        pos[0] = 700;
        answer(pos, 700, 5000, round);
        CHECK(has(pos, 700));
        CHECK(std::count_if(pos.begin(), pos.end(), [](int p) { return p > 700; }) == 2);
        // later in a chat: the ones before the prompt's end stay but two, close ones
        pos = {2048, 4096, 6144, 8192, 9000, 9500, 9900, 10000};
        answer(pos, 10000, 5000, round);
        CHECK(has(pos, 10000));
        CHECK(std::count_if(pos.begin(), pos.end(), [](int p) { return p <= 10000; }) == 6);
        CHECK(back_to(pos, 9999) >= 9000);
        // NEMO_CKPT=1 and 2
        pos = {700};
        for (int p = 700; p < 3000; p += 128) CHECK(answer_slot(pos, 700, 700, p) == -1);
        pos = {700, -1};
        for (int p = 828; p < 3000; p += 128) {
            const int i = answer_slot(pos, 700, 700, p);
            CHECK(i == 1);
            pos[1] = p;
        }
    }
    std::printf(fails ? "%d FAILED\n" : "all ok\n", fails);
    return fails ? 1 : 0;
}
