// tests/moe/answer_slot_test.cpp - the checkpoints an answer leaves (include/strata/moe/answer_slot.hpp).  Host code only.
#include "strata/moe/answer_slot.hpp"

#include <algorithm>
#include <cstdio>
#include <vector>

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
static void answer(std::vector<int>& pos, int start, int n, int round) {
    for (int p = start; p < start + n;) {
        const int q = p + round;
        if (q / 128 != p / 128) {
            const int i = strata::moe::answer_slot(pos, start);
            if (i >= 0) pos[(size_t) i] = q;
        }
        p = q;
        // the loop guard: 64 tokens back at most, never far to read again
        if (p >= start + 64) CHECK(back_to(pos, p - 64) >= std::max(start, p - 64 - 128 - round));
    }
}

int main() {
    using strata::moe::answer_slot;
    // a free one first, then the oldest; never the one at the prompt's end
    CHECK(answer_slot({-1, 100, -1}, 100) == 0);
    CHECK(answer_slot({300, 100, 200}, 300) == 1);
    CHECK(answer_slot({100}, 100) == -1);
    CHECK(answer_slot({}, 100) == -1);
    // two of the answer's own: they take turns
    CHECK(answer_slot({50, 100, 256, 128}, 100) == 3);
    CHECK(answer_slot({100, 128}, 100) == 1);   // (no room for a second)

    for (int round : {1, 2, 3, 4}) {
        // a long answer after a chat's first prompt: the next message goes back to the prompt's end
        std::vector<int> pos(8, -1);
        pos[0] = 700;
        answer(pos, 700, 5000, round);
        CHECK(has(pos, 700));
        CHECK(std::count_if(pos.begin(), pos.end(), [](int p) { return p > 700; }) == 2);
        // later in a chat: the ones before the prompt's end stay but the two oldest
        pos = {2048, 4096, 6144, 8192, 9000, 9500, 9900, 10000};
        answer(pos, 10000, 5000, round);
        for (int p : {6144, 8192, 9000, 9500, 9900, 10000}) CHECK(has(pos, p));
        // NEMO_CKPT=1 and 2
        pos = {700};
        for (int p = 700; p < 3000; p += 128) CHECK(answer_slot(pos, 700) == -1);
        pos = {700, -1};
        for (int p = 828; p < 3000; p += 128) {
            const int i = answer_slot(pos, 700);
            CHECK(i == 1);
            pos[1] = p;
        }
    }
    std::printf(fails ? "%d FAILED\n" : "all ok\n", fails);
    return fails ? 1 : 0;
}
