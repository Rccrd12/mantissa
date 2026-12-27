// tests/nemochonk_pick_counts_test.cpp - src/nemochonk/pick_counts.hpp.
#include "pick_counts.hpp"

#include <cstdio>

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::printf("%s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

int main() {
    using V = std::vector<char>;
    const int U = 3, TOOLS = 5;
    // the system prompt, then a question; a second one after an answer, the tools before it
    CHECK(nemo::aside_tokens({1, 9, 9, U, 8, 4}, U, TOOLS) == (V{1, 1, 1, 0, 0, 0}));
    CHECK(nemo::aside_tokens({1, 9, U, 8, 4, 7, 2, TOOLS, 9, 9, 6, U, 8, 4}, U, TOOLS) == (V{1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0}));
    CHECK(nemo::aside_tokens({1, TOOLS, 9, U, 8}, U, TOOLS) == (V{1, 1, 1, 0, 0}));
    // no question in it, or a vocabulary without the tokens: every token counts
    CHECK(nemo::aside_tokens({1, 9, TOOLS, 9}, U, TOOLS) == V(4, 0));
    CHECK(nemo::aside_tokens({1, 9, U, 9}, -1, -1) == V(4, 0));
    CHECK(nemo::aside_tokens({1, 9, U, 9, 5}, U, -1) == (V{1, 1, 0, 0, 0}));
    CHECK(nemo::aside_tokens({}, U, TOOLS).empty());

    const std::vector<uint32_t> seen{600, 300, 100, 0};
    std::vector<uint32_t> out(4, 7);
    nemo::known_picks(seen.data(), 4, 100, 64, out.data());   // (as if it were 100 picks)
    CHECK((out == std::vector<uint32_t>{3840, 1920, 640, 0}));
    nemo::known_picks(seen.data(), 4, 5000, 64, out.data());  // (what little is known isn't worth more than it is)
    CHECK((out == std::vector<uint32_t>{38400, 19200, 6400, 0}));
    nemo::known_picks(seen.data(), 4, 10, 1, out.data());
    CHECK((out == std::vector<uint32_t>{6, 3, 1, 0}));
    const std::vector<uint32_t> none(4, 0), much(4, 4000000000u);
    nemo::known_picks(none.data(), 4, 100, 64, out.data());
    CHECK(out == none);
    nemo::known_picks(much.data(), 4, 10240, 64, out.data());
    CHECK((out == std::vector<uint32_t>(4, 163840)));
    std::printf("nemochonk_pick_counts_test: %s\n", failed ? "FAILED" : "ok");
    return failed != 0;
}
