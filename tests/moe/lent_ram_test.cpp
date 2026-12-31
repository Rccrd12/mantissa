// lent_ram.hpp: the pages lent are nobody else's, and what comes back is what was there (or known to be lost)
#include "strata/moe/lent_ram.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>

using strata::moe::LentRam;

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); std::exit(1); } } while (0)

int main() {
    // the whole pages alone, and not the first bytes, which a reader of what comes before may load
    uint8_t* const at = (uint8_t*) (uintptr_t) (LentRam::PAGE * 100);
    CHECK(LentRam::pages(at, 3 * LentRam::PAGE).p == at + LentRam::PAGE);
    CHECK(LentRam::pages(at, 3 * LentRam::PAGE).n == 2 * LentRam::PAGE);
    CHECK(LentRam::pages(at + 256, 3 * LentRam::PAGE).p == at + LentRam::PAGE);
    CHECK(LentRam::pages(at + 256, 3 * LentRam::PAGE).n == 2 * LentRam::PAGE);
    CHECK(LentRam::pages(at + LentRam::PAGE - 64, 2 * LentRam::PAGE).p == at + LentRam::PAGE);
    CHECK(LentRam::pages(at + LentRam::PAGE - 63, 2 * LentRam::PAGE).p == at + 2 * LentRam::PAGE);
    CHECK(LentRam::pages(at + 100, LentRam::PAGE).n == 0);

    constexpr size_t EACH = 700 * 1024 + 256, N = 6;
    uint8_t* room = LentRam::take(EACH * N + LentRam::PAST);
    CHECK(room != nullptr);
    const auto byte = [](size_t i, size_t o) { return (uint8_t) (i * 37 + o * 11 + (o >> 12)); };
    for (size_t i = 0; i < N; ++i)
        for (size_t o = 0; o < EACH; ++o) room[i * EACH + o] = byte(i, o);
    int lost = 0;
    for (int turn = 0; turn < 3; ++turn) {
        for (size_t i = 0; i < N; i += 2) CHECK(LentRam::lend(room + i * EACH, EACH));
        for (size_t i = 1; i < N; i += 2)   // (the others can be read, and a little past their end)
            for (size_t o = 0; o < EACH + (i + 1 < N ? LentRam::PAST : 0); ++o)
                CHECK(room[i * EACH + o] == (o < EACH ? byte(i, o) : byte(i + 1, o - EACH)));
        for (size_t i = 0; i < N; i += 2) {
            const bool there = LentRam::back(room + i * EACH, EACH);
            lost += !there;
            for (size_t o = 0; there && o < EACH; ++o) CHECK(room[i * EACH + o] == byte(i, o));
            for (size_t o = 0; o < EACH; ++o) room[i * EACH + o] = byte(i, o);   // (written again either way)
        }
    }
    LentRam::reads_go_first();
    LentRam::give(room, EACH * N + LentRam::PAST);
    std::printf("lent_ram_test: ok (%s, %d of 9 lost)\n", LentRam::can() ? "the system takes them" : "here nobody takes them", lost);
    return 0;
}
