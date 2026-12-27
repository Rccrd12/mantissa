// tests/nemochonk_slot_plan_test.cpp - slot_plan.hpp: places for experts of several sizes.
#include "slot_plan.hpp"

#include <cstdio>
#include <numeric>

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::printf("FAILED %s:%d %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

int main() {
    // 28 layers: 4 large ones, 16 middle ones (two sizes almost the same), 8 small ones
    std::vector<size_t> layers;
    for (int i = 0; i < 28; ++i) layers.push_back(i < 4 ? 2000000 : i < 12 ? 1700000 : i < 20 ? 1690000 : 1300100);
    const auto one = nemo::place_sizes(layers, false);
    CHECK(one.bytes.size() == 1 && one.bytes[0] == (2000000 + 255) / 256 * 256);
    CHECK(std::all_of(one.of.begin(), one.of.end(), [](int c) { return c == 0; }));
    const auto p = nemo::place_sizes(layers, true);
    CHECK(p.bytes.size() == 3);
    for (size_t i = 0; i < layers.size(); ++i) {
        CHECK(p.bytes[p.of[i]] >= layers[i] && p.bytes[p.of[i]] % 256 == 0);
        CHECK(p.of[i] + 1 == (int) p.bytes.size() || p.bytes[p.of[i] + 1] < layers[i]);   // (the smallest class that holds it)
    }
    CHECK(std::abs(std::accumulate(p.share.begin(), p.share.end(), 0.0) - 1.0) < 1e-9);

    const size_t room = (size_t) 3 << 30;
    const auto all = nemo::deal_places(p, room), same = nemo::deal_places(one, room);
    CHECK(same.n() == (int) (room / one.bytes[0]));
    CHECK(all.n() > same.n() * 118 / 100);
    CHECK(all.at.back() <= room && room - all.at.back() < p.bytes[0]);
    CHECK((int) all.at.size() == all.n() + 1);
    std::vector<int> n(3, 0);
    for (int i = 0; i < all.n(); ++i) {
        CHECK(all.at[i + 1] - all.at[i] == p.bytes[all.cls[i]]);
        ++n[all.cls[i]];
    }
    for (int c = 0; c < 3; ++c) CHECK(std::abs(n[c] - p.share[c] * all.n()) <= 1.0);
    // the last places: enough bytes, not one place too many, every class among them
    for (size_t need : {(size_t) 1, (size_t) 1700000, (size_t) 400000000}) {
        const int first = all.tail(need);
        CHECK(first >= 0 && all.at.back() - all.at[first] >= need && all.at.back() - all.at[first + 1] < need);
    }
    std::vector<int> last(3, 0);
    for (int i = all.tail(400000000); i < all.n(); ++i) ++last[all.cls[i]];
    CHECK(last[0] > 0 && last[1] > last[2] && last[2] > last[0]);
    CHECK(all.tail(room + 1) == -1);
    CHECK(all.tail(all.at.back()) == 0);
    CHECK(nemo::deal_places(p, room, 10).n() == 10);
    CHECK(nemo::deal_places(p, 1000).n() == 0 && nemo::deal_places(p, 1000).tail(1) == -1);
    std::printf("nemochonk_slot_plan_test: %s\n", failed ? "FAILED" : "ok");
    return failed != 0;
}
