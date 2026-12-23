// tests/moe/expert_tier_test.cpp - the RAM tier (include/strata/moe/expert_tier.hpp) on a synthetic file: an expert's two
// matrices byte for byte whatever their offsets, which slot is given away, the reads that fail.  Host code only.
#include "strata/moe/expert_tier.hpp"

#include <cstdio>
#include <string>
#include <vector>

static int fails = 0;
#define CHECK(x)                                                              \
    do {                                                                      \
        if (!(x)) { std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #x); ++fails; } \
    } while (0)

using strata::moe::ExpertTier;

// layers 0 and 2 have experts, 1 is dense; sizes and offsets that are no multiple of 4 KB, the last matrix ending the file
constexpr int N_EXPERT = 64;
constexpr size_t UP = 10000, DN = 5000;
struct File {
    std::string name = "moe_expert_tier_test.tmp";
    std::vector<uint8_t> data;
    std::vector<ExpertTier::LayerInfo> layers;
    File() : data(777 + 2 * (N_EXPERT * (UP + DN) + 123)), layers(3) {
        for (size_t i = 0; i < data.size(); ++i) data[i] = (uint8_t) (i * 7 + i / 251 + i / 65521);
        size_t at = 777;
        for (int l : {0, 2}) {
            ExpertTier::LayerInfo& li = layers[(size_t) l];
            li.file = 0;
            li.up_bytes = UP;
            li.dn_bytes = DN;
            li.up_off = at;
            li.dn_off = at + N_EXPERT * UP + 123;
            li.map_up = data.data() + li.up_off;
            li.map_dn = data.data() + li.dn_off;
            at = li.dn_off + N_EXPERT * DN;
        }
        CHECK(at == data.size());
        std::FILE* f = std::fopen(name.c_str(), "wb");
        CHECK(f != nullptr);
        if (f != nullptr) {
            CHECK(std::fwrite(data.data(), 1, data.size(), f) == data.size());
            std::fclose(f);
        }
    }
    ~File() { std::remove(name.c_str()); }
    File(const File&) = delete;
    File& operator=(const File&) = delete;
};

static bool right(ExpertTier& t, const File& f, int s, int l, int e) {
    const ExpertTier::LayerInfo& li = f.layers[(size_t) l];
    return std::memcmp(t.up(s), li.map_up + (size_t) e * UP, UP) == 0 && std::memcmp(t.dn(s), li.map_dn + (size_t) e * DN, DN) == 0;
}
// experts wanted in one round, read and checked; how many got a slot
static int round_of(ExpertTier& t, const File& f, int l, int e0, int n, ExpertTier::Prio p) {
    std::vector<int> ups, dns, s((size_t) n);
    t.begin();
    for (int i = 0; i < n; ++i) s[(size_t) i] = t.want(l, e0 + i, p, ups, dns);
    t.submit(ups, dns, p);
    int got = 0;
    for (int i = 0; i < n; ++i)
        if (s[(size_t) i] >= 0) {
            CHECK(right(t, f, s[(size_t) i], l, e0 + i));
            ++got;
        }
    return got;
}

int main() {
    File f;
    // (a slot: each matrix rounded out to 4 KB, and 4 KB more for where it starts)
    constexpr size_t SLOT = (12288 + 4096) + (8192 + 4096);

    // room for every expert: each one's bytes, read once and found after
    for (size_t chunk : {(size_t) 4096, (size_t) 1 << 20}) {
        ExpertTier t;
        CHECK(!t.on() && !t.has(0));
        CHECK(t.init(SLOT * 1000, {f.name}, f.layers, N_EXPERT, 4, chunk));
        CHECK(t.on() && t.has(0) && !t.has(1) && t.has(2) && !t.has(3) && !t.has(-1));
        CHECK(t.slots() == 2 * N_EXPERT + 1);   // (no more than there are experts, but for one)
        CHECK(t.bytes() == (size_t) t.slots() * SLOT);
        for (int l : {0, 2}) CHECK(round_of(t, f, l, 0, N_EXPERT, ExpertTier::Now) == N_EXPERT);
        CHECK(t.misses_ == 2 * N_EXPERT && t.hits_ == 0 && t.rd_fail == 0);
        const long long read = t.rd_bytes;
        for (int l : {0, 2}) CHECK(round_of(t, f, l, 0, N_EXPERT, ExpertTier::Now) == N_EXPERT);
        CHECK(t.misses_ == 2 * N_EXPERT && t.hits_ == 2 * N_EXPERT && t.rd_bytes == read);
    }

    // 64 slots at least; fewer, or no layer with experts, and the tier stays off
    {
        ExpertTier a, b;
        CHECK(!a.init(SLOT * 63, {f.name}, f.layers, N_EXPERT, 1, 4096) && !a.on());
        CHECK(!b.init(SLOT * 100, {f.name}, std::vector<ExpertTier::LayerInfo>(3), N_EXPERT, 1, 4096) && !b.on());
    }

    // 64 slots for 128 experts: warming takes only free ones, what a round wants stays for that round, a pinned slot stays
    {
        ExpertTier t;
        CHECK(t.init(SLOT * 64, {f.name}, f.layers, N_EXPERT, 3, 4096) && t.slots() == 64);
        CHECK(round_of(t, f, 0, 0, 60, ExpertTier::Later) == 60);
        CHECK(t.misses_ == 0 && t.guessed_ == 0);   // (warming counts as neither)
        CHECK(round_of(t, f, 0, 60, 4, ExpertTier::Soon) == 4 && t.guessed_ == 4);
        CHECK(round_of(t, f, 2, 0, 1, ExpertTier::Later) == 0);
        const int pinned = t.ready_slot(0, 5);
        CHECK(pinned >= 0 && t.ready_slot(2, 5) == -1);
        // every slot but the pinned one goes to the other layer, and in the same round none is left for a 64th
        CHECK(round_of(t, f, 2, 0, N_EXPERT, ExpertTier::Now) == 63);
        CHECK(t.ready_slot(0, 5) == pinned && right(t, f, pinned, 0, 5) && t.ready_slot(0, 6) == -1);
        t.unpin(pinned);
        t.unpin(pinned);
        // the least recently wanted goes first: of the layer just read, the ones wanted again stay
        CHECK(round_of(t, f, 2, 0, 32, ExpertTier::Now) == 32);
        CHECK(t.hits_ == 32);
        for (int k = 0; k < 40; ++k) CHECK(round_of(t, f, k % 2 ? 0 : 2, (k * 11) % 40, 24, ExpertTier::Now) == 24);
    }

    // a file that doesn't open: the same bytes from the mapping, each failed read counted
    {
        ExpertTier t;
        CHECK(t.init(SLOT * 1000, {f.name + ".none"}, f.layers, N_EXPERT, 2, 4096));
        CHECK(round_of(t, f, 0, 0, 8, ExpertTier::Now) == 8);
        CHECK(t.rd_fail > 0);
        CHECK(std::string(t.how()) == "buffered");
    }
    std::printf(fails ? "%d checks failed\n" : "moe_expert_tier_test: all checks passed\n", fails);
    return fails ? 1 : 0;
}
