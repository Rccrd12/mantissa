// tests/moe/read_ahead_test.cpp - what a prompt asks of the model's file ahead of use, and how far the expert cache
// forgets a prompt (include/strata/moe/read_ahead.hpp, file_read.hpp).  Host code only.
#include "strata/moe/file_read.hpp"
#include "strata/moe/read_ahead.hpp"

#include <chrono>
#include <cstdio>
#include <string>
#include <thread>

static int fails = 0;
#define CHECK(x)                                                              \
    do {                                                                      \
        if (!(x)) { std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #x); ++fails; } \
    } while (0)

int main() {
    using namespace strata::moe;
    // a chat message of 30 tokens picks 300 of 512 experts at most, a batch of 2,048 nearly all
    CHECK(!read_layers_whole(300, 512, 75));
    CHECK(read_layers_whole(384, 512, 75));
    CHECK(read_layers_whole(500, 512, 75));
    CHECK(read_layers_whole(1, 512, 0));

    // neighbours in one range, the experts left out in none; the first and the last of the layer
    {
        const uint8_t* base = reinterpret_cast<const uint8_t*>(uintptr_t{1} << 30);
        std::vector<char> want(8, 0);
        std::vector<ByteRange> r;
        expert_ranges(base, 100, want, r);
        CHECK(r.empty());
        for (int e : {0, 1, 3, 6, 7}) want[(size_t) e] = 1;
        expert_ranges(base, 100, want, r);
        CHECK(r.size() == 3);
        CHECK(r[0] == ByteRange(base, 200));
        CHECK(r[1] == ByteRange(base + 300, 100));
        CHECK(r[2] == ByteRange(base + 600, 200));
        expert_ranges(base, 100, std::vector<char>(8, 1), r);   // (added to what is there)
        CHECK(r.size() == 4 && r[3] == ByteRange(base, 800));
        expert_ranges(nullptr, 100, want, r);
        CHECK(r.size() == 4);
        // a layer's, two experts at a time: their ups, their downs; all at once with 0
        const uint8_t* dn = base + 10000;
        r.clear();
        layer_ranges(base, 100, dn, 50, want, 3, r);   // (experts 0 1 3 6 7 in blocks 0-2, 3-5, 6-7)
        CHECK(r.size() == 6);
        CHECK(r[0] == ByteRange(base, 200) && r[1] == ByteRange(dn, 100));
        CHECK(r[2] == ByteRange(base + 300, 100) && r[3] == ByteRange(dn + 150, 50));
        CHECK(r[4] == ByteRange(base + 600, 200) && r[5] == ByteRange(dn + 300, 100));
        r.clear();
        layer_ranges(base, 100, dn, 50, want, 0, r);
        CHECK(r.size() == 6 && r[2] == ByteRange(base + 600, 200) && r[3] == ByteRange(dn, 100));
    }

    // a long prompt's counts shift by 8, as measured at 4K and 16K; a short message leaves the conversation's
    CHECK(prompt_fade_shift(16384, 8) == 8);
    CHECK(prompt_fade_shift(8026, 8) == 8);
    CHECK(prompt_fade_shift(4096, 8) == 8);
    CHECK(prompt_fade_shift(4095, 8) == 7);
    CHECK(prompt_fade_shift(256, 8) == 4);
    CHECK(prompt_fade_shift(36, 8) == 1);
    CHECK(prompt_fade_shift(22, 8) == 0);
    CHECK(prompt_fade_shift(8026, 0) == 0);
    CHECK(prompt_fade_shift(8026, 3) == 3);

    // the queue: a layer once, in order; one gone past is dropped, queued or begun, and can be asked again after
    {
        static const uint8_t mem[4] = {};
        auto range = [&] { return std::vector<ByteRange>{{mem, 4}}; };
        LayerReads q;
        CHECK(!q.ready());
        q.init(4);
        CHECK(q.ready());
        q.push(1, range());
        q.push(1, range());
        q.push(2, range());
        q.push(3, {});   // (nothing to read: not queued)
        CHECK(q.queued(1) && q.queued(2) && !q.queued(3));
        const LayerReads::Job a = q.pop();
        CHECK(a.layer == 1 && a.ranges.size() == 1 && q.wanted(a) && !q.queued(1));
        q.passed(1);
        CHECK(!q.wanted(a));
        q.passed(2);
        CHECK(!q.queued(2));
        q.push(1, range());
        const LayerReads::Job b = q.pop();
        CHECK(b.layer == 1 && q.wanted(b));
        q.push(0, range());
        q.drop_all();
        CHECK(!q.wanted(b) && !q.queued(0));
    }

    // a job handed out in parts, to more threads: every range once, in order; a layer gone past takes the rest with it
    {
        static const uint8_t mem[8] = {};
        LayerReads q;
        q.init(2);
        q.push(0, {{mem, 1}, {mem + 1, 1}, {mem + 2, 1}});
        q.push(1, {{mem + 3, 1}, {mem + 4, 1}, {mem + 5, 1}});
        const LayerReads::Job a = q.pop(2), b = q.pop(2), c = q.pop(2);
        CHECK(a.layer == 0 && a.ranges.size() == 2 && b.layer == 0 && b.ranges.size() == 1 && b.ranges[0].first == mem + 2);
        CHECK(c.layer == 1 && c.ranges.size() == 2 && q.queued(1) && q.wanted(b));
        q.passed(1);
        CHECK(!q.queued(1) && !q.wanted(c));
    }

    // the bytes of a file at an offset, by any thread; none past its end, of a file not opened, or of one that isn't there
    {
        const std::string name = "moe_read_ahead_test.tmp";
        std::vector<uint8_t> data(100000);
        for (size_t i = 0; i < data.size(); ++i) data[i] = (uint8_t) (i * 7 + i / 251);
        std::FILE* f = std::fopen(name.c_str(), "wb");
        CHECK(f != nullptr);
        if (f != nullptr) {
            CHECK(std::fwrite(data.data(), 1, data.size(), f) == data.size());
            std::fclose(f);
        }
        {
            FileReads r;
            std::vector<uint8_t> got(5000);
            CHECK(!r.ready() && !r.read(0, 0, 0, got.data(), 1));
            CHECK(r.open({name}, 2) && r.ready());
            for (int t = 0; t < 2; ++t) {
                CHECK(r.read(t, 0, 12345, got.data(), got.size()));
                CHECK(std::equal(got.begin(), got.end(), data.begin() + 12345));
            }
            CHECK(!r.read(0, 0, data.size() - 10, got.data(), 11));
            CHECK(!r.read(0, 1, 0, got.data(), 1) && !r.read(0, -1, 0, got.data(), 1) && !r.read(2, 0, 0, got.data(), 1));
            CHECK(!r.open({name + ".none"}, 1) && !r.ready());
            CHECK(r.open({name}, 1, true));   // (past the file cache: whole pages, the last one short)
            for (const size_t at : {(size_t) 0, (size_t) 4096, (size_t) 12345, data.size() - got.size()}) {
                CHECK(r.read(0, 0, at, got.data(), got.size()));
                CHECK(std::equal(got.begin(), got.end(), data.begin() + (long) at));
            }
            CHECK(!r.read(0, 0, data.size() - 10, got.data(), 11));
        }
        std::remove(name.c_str());
    }

    // a reader that falls behind: of the layers gone past while it slept it reads none
    {
        static const uint8_t mem[4] = {};
        LayerReads q;
        q.init(3);
        std::atomic<int> read{0}, last{-1};
        for (int l = 0; l < 3; ++l) q.push(l, {{mem, 4}});
        q.passed(0);
        q.passed(1);
        std::thread t([&] {
            const LayerReads::Job j = q.pop();
            for (const ByteRange& r : j.ranges)
                if (q.wanted(j)) { read += (int) r.second; last = j.layer; }
        });
        t.join();
        CHECK(read == 4 && last == 2);
    }
    std::printf(fails ? "%d checks failed\n" : "moe_read_ahead_test: all checks passed\n", fails);
    return fails ? 1 : 0;
}
