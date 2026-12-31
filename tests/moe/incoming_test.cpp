// tests/moe/incoming_test.cpp - experts read from a file into incoming.hpp's slots: the bytes, whoever asks and waits, and
// which slot a new one takes.
#include "strata/moe/incoming.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <random>
#include <thread>

using strata::moe::Incoming;

int main() {
    int fails = 0;
    const auto check = [&](bool ok, const char* what) {
        std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
        fails += !ok;
    };
    // a layer's parts, none, some and all of its experts in the RAM: each part once, a down after its expert's ups
    {
        bool once = true, after = true, kinds = true;
        const int ups = 4, downs = 3;
        for (int ne = 1; ne <= 5; ++ne)
            for (int ready = 0; ready <= ne; ++ready) {
                std::vector<int> up(ne * ups), down(ne * downs);
                for (int it = 0; it < ne * (ups + downs); ++it) {
                    const auto [d, e, part] = strata::moe::lane_order(it, ne, ready, ups, downs);
                    once &= e >= 0 && e < ne && part >= 0 && part < (d ? downs : ups);
                    if (!once) break;
                    ++(d ? down[e * downs + part] : up[e * ups + part]);
                    kinds &= (e < ready) == (it < ready * (ups + downs));
                    if (d) after &= std::count(up.begin() + e * ups, up.begin() + (e + 1) * ups, 1) == ups;
                }
                once &= std::count(up.begin(), up.end(), 1) == ne * ups && std::count(down.begin(), down.end(), 1) == ne * downs;
            }
        check(once, "each part of a layer once");
        check(after, "a down part after its expert's ups");
        check(kinds, "the experts in the RAM first");
    }
    // experts of two matrices, not on a page's start, the last ending with the file
    constexpr int N = 40;
    constexpr size_t UP = 811008 + 96, DN = 700000, HEAD = 12345;
    std::vector<uint8_t> all(HEAD + N * (UP + DN));
    std::mt19937_64 rng(1);
    for (size_t i = 0; i + 8 <= all.size(); i += 8) { const uint64_t v = rng(); std::memcpy(&all[i], &v, 8); }
    const std::string name = (std::filesystem::temp_directory_path() / "mantissa_incoming_test.bin").string();
    if (std::FILE* f = std::fopen(name.c_str(), "wb")) { std::fwrite(all.data(), 1, all.size(), f); std::fclose(f); }
    const auto up = [&](int x) { return Incoming::Matrix{0, HEAD + (uint64_t) x * UP, UP}; };
    const auto dn = [&](int x) { return Incoming::Matrix{0, HEAD + (uint64_t) N * UP + (uint64_t) x * DN, DN}; };
    const auto turn = [](const volatile unsigned*, unsigned) { std::this_thread::yield(); };
    {
        Incoming in;
        check(!in.on() && in.find(3) == -1, "nothing before open");
        check(in.open({name}, 6, UP + DN), "open");
        // threads that ask for the pieces and wait for parts of them, as the lane's
        bool same = true, last = true;
        std::vector<std::thread> none;
        for (int round = 0; round < 60; ++round) {
            const int n = 1 + (int) (rng() % 4);
            std::vector<int> x, slot;
            while ((int) x.size() < n) {
                const int e = round == 7 && x.empty() ? N - 1 : (int) (rng() % N);
                if (std::find(x.begin(), x.end(), e) != x.end()) continue;
                x.push_back(e);
                int k = in.find(e);
                if (k < 0) k = in.place(e, up(e), dn(e));
                else in.needed(k);
                last &= k >= 0;
                if (k < 0) return 1;
                in.hold(k, 1);
                slot.push_back(k);
            }
            std::atomic<int> at{0};
            std::atomic<bool> ok{true};
            std::vector<std::thread> th;
            for (int t = 0; t < 4; ++t)
                th.emplace_back([&, t] {
                    if (t < 2)   // (the others find some of it not asked for yet)
                        for (int j = 0; j < n; ++j)
                            for (int p = 0; p < in.pieces(slot[j]); ++p) in.ask(slot[j], p);
                    for (int i; (i = at.fetch_add(1)) < n * 32;) {
                        const int j = i / 32, m = i % 32 / 16, part = i % 16;
                        const size_t all_n = m ? DN : UP, step = all_n / 16, a = part * step, z = part == 15 ? all_n : a + step;
                        const uint8_t* got = in.wait(slot[j], m, a, z - a, turn);
                        const auto w = m ? dn(x[j]) : up(x[j]);
                        if (!got || std::memcmp(got, all.data() + w.at + a, z - a) != 0) ok = false;
                    }
                });
            for (auto& t : th) t.join();
            for (int k : slot) in.hold(k, -1);
            same &= ok.load();
        }
        check(same, "the file's bytes, whichever thread asked");
        check(last, "a slot for each");
        // the slot nobody needed for longest, never a held one
        int k[6];
        for (int i = 0; i < 6; ++i) k[i] = in.place(i, up(i), dn(i));
        in.needed(k[0]);
        check(in.place(10, up(10), dn(10)) == k[1] && in.find(1) == -1 && in.find(10) == k[1], "the one unused for longest goes");
        in.hold(k[2], 1);
        check(in.place(11, up(11), dn(11)) == k[3], "a held one stays");
        for (int i : {0, 1, 3, 4, 5}) in.hold(k[i], 1);
        check(in.place(12, up(12), dn(12)) == -1, "none when all are held");
        in.hold(k[4], -1);
        check(in.place(12, up(12), dn(12)) == k[4], "until one isn't");
        in.hold(k[4], 1);
        // (nobody asked for its pieces: the first to wait does)
        const uint8_t* got = in.wait(k[4], 1, 0, DN, turn);
        check(got && std::memcmp(got, all.data() + dn(12).at, DN) == 0, "a wait asks for what nobody did");
        // past the file's end
        check(in.place(13, up(13), {0, all.size() + 8192, DN}) == -1, "all held or in use again");
        in.hold(k[5], -1);
        const int bad = in.place(13, up(13), {0, all.size() + 8192, DN});
        check(bad == k[5] && in.wait(bad, 1, 0, DN, turn) == nullptr && in.wait(bad, 0, 0, UP, turn) != nullptr, "nullptr past the file's end");
        check(in.place(14, up(14), {0, 0, UP + DN}) == -1, "none for an expert too large");
    }
    // a matrix a read, and the file opened again once what was on its way has arrived
    {
        Incoming in;
        check(in.open({name}, 4, UP + DN, UP + DN), "open for whole matrices");
        bool same = true;
        for (int x : {0, 1, N - 1, 7, 8}) {
            if (x == 7) check(in.again({name}), "open again");
            const int k = in.place(x, up(x), dn(x));
            same &= k >= 0 && in.pieces(k) == 2;
            if (k < 0) return 1;
            const uint8_t *u = in.wait(k, 0, 0, UP, turn), *d = in.wait(k, 1, 0, DN, turn);
            same &= u && d && std::memcmp(u, all.data() + up(x).at, UP) == 0 && std::memcmp(d, all.data() + dn(x).at, DN) == 0;
        }
        check(same, "whole matrices, before and after");
        check(!in.again({name + ".none"}), "not again without the file");
    }
    {
        Incoming in;
        check(!in.open({name + ".none"}, 4, UP + DN) && !in.on(), "no file, nothing on");
    }
    std::filesystem::remove(name);
    std::printf(fails ? "%d failed\n" : "all ok\n", fails);
    return fails != 0;
}
