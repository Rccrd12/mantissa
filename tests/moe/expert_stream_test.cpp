// tests/moe/expert_stream_test.cpp - expert_stream.hpp: the file's bytes whichever way an expert comes in, who stays in the
// RAM, what a guess costs, and the RAM's parts going from one size of experts to another.
#include "strata/moe/expert_stream.hpp"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <random>

using strata::moe::ExpertStream;

int main() {
    int fails = 0;
    const auto check = [&](bool ok, const char* what) {
        std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
        fails += !ok;
    };
    // 6 layers of 40 experts of three matrices, in two files, none on a page's start: layers 0-3 of one size, 5 of another,
    // 4 without experts.  The last matrix ends with its file
    constexpr int L = 6, E = 40;
    std::vector<std::vector<ExpertStream::Matrix>> layers(L);
    size_t size[2] = {12345, 777};
    for (int l = 0; l < L; ++l) {
        if (l == 4) continue;
        const size_t gu = l == 5 ? 30000 : 16200, dn = l == 5 ? 50000 : 22500;
        for (size_t n : {gu, gu, dn}) {
            layers[l].push_back({l % 2, size[l % 2], n});
            size[l % 2] += n * E;
        }
    }
    std::vector<uint8_t> all[2];
    std::vector<std::string> files;
    std::mt19937_64 rng(1);
    for (int f = 0; f < 2; ++f) {
        all[f].resize(size[f]);
        for (size_t i = 0; i < size[f]; ++i) all[f][i] = (uint8_t) rng();
        files.push_back((std::filesystem::temp_directory_path() / ("mantissa_expert_stream_test" + std::to_string(f) + ".bin")).string());
        if (std::FILE* o = std::fopen(files[f].c_str(), "wb")) { std::fwrite(all[f].data(), 1, size[f], o); std::fclose(o); }
    }
    const auto right = [&](ExpertStream& s, int l, int e, int slot) {
        for (int m = 0; m < 3; ++m) {
            const auto& w = layers[l][m];
            const uint8_t* got = s.wait(slot, m);
            if (!got || std::memcmp(got, all[w.file].data() + w.at + e * w.n, w.n) != 0) return false;
        }
        return true;
    };
    ExpertStream::Options o;
    o.slab = 1 << 20;
    o.ram = 6 << 20;       // (some 85 of the 200)
    o.read = 16384;
    o.threads = 4;
    std::string err;
    {
        ExpertStream s;
        check(!s.on(), "nothing before open");
        check(s.open(files, layers, E, o, err) && s.on(), "open");
        // tokens whose picks favour some experts, half of the next layer's guessed, the rest of the guesses wrong
        bool same = true, room = true;
        for (int t = 0; t < 400; ++t) {
            int pick[L][4];
            for (int l = 0; l < L; ++l)
                for (int i = 0; i < 4; ++i)
                    for (bool again = true; again;) {
                        pick[l][i] = (int) (rng() % 3 ? rng() % 8 : rng() % E);
                        again = std::find(pick[l], pick[l] + i, pick[l][i]) != pick[l] + i;
                    }
            for (int l = 0; l < L; ++l) {
                if (l == 4) continue;
                const int next = l == 3 ? 5 : l + 1;
                int slot[4];
                if (!s.need(l, pick[l], 4, slot)) { room = false; break; }
                if (next < L) {
                    const int g[4] = {pick[next][0], pick[next][1], (int) (rng() % E), (int) (rng() % E)};
                    s.guess(next, g, 4);
                }
                std::vector<std::thread> th;
                std::atomic<bool> ok{true};
                for (int i = 0; i < 4; ++i) th.emplace_back([&, i] { if (!right(s, l, pick[l][i], slot[i])) ok = false; });
                for (auto& x : th) x.join();
                same &= ok.load();
                s.release(slot, 4);
            }
            s.step();
        }
        const auto st = s.stats();
        check(room, "room for every token");
        check(same, "the files' bytes, needed or guessed");
        check(st.needed == 400 * 5 * 4 && st.here > st.needed / 2, "the experts picked often are here");
        check(st.guessed > 0 && st.coming + st.here + st.dropped + st.unused >= st.guessed, "every guess answered");
        std::printf("     %ld needed, %ld here, %ld coming, %ld guessed, %ld dropped, %ld unused, %ld slabs moved, %.1f MB\n", st.needed,
                    st.here, st.coming, st.guessed, st.dropped, st.unused, st.moved, (double) st.bytes / 1e6);
    }
    {
        ExpertStream s;
        check(s.open(files, layers, E, o, err), "open again");
        // four experts of layer 0 picked at every token stay, whatever else passes through
        const int own[4] = {1, 2, 3, 4};
        int slot[4];
        bool stay = true;
        for (int t = 0; t < 60; ++t) {
            const long before = s.stats().here;
            stay &= s.need(0, own, 4, slot);
            for (int k : slot) s.wait(k, 0);
            s.release(slot, 4);
            if (t > 1) stay &= s.stats().here == before + 4;   // (in the first token every expert has one pick)
            for (int l : {1, 2, 3})
                for (int i = 0; i < 5; ++i) {
                    int one[4] = {(t * 20 + i * 4) % E, (t * 20 + i * 4 + 1) % E, (t * 20 + i * 4 + 2) % E, (t * 20 + i * 4 + 3) % E}, k[4];
                    stay &= s.need(l, one, 4, k);
                    for (int j : k) s.wait(j, 2);
                    s.release(k, 4);
                }
            s.step();
        }
        check(stay, "the experts picked most stay");
        // only layer 5 from here on: the others' RAM goes to it, and all of its experts fit
        for (int t = 0; t < 6000 && s.stats().moved < 3; ++t) {
            int one[4], k[4];
            for (int j = 0; j < 4; ++j) one[j] = (t * 4 + j) % E;
            if (!s.need(5, one, 4, k)) { check(false, "room for layer 5"); break; }
            for (int j : k) s.wait(j, 0);
            s.release(k, 4);
            s.step();
        }
        check(s.stats().moved >= 3, "the RAM follows the picks from one size to the other");
        bool bytes = true;
        for (int e = 0; e < E; ++e) {
            int k;
            bytes &= s.need(5, &e, 1, &k) && right(s, 5, e, k);
            s.release(&k, 1);
        }
        check(bytes, "and holds the right bytes after");
    }
    {   // experts held can't go
        ExpertStream s;
        ExpertStream::Options few = o;
        few.ram = 2 << 20;
        check(s.open(files, layers, E, few, err), "open with little RAM");
        std::vector<int> e(E), slot(E);
        std::iota(e.begin(), e.end(), 0);
        check(!s.need(0, e.data(), E, slot.data()), "more than there is room for");
        check(s.need(0, e.data(), 4, slot.data()), "a layer's few after that");
        const uint8_t* first = s.wait(slot[0], 0);
        std::vector<int> g(E - 4);
        std::iota(g.begin(), g.end(), 4);
        s.guess(1, g.data(), E - 4);         // (as many as fit)
        check(s.wait(slot[0], 0) == first && right(s, 0, 0, slot[0]) && right(s, 0, 3, slot[3]), "a guess never takes a held one's place");
        s.release(slot.data(), 4);
        int k[4];
        check(s.need(1, g.data(), 4, k) && right(s, 1, g[0], k[0]) && right(s, 1, g[3], k[3]), "guesses that came true");
        s.release(k, 4);
        check(s.need(2, e.data(), 4, k) && right(s, 2, 1, k[1]), "the others' room is free again");
        s.release(k, 4);
    }
    {   // a matrix past its file's end, no RAM, no file
        ExpertStream s;
        auto bad = layers;
        bad[3][2].at = size[1];
        check(s.open(files, bad, E, o, err), "open with a matrix past the end");
        int e = 7, k;
        check(s.need(3, &e, 1, &k) && s.wait(k, 0) == nullptr, "nullptr for an expert that can't be read");
        s.release(&k, 1);
        e = 8;
        check(s.need(2, &e, 1, &k) && right(s, 2, 8, k), "the others can");
        s.release(&k, 1);
        ExpertStream::Options none = o;
        none.ram = 1 << 20;
        check(!s.open(files, layers, E, none, err) && !err.empty(), "too little RAM is said");
        check(!s.open({files[0], files[1] + ".no"}, layers, E, o, err) && !s.on(), "a missing file is said");
    }
    for (const std::string& f : files) std::filesystem::remove(f);
    std::printf(fails ? "%d FAILED\n" : "all passed\n", fails);
    return fails != 0;
}
