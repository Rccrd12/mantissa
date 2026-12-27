// tools/expert_stream_replay.cpp - how fast this PC's disk and RAM would write with a model larger than the RAM, before
// anybody downloads it: the experts a real run picked (a trace) are asked of expert_stream.hpp again, token by token, and
// read from any large file on the same disk.  The rest of a token's work is a pause of --layer-ms a layer.
//
//     cl /O2 /std:c++20 /EHsc /I include tools/expert_stream_replay.cpp
//     g++ -O2 -std=c++20 -pthread -Iinclude tools/expert_stream_replay.cpp
//     expert_stream_replay picks.trace a.gguf [b.gguf ...] [--ram 20] [--layer-ms 0.8] [--ahead 3] [--together 1]
//                          [--threads 8] [--read-kb 16384] [--half-life 32] [--packed] [--cached] [--tokens 512] [--warm 1024]
//
// --ahead N     a layer's N likeliest experts, guessed from the layer before, are read before its router has picked
// --together N  N tokens go through the layers at once, as with a draft model whose guesses are all right: the most it can give
// --packed      an expert's matrices lie side by side in the file, one read for all three
// --cached      reads through the system's file cache, with a file larger than the RAM
//
// The trace (little endian): "MXPK", then int32 layers, experts, picks a token, guesses a token, tokens, matrices; the bytes of
// each matrix, int64 [layer][matrix]; the picks, uint16 [token][layer][pick]; the guesses, uint16 [token][layer][guess], the
// likeliest first, 65535 for none.
#include "strata/moe/expert_stream.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>

using strata::moe::ExpertStream;
using Clock = std::chrono::steady_clock;

int main(int argc, char** argv) {
    std::vector<std::string> args;
    double ram = 20, layer_ms = 0.8;
    int ahead = 3, together = 1, tokens = 512, warm = 1024;
    bool packed = false;
    ExpertStream::Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const auto next = [&] { return i + 1 < argc ? std::atof(argv[++i]) : 0.0; };
        if (a == "--ram") ram = next();
        else if (a == "--layer-ms") layer_ms = next();
        else if (a == "--ahead") ahead = (int) next();
        else if (a == "--together") together = std::max(1, (int) next());
        else if (a == "--threads") o.threads = (int) next();
        else if (a == "--half-life") o.half_life = next();
        else if (a == "--read-kb") o.read = (size_t) next() * 1024;
        else if (a == "--tokens") tokens = (int) next();
        else if (a == "--warm") warm = (int) next();
        else if (a == "--packed") packed = true;
        else if (a == "--cached") o.direct = false;
        else args.push_back(a);
    }
    if (args.size() < 2) { std::fprintf(stderr, "expert_stream_replay picks.trace file [file ...] [options, see the source]\n"); return 1; }
    int32_t h[6] = {};
    std::vector<int64_t> bytes;
    std::vector<uint16_t> picks, guesses;
    {
        std::FILE* f = std::fopen(args[0].c_str(), "rb");
        char magic[4];
        const auto get = [&](void* p, size_t n) { return std::fread(p, 1, n, f) == n; };
        if (!f || !get(magic, 4) || std::memcmp(magic, "MXPK", 4) != 0 || !get(h, sizeof h) || *std::min_element(h, h + 6) < 0) {
            std::fprintf(stderr, "%s is not a trace\n", args[0].c_str());
            return 1;
        }
        bytes.resize((size_t) h[0] * h[5]);
        picks.resize((size_t) h[4] * h[0] * h[2]);
        guesses.resize((size_t) h[4] * h[0] * h[3]);
        if (!get(bytes.data(), bytes.size() * 8) || !get(picks.data(), picks.size() * 2) || !get(guesses.data(), guesses.size() * 2)) {
            std::fprintf(stderr, "%s ends early\n", args[0].c_str());
            return 1;
        }
        std::fclose(f);
    }
    const int L = h[0], E = h[1], K = h[2], G = h[3], M = h[5];
    ahead = std::min(ahead, G);
    warm = std::min(warm, h[4] - 1);
    tokens = std::min(tokens, h[4] - warm);
    // the model's matrices laid out over the files' bytes, from the first one again when they are shorter than the model
    const std::vector<std::string> files(args.begin() + 1, args.end());
    std::vector<uint64_t> size;
    for (const std::string& f : files) {
        std::error_code e;
        size.push_back(std::filesystem::file_size(f, e));
        if (e) { std::fprintf(stderr, "can't open %s\n", f.c_str()); return 1; }
    }
    std::vector<std::vector<ExpertStream::Matrix>> layers((size_t) L);
    uint64_t at = 8192, model = 0;
    int file = 0, rounds = 0;
    for (int l = 0; l < L; ++l) {
        std::vector<size_t> n;
        for (int m = 0; m < M; ++m)
            if (const int64_t b = bytes[(size_t) l * M + m]; b > 0) n.push_back((size_t) b);
        if (packed) n = {std::accumulate(n.begin(), n.end(), (size_t) 0)};
        for (const size_t b : n) {
            for (int tried = 0; at + b * E > size[(size_t) file]; ++tried) {
                if (tried > (int) files.size()) { std::fprintf(stderr, "the files are too small: %.1f GB in one of them at least\n", b * E / 1e9); return 1; }
                file = (file + 1) % (int) files.size();
                rounds += file == 0;
                at = 8192;
            }
            layers[(size_t) l].push_back({file, at, b});
            at += b * E;
            model += b * E;
        }
    }
    o.ram = (size_t) (ram * 1e9);
    ExpertStream s;
    std::string err;
    if (!s.open(files, layers, E, o, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    std::printf("%.1f GB of experts%s, %.1f GB of RAM, %d reads at once%s%s, %d guesses a layer, %d tokens together, %.2f ms a layer\n", model / 1e9,
                rounds ? " (the files are shorter: some places stand for two)" : "", o.ram / 1e9, o.threads, packed ? ", packed" : "",
                o.direct ? "" : ", through the system's cache", ahead, together, layer_ms);
    // the tokens before those timed only count the picks, and the RAM starts with the experts picked most in them
    const auto pick = [&](int t, int l) { return picks.data() + ((size_t) t * L + l) * K; };
    std::vector<int> count((size_t) L * E), order(count.size()), slot((size_t) K * together), want, likely;
    for (int t = 0; t < warm; ++t)
        for (int l = 0; l < L; ++l)
            for (int i = 0; i < K; ++i) ++count[(size_t) l * E + pick(t, l)[i]];
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return count[(size_t) a] > count[(size_t) b]; });
    for (int x : order)
        if (count[(size_t) x] > 0) s.seed(x / E, x % E, count[(size_t) x] * std::exp2(-0.5 * warm / o.half_life));
    size_t filled = 0;
    auto t0 = Clock::now();
    for (int x : order) {
        const int e = x % E;
        filled += (size_t) std::accumulate(bytes.begin() + (std::ptrdiff_t) (x / E) * M, bytes.begin() + (std::ptrdiff_t) (x / E + 1) * M, (int64_t) 0);
        if (count[(size_t) x] == 0 || filled > o.ram * 95 / 100) break;
        s.guess(x / E, &e, 1);
    }
    s.settle();
    for (int l = 0, k = 0; l < L; ++l) s.need(l, &k, 0, &k);   // (these guesses are no longer held)
    const auto since = [](Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); };
    const double fill_s = since(t0);
    std::printf("filled in %.1f s: %zu experts, %.2f GB/s\n", fill_s, s.experts_held(), s.stats().bytes / 1e9 / fill_s);
    s.clear_stats();
    std::vector<double> ms;
    double work = 0;
    t0 = Clock::now();
    for (int t = warm; t + together <= warm + tokens; t += together) {
        const auto t1 = Clock::now();
        for (int l = 0; l < L; ++l) {
            const auto t2 = Clock::now();
            want.clear();
            for (int j = 0; j < together; ++j)
                for (int i = 0; i < K; ++i)
                    if (const int e = pick(t + j, l)[i]; std::find(want.begin(), want.end(), e) == want.end()) want.push_back(e);
            if (!s.need(l, want.data(), (int) want.size(), slot.data())) { std::fprintf(stderr, "no room for a layer's experts\n"); return 1; }
            if (l + 1 < L && ahead > 0) {
                likely.clear();
                for (int g = 0; g < ahead; ++g)
                    for (int j = 0; j < together; ++j)
                        if (const int e = guesses[((size_t) (t + j) * L + l + 1) * G + g]; e < E && std::find(likely.begin(), likely.end(), e) == likely.end())
                            likely.push_back(e);
                s.guess(l + 1, likely.data(), (int) likely.size());
            }
            // (the layer's own work starts once its experts are here; the next layer's guesses are read beside it)
            for (size_t i = 0; i < want.size(); ++i)
                for (int m = 0; m < (int) layers[(size_t) l].size(); ++m)
                    if (!s.wait(slot[i], m)) { std::fprintf(stderr, "a read failed\n"); return 1; }
            const double had = since(t2);
            while (since(t2) < had + layer_ms * 1e-3) std::this_thread::yield();
            work += layer_ms * 1e-3;
            s.release(slot.data(), (int) want.size());
        }
        for (int j = 0; j < together; ++j) s.step();
        ms.push_back(since(t1) * 1e3 / together);
    }
    const double sec = since(t0);
    const auto st = s.stats();
    const double n = (double) ms.size() * together;
    std::sort(ms.begin(), ms.end());
    std::printf("%.2f tokens/s: %.1f ms a token (median %.1f, 95 in 100 under %.1f), %.1f of them the layers' own work\n", n / sec, sec * 1e3 / n,
                ms[ms.size() / 2], ms[ms.size() * 95 / 100], work * 1e3 / n);
    std::printf("a token: %.3f GB from the disk, %.2f GB/s while waiting or working; %.1f of 100 experts here, %.1f on their way\n", st.bytes / 1e9 / n,
                st.bytes / 1e9 / sec, 100.0 * st.here / st.needed, 100.0 * st.coming / st.needed);
    std::printf("guesses: %.1f a token asked, %.1f dropped in time, %.1f read for nothing; %ld slabs moved\n", st.guessed / n, st.dropped / n, st.unused / n,
                st.moved);
    return 0;
}
