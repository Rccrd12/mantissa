// tests/platform/chat_file_test.cpp - a conversation saved and read back (include/strata/platform/chat_file.hpp): the rows
// and the parts as they were, only what changed written again, and no file used that is not whole or not this model's.
// Host code only.  chat_file_test bench <file> <GB>: how fast this disk saves one and brings it back.
#include "strata/platform/chat_file.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

using namespace strata::platform;
namespace fs = std::filesystem;

static int bad = 0;
#define CHECK(x) do { if (!(x)) { std::printf("FAILED line %d: %s\n", __LINE__, #x); ++bad; } } while (0)

// a made-up engine: three arrays (a K of 40 bytes a token, a V of 24, keys of 512 for every 4 tokens), each row told by
// its position and the token there, and a state of 100,003 bytes told by the tokens before it
struct Engine {
    ChatFormat f;
    std::vector<std::vector<uint8_t>> a;
    std::vector<int32_t> ids;
    int copied = 0;                                    // rows asked of it by a save
    Engine() {
        f.print = "test 1 model.gguf:1:2 fp16";
        f.streams = {{40, 1}, {24, 1}, {512, 4}};
        a.resize(3);
    }
    static uint8_t cell(size_t s, int64_t row, int64_t i, uint64_t mix) {
        return (uint8_t) ((uint64_t) row * 31 + (uint64_t) i * 7 + s * 101 + mix * 13);
    }
    void run(const std::vector<int32_t>& t) {          // reads these tokens: rows for them
        ids = t;
        for (size_t s = 0; s < 3; ++s) {
            const int64_t step = f.streams[s].step, b = (int64_t) f.streams[s].bytes, n = ((int64_t) t.size() + step - 1) / step;
            a[s].assign((size_t) (n * b), 0);
            for (int64_t r = 0; r < n; ++r)
                for (int64_t i = 0; i < b; ++i) a[s][(size_t) (r * b + i)] = cell(s, r, i, (uint64_t) t[(size_t) (r * step)]);
        }
    }
    static std::vector<uint8_t> state(const std::vector<int32_t>& t, size_t L) {
        std::vector<uint8_t> v(100003);
        uint64_t h = 7;
        for (size_t i = 0; i < L; ++i) h = h * 1000003 + (uint64_t) t[i];
        for (size_t i = 0; i < v.size(); ++i) v[i] = (uint8_t) (h >> (i % 57)) ^ (uint8_t) i;
        return v;
    }
    ChatSave save(const std::vector<std::vector<uint8_t>>& parts, const std::vector<int64_t>& at) {
        ChatSave s;
        s.ids = ids;
        for (size_t i = 0; i < parts.size(); ++i) s.parts.push_back({at[i], (uint32_t) i, parts[i].size(), parts[i].data()});
        copied = 0;
        s.rows = [this](size_t k, int64_t row, int64_t n, void* dst) {
            std::memcpy(dst, a[k].data() + (size_t) row * f.streams[k].bytes, (size_t) n * f.streams[k].bytes);
            copied += (int) n;
            return true;
        };
        return s;
    }
};

static std::vector<int32_t> tokens(size_t n, uint32_t seed) {
    std::mt19937 r(seed);
    std::vector<int32_t> t(n);
    for (int32_t& x : t) x = (int32_t) (r() % 150000);
    return t;
}

// what the file holds is what the engine held, from token `from` on
static void same(const std::string& path, Engine& e, int64_t from) {
    ChatFile c;
    std::string err;
    CHECK(c.open(path, e.f, err));
    CHECK(c.ids() == e.ids);
    std::vector<std::vector<uint8_t>> b(3);
    for (size_t s = 0; s < 3; ++s) b[s].assign(e.a[s].size(), 0);
    int64_t lowest = INT64_MAX;
    CHECK(c.rows(from, [&](size_t s, int64_t row, int64_t n, const void* src) {
        const size_t w = (size_t) e.f.streams[s].bytes;
        CHECK((size_t) (row + n) * w <= b[s].size());
        std::memcpy(b[s].data() + (size_t) row * w, src, (size_t) n * w);
        if (s == 0) lowest = std::min(lowest, row);
        return true;
    }, err));
    CHECK(from >= (int64_t) e.ids.size() || lowest == from);
    for (size_t s = 0; s < 3 && from < (int64_t) e.ids.size(); ++s) {   // (all of it there already: nothing comes)
        const size_t at = (size_t) (from / e.f.streams[s].step) * (size_t) e.f.streams[s].bytes;
        CHECK(at >= b[s].size() || std::memcmp(b[s].data() + at, e.a[s].data() + at, b[s].size() - at) == 0);
    }
    for (size_t i = 0; i < c.parts().size(); ++i) {
        std::vector<uint8_t> p((size_t) c.parts()[i].bytes);
        CHECK(c.part(i, p.data(), err));
        CHECK(p == Engine::state(e.ids, (size_t) c.parts()[i].tokens));
    }
}

static ChatSaveResult put(const std::string& path, Engine& e, ChatSaved& out, std::string& err) {
    const std::vector<int64_t> at = {(int64_t) e.ids.size(), (int64_t) e.ids.size() / 2};
    const std::vector<std::vector<uint8_t>> parts = {Engine::state(e.ids, (size_t) at[0]), Engine::state(e.ids, (size_t) at[1])};
    return chat_save(path, e.f, e.save(parts, at), out, err);
}

static void flip(const std::string& path, uint64_t at) {
    std::fstream f(path, std::ios::in | std::ios::out | std::ios::binary);
    char c = 0;
    CHECK(f.is_open());
    f.seekg((std::streamoff) at);
    f.read(&c, 1);
    c = (char) (c ^ 4);
    f.seekp((std::streamoff) at);
    f.write(&c, 1);
}

static int bench(const std::string& path, double gb) {
    // Mistral 5 Nano's arrays: eight layers of 1,152 bytes a token... what counts here is their sum, 11,520 a token
    ChatFormat f;
    f.print = "bench";
    for (int i = 0; i < 27; ++i) f.streams.push_back({i % 3 == 2 ? 256u : 512u, 1});
    const int64_t L = (int64_t) (gb * 1e9 / 11520);
    std::vector<uint8_t> rows((size_t) 1024 * 512);
    std::mt19937_64 r(1);
    for (size_t i = 0; i + 8 <= rows.size(); i += 8) { const uint64_t v = r(); std::memcpy(rows.data() + i, &v, 8); }
    std::vector<uint8_t> state((size_t) 31700000, 3);
    ChatSave s;
    s.ids.assign((size_t) L, 5);
    s.parts = {{L, 0, state.size(), state.data()}, {L - 1, 0, state.size(), state.data()}};
    s.rows = [&](size_t k, int64_t, int64_t n, void* dst) { std::memcpy(dst, rows.data(), (size_t) n * f.streams[k].bytes); return true; };
    const auto now = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    ChatSaved out;
    std::string err;
    std::error_code ec;
    fs::remove(path, ec);
    double t = now();
    if (chat_save(path, f, s, out, err) != ChatSaveResult::saved) { std::printf("not saved: %s\n", err.c_str()); return 1; }
    double d = now() - t;
    std::printf("%lld tokens, %.0f MB: saved in %.3f s (%.2f GB/s)\n", (long long) L, (double) out.bytes / 1e6, d, (double) out.written / 1e9 / d);
    s.ids.insert(s.ids.end(), 500, 6);
    t = now();
    if (chat_save(path, f, s, out, err) != ChatSaveResult::saved) { std::printf("not saved: %s\n", err.c_str()); return 1; }
    std::printf("500 tokens more: saved in %.3f s (%.0f MB written)\n", now() - t, (double) out.written / 1e6);
    for (int k = 0; k < 3; ++k) {
        ChatFile c;
        uint64_t n = 0;
        t = now();
        bool ok = c.open(path, f, err) && c.rows(0, [&](size_t i, int64_t, int64_t m, const void*) { n += (uint64_t) m * f.streams[i].bytes; return true; }, err);
        for (size_t i = 0; ok && i < c.parts().size(); ++i) ok = c.part(i, state.data(), err);
        d = now() - t;
        if (!ok) { std::printf("not read: %s\n", err.c_str()); return 1; }
        std::printf("read back and checked in %.3f s (%.2f GB/s)\n", d, (double) c.bytes() / 1e9 / d);
    }
    fs::remove(path, ec);
    return 0;
}

int main(int argc, char** argv) {
    if (argc >= 4 && std::string(argv[1]) == "bench") return bench(argv[2], std::atof(argv[3]));
    const fs::path dir = fs::temp_directory_path() / ("mantissa-chat-file-test-" + std::to_string(std::random_device{}()));
    fs::create_directories(dir);
    const std::string path = (dir / "a.chat").string();
    ChatSaved out;
    std::string err;
    Engine e;

    // none yet: nothing to say
    { ChatFile c; CHECK(!c.open(path, e.f, err) && err.empty()); }

    // lengths around a segment's edge, whole and from the middle
    for (size_t n : {1, 3, 4, 1023, 1024, 1025, 5000}) {
        std::error_code ec;
        fs::remove(path, ec);
        e.run(tokens(n, (uint32_t) n));
        CHECK(put(path, e, out, err) == ChatSaveResult::saved);
        CHECK(out.kept == 0 && out.bytes == fs::file_size(path));
        for (int64_t from : {(int64_t) 0, (int64_t) n / 2 / 4 * 4, (int64_t) n}) same(path, e, from);
    }

    // it goes on: the segments before the new tokens stay, and what is written is far less than the file
    std::vector<int32_t> t = e.ids;
    const std::vector<int32_t> more = tokens(700, 77);
    t.insert(t.end(), more.begin(), more.end());
    e.run(t);
    CHECK(put(path, e, out, err) == ChatSaveResult::saved);
    CHECK(out.kept == 4096 && e.copied < 2 * (5700 - 4096) + 600);
    CHECK(out.written < out.bytes);
    same(path, e, 0);

    // an edited message in the middle, and a shorter chat than the file's
    t[2500] += 1;
    e.run(t);
    CHECK(put(path, e, out, err) == ChatSaveResult::saved && out.kept == 2048);
    same(path, e, 0);
    t.resize(2100);
    e.run(t);
    CHECK(put(path, e, out, err) == ChatSaveResult::saved && out.kept == 2048 && out.bytes == fs::file_size(path));
    same(path, e, 0);

    // the same words with another picture are another chat from that picture on
    {
        const std::vector<int64_t> at = {(int64_t) t.size()};
        const std::vector<std::vector<uint8_t>> parts = {Engine::state(t, t.size())};
        ChatSave s = e.save(parts, at);
        s.pictures = {{1500, 11}};
        CHECK(chat_save(path, e.f, s, out, err) == ChatSaveResult::saved && out.kept == 1024);
        s.pictures = {{1500, 12}};
        CHECK(chat_save(path, e.f, s, out, err) == ChatSaveResult::saved && out.kept == 1024);
        ChatFile c;
        CHECK(c.open(path, e.f, err) && c.pictures() == s.pictures);
    }

    // another model's, another version's: refused, with a reason, and written over whole
    {
        Engine o;
        o.f.print = "test 1 other.gguf:1:2 fp16";
        ChatFile c;
        CHECK(!c.open(path, o.f, err) && !err.empty());
        o.f = e.f;
        o.f.streams[1].bytes = 32;
        CHECK(!c.open(path, o.f, err) && !err.empty());
        o.f.streams[1].bytes = 24;
        o.f.print = "test 2";
        o.run(t);
        CHECK(put(path, o, out, err) == ChatSaveResult::saved && out.kept == 0);
        same(path, o, 0);
    }

    // a damaged byte anywhere is found: in the header, a segment, the index, a part
    std::error_code ec;
    fs::remove(path, ec);
    e.run(tokens(3000, 5));
    CHECK(put(path, e, out, err) == ChatSaveResult::saved);
    const uint64_t slot = e.f.slot(), index = 4096 + 3 * slot;
    for (uint64_t at : {(uint64_t) 20, 4096 + slot + 777, index + 40, out.bytes - 9000}) {
        flip(path, at);
        {   // (closed before the next flip: Windows lets no one write a file that is being read)
            ChatFile c;
            bool ok = c.open(path, e.f, err);
            ok = ok && c.rows(0, [](size_t, int64_t, int64_t, const void*) { return true; }, err);
            std::vector<uint8_t> p(100003);
            for (size_t i = 0; ok && i < c.parts().size(); ++i) ok = c.part(i, p.data(), err);
            CHECK(!ok && !err.empty());
        }
        flip(path, at);
        same(path, e, 0);
    }
    // cut short
    fs::copy_file(path, dir / "cut.chat");
    fs::resize_file(dir / "cut.chat", out.bytes - 4096);
    { ChatFile c; CHECK(!c.open((dir / "cut.chat").string(), e.f, err) && !err.empty()); }
    { std::ofstream f(dir / "empty.chat"); }
    { ChatFile c; CHECK(!c.open((dir / "empty.chat").string(), e.f, err) && !err.empty()); }

    // stopped half-way, or its rows not there: no file is left, and too large a one is not begun
    for (int how = 0; how < 3; ++how) {
        fs::remove(path, ec);
        CHECK(put(path, e, out, err) == ChatSaveResult::saved);
        std::vector<int32_t> u = tokens(6000, 9);
        e.run(u);
        const std::vector<int64_t> at = {(int64_t) u.size()};
        const std::vector<std::vector<uint8_t>> parts = {Engine::state(u, u.size())};
        ChatSave s = e.save(parts, at);
        int asked = 0;
        if (how == 0) s.stop = [&] { return ++asked == 3; };
        if (how == 1) s.rows = [](size_t, int64_t, int64_t, void*) { return false; };
        if (how == 2) s.max_bytes = 5000;
        const ChatSaveResult r = chat_save(path, e.f, s, out, err);
        CHECK(r == (how == 0 ? ChatSaveResult::stopped : how == 1 ? ChatSaveResult::failed : ChatSaveResult::too_large));
        CHECK(fs::exists(path) == (how == 2));
        e.run(tokens(3000, 5));
        if (how == 2) same(path, e, 0);             // (the older one stays)
    }

    // names become files' names: nothing that leaves the folder
    CHECK(chat_name_ok("a1-_Z") && !chat_name_ok("") && !chat_name_ok("../x") && !chat_name_ok("a b") && !chat_name_ok("a.b") &&
          !chat_name_ok(std::string(65, 'a')));

    fs::remove_all(dir, ec);
    if (bad == 0) std::printf("chat_file_test: passed\n");
    return bad == 0 ? 0 : 1;
}
