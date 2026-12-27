// tools/experts_disk_bench.cpp - what an expert costs when it is only in the model's file, by how it is read: two matrices
// of some 850 KB each from anywhere in a file larger than the RAM, 1, 2, 4 or 8 experts at once, all of them awaited.
//
//     cl /O2 /std:c++20 /EHsc /I include tools/experts_disk_bench.cpp
//     g++ -O2 -std=c++20 -pthread -Iinclude tools/experts_disk_bench.cpp
//     experts_disk_bench model.gguf [KB a matrix, 850] [tries, 60]
#include "strata/moe/file_read.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <mutex>
#include <random>
#include <thread>
#if !defined(_WIN32)
#include <sys/mman.h>
#include <sys/stat.h>
#ifndef O_DIRECT
#define O_DIRECT 0
#endif
#endif
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
constexpr size_t PAGE = 4096;
#if defined(_WIN32)
using Handle = HANDLE;
#else
using Handle = int;
#endif
struct Part { uint64_t at; size_t n; uint8_t* to; };   // whole pages, into a buffer that starts at one

// n items over threads that sleep between batches, the caller too
class Crew {
public:
    explicit Crew(int n) {
        for (int i = 1; i < n; ++i) th_.emplace_back([this, i] { loop(i); });
    }
    ~Crew() {
        { std::lock_guard<std::mutex> lk(m_); stop_ = true; ++gen_; }
        cv_.notify_all();
        for (auto& t : th_) t.join();
    }
    void run(int n, const std::function<void(int, int)>& f) {   // f(thread, item)
        { std::lock_guard<std::mutex> lk(m_); f_ = &f; n_ = n; next_ = 0; left_ = (int) th_.size(); ++gen_; }
        cv_.notify_all();
        take(0);
        std::unique_lock<std::mutex> lk(m_);
        done_.wait(lk, [&] { return left_ == 0; });
    }
    int size() const { return (int) th_.size() + 1; }
private:
    void take(int t) { for (int i; (i = next_.fetch_add(1)) < n_;) (*f_)(t, i); }
    void loop(int t) {
        for (unsigned seen = 0;;) {
            { std::unique_lock<std::mutex> lk(m_); cv_.wait(lk, [&] { return gen_ != seen; }); seen = gen_; if (stop_) return; }
            take(t);
            { std::lock_guard<std::mutex> lk(m_); --left_; }
            done_.notify_one();
        }
    }
    std::vector<std::thread> th_;
    std::mutex m_;
    std::condition_variable cv_, done_;
    const std::function<void(int, int)>* f_ = nullptr;
    int n_ = 0, left_ = 0;
    std::atomic<int> next_{0};
    unsigned gen_ = 0;
    bool stop_ = false;
};

#if defined(_WIN32)
// every part asked of the disk at once from one thread, through one handle, then awaited
struct AtOnce {
    HANDLE h = INVALID_HANDLE_VALUE;
    std::vector<OVERLAPPED> ov;
    explicit AtOnce(const char* f) {
        h = CreateFileA(f, GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
    }
    ~AtOnce() {
        for (auto& o : ov) CloseHandle(o.hEvent);
        if (h != INVALID_HANDLE_VALUE) CloseHandle(h);
    }
    bool read(const std::vector<Part>& p) {
        while (ov.size() < p.size()) { ov.push_back({}); ov.back().hEvent = CreateEventA(nullptr, TRUE, FALSE, nullptr); }
        bool ok = true;
        std::vector<char> on(p.size(), 0);
        for (size_t i = 0; i < p.size(); ++i) {
            ov[i].Offset = (DWORD) p[i].at;
            ov[i].OffsetHigh = (DWORD) (p[i].at >> 32);
            on[i] = ReadFile(h, p[i].to, (DWORD) p[i].n, nullptr, &ov[i]) || GetLastError() == ERROR_IO_PENDING;
            ok &= on[i] != 0;
        }
        for (size_t i = 0; i < p.size(); ++i) {
            DWORD got = 0;
            if (on[i]) ok &= GetOverlappedResult(h, &ov[i], &got, TRUE) && got == p[i].n;
        }
        return ok;
    }
};
#endif

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "experts_disk_bench model.gguf [KB a matrix] [tries]\n"); return 1; }
    const char* file = argv[1];
    const size_t half = ((argc > 2 ? (size_t) std::atoi(argv[2]) : 850) * 1024 + PAGE - 1) / PAGE * PAGE;
    const int tries = argc > 3 ? std::max(1, std::atoi(argv[3])) : 60, most = 8;
    uint64_t size = 0;
#if defined(_WIN32)
    {   // (opened past the cache with nothing else on the file, Windows forgets what it had of it)
        const HANDLE h = CreateFileA(file, GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING, nullptr);
        LARGE_INTEGER z{};
        if (h == INVALID_HANDLE_VALUE || !GetFileSizeEx(h, &z)) { std::fprintf(stderr, "can't open %s\n", file); return 1; }
        size = (uint64_t) z.QuadPart;
        CloseHandle(h);
    }
    uint8_t* room = (uint8_t*) VirtualAlloc(nullptr, half * 2 * most, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
#else
    struct stat st{};
    if (::stat(file, &st) != 0) { std::fprintf(stderr, "can't open %s\n", file); return 1; }
    size = (uint64_t) st.st_size;
    uint8_t* room = (uint8_t*) std::aligned_alloc(PAGE, half * 2 * most);
#endif
    if (!room || size < half * 64) { std::fprintf(stderr, "the file is too small\n"); return 1; }
    std::memset(room, 1, half * 2 * most);
    std::mt19937_64 rnd(20261226);
    const uint64_t places = size / half - 1;
    std::printf("%.1f GB, matrices of %zu KB, %d tries each: ms for the last byte of all, median (mean, 95 in 100 under)\n",
                size / 1e9, half / 1024, tries);
    std::printf("%-46s %-24s%-24s%-24s%-24s\n", "", "1 expert", "2", "4", "8");
    // get(parts): the matrices' bytes in room
    const auto arm = [&](const char* name, const std::function<bool(const std::vector<Part>&)>& get) {
        std::printf("%-46s", name);
        for (int ne : {1, 2, 4, 8}) {
            std::vector<double> ms;
            for (int k = 0; k < tries; ++k) {
                std::vector<Part> p;
                for (int i = 0; i < 2 * ne; ++i) p.push_back({rnd() % places * half, half, room + (size_t) i * half});
                const double t = now();
                if (!get(p)) { std::printf(" a read failed\n"); return; }
                ms.push_back((now() - t) * 1e3);
                std::this_thread::sleep_for(std::chrono::milliseconds(2));   // (as far apart as in a token)
            }
            std::sort(ms.begin(), ms.end());
            double sum = 0;
            for (double x : ms) sum += x;
            char c[64];
            std::snprintf(c, sizeof c, "%.2f (%.2f, %.2f)", ms[ms.size() / 2], sum / ms.size(), ms[ms.size() * 95 / 100]);
            std::printf(" %-23s", c);
            std::fflush(stdout);
        }
        std::printf("\n");
    };
    const auto cut = [](const std::vector<Part>& p, size_t piece) {
        std::vector<Part> v;
        for (const Part& x : p)
            for (size_t o = 0; o < x.n; o += piece) v.push_back({x.at + o, std::min(piece, x.n - o), x.to + o});
        return v;
    };
    const std::vector<std::string> files{file};
    char name[96];
#if defined(_WIN32)
    {
        AtOnce a(file);
        for (size_t kb : {64, 128, 256, 512, 4096}) {
            std::snprintf(name, sizeof name, kb == 4096 ? "past the cache, at once, whole matrices" : "past the cache, at once, %zu KB pieces", kb);
            arm(name, [&](const std::vector<Part>& p) { return a.read(cut(p, kb * 1024)); });
        }
    }
#endif
    // (one synchronous read a thread, straight into its place)
    for (int direct = 1; direct >= 0; --direct)
        for (int nt : {2, 4, 12}) {
            Crew crew(nt);
            std::vector<Handle> h;
            for (int t = 0; t < nt; ++t)
#if defined(_WIN32)
                h.push_back(CreateFileA(file, GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, direct ? FILE_FLAG_NO_BUFFERING : 0, nullptr));
#else
                h.push_back(::open(file, O_RDONLY | (direct ? O_DIRECT : 0)));
#endif
            const size_t piece = nt == 2 ? half : nt == 4 ? 256 * 1024 : 64 * 1024;
            std::snprintf(name, sizeof name, "%s, %d threads, %zu KB pieces", direct ? "past the cache" : "through the cache", nt, piece / 1024);
            arm(name, [&](const std::vector<Part>& p) {
                const std::vector<Part> v = cut(p, piece);
                std::atomic<bool> ok{true};
                crew.run((int) v.size(), [&](int t, int i) {
#if defined(_WIN32)
                    OVERLAPPED o{};
                    o.Offset = (DWORD) v[i].at;
                    o.OffsetHigh = (DWORD) (v[i].at >> 32);
                    DWORD got = 0;
                    if (!ReadFile(h[t], v[i].to, (DWORD) v[i].n, &got, &o) || got != v[i].n) ok = false;
#else
                    if (::pread(h[t], v[i].to, v[i].n, (off_t) v[i].at) != (ssize_t) v[i].n) ok = false;
#endif
                });
                return ok.load();
            });
            for (auto x : h)
#if defined(_WIN32)
                CloseHandle(x);
#else
                ::close(x);
#endif
        }
    // the engine's way: the matrices asked of the file's mapping by 4 threads, the lane's 12 reading 64 KB pieces meanwhile
    const uint8_t* map = nullptr;
#if defined(_WIN32)
    const HANDLE fh = CreateFileA(file, GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr);
    const HANDLE mh = CreateFileMappingA(fh, nullptr, PAGE_READONLY, 0, 0, nullptr);
    map = (const uint8_t*) MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0);
    struct Range { void* p; size_t n; };
    using Fn = BOOL(WINAPI*)(HANDLE, ULONG_PTR, Range*, ULONG);
    const Fn ask = (Fn) (void*) GetProcAddress(GetModuleHandleA("kernel32.dll"), "PrefetchVirtualMemory");
#else
    const int fh = ::open(file, O_RDONLY);
    map = (const uint8_t*) ::mmap(nullptr, size, PROT_READ, MAP_SHARED, fh, 0);
#endif
    if (map) {
        Crew askers(5), lane(12);
        strata::moe::FileReads rd;
        if (!rd.open(files, 12)) return 1;
        std::mutex m;
        std::condition_variable cv;
        std::vector<Part> todo;
        int state = 0;   // 1: ask, 2: end
        std::thread asker([&] {
            for (;;) {
                std::vector<Part> v;
                { std::unique_lock<std::mutex> lk(m); cv.wait(lk, [&] { return state != 0; }); if (state == 2) return; state = 0; v = todo; }
                askers.run((int) v.size(), [&](int, int i) {
#if defined(_WIN32)
                    Range r{(void*) (map + v[i].at), v[i].n};
                    if (ask) ask(GetCurrentProcess(), 1, &r, 0);
#else
                    ::madvise((void*) (map + v[i].at), v[i].n, MADV_WILLNEED);
#endif
                });
            }
        });
        arm("the engine's: map asked, 12 threads read 64 KB", [&](const std::vector<Part>& p) {
            { std::lock_guard<std::mutex> lk(m); todo = p; state = 1; }
            cv.notify_one();
            const std::vector<Part> v = cut(p, 64 * 1024);
            std::atomic<bool> ok{true};
            lane.run((int) v.size(), [&](int t, int i) { if (!rd.read(t, 0, v[i].at, v[i].to, v[i].n)) ok = false; });
            return ok.load();
        });
        { std::lock_guard<std::mutex> lk(m); state = 2; }
        cv.notify_one();
        asker.join();
    }
    return 0;
}
