// include/strata/moe/incoming.hpp - a generated token's experts that are only in the model's file, on their way into the RAM
// (nemochonk's token_step.inc).  Host code only: tests/moe/incoming_test.cpp runs it.
//
// Past the system's file cache and with every piece of an expert's two matrices asked of the disk at once: on the laptop
// 0.74 ms for an expert, where 12 threads reading 64 KB each through the cache took 1.36 (tools/experts_disk_bench.cpp).
// Whoever needs some bytes waits for their piece alone.  What was read stays in its slot until another needs the place.
#pragma once

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <string>
#include <vector>

namespace strata::moe {

// A layer's work for the pool, `it` of ne * (ups + downs): the first `ready` experts are in the RAM, the others still on their
// way.  Of each kind every up product's part, then the down's: whoever takes a down part finds its expert's ups taken already
struct LanePart { bool down; int expert, part; };
inline LanePart lane_order(int it, int ne, int ready, int ups, int downs) {
    const bool first = it < ready * (ups + downs);
    const int from = first ? 0 : ready, of = first ? ready : ne - ready;
    it -= from * (ups + downs);
    if (it < of * ups) return {false, from + it / ups, it % ups};
    it -= of * ups;
    return {true, from + it / downs, it % downs};
}

class Incoming {
public:
    struct Matrix { int file; uint64_t at; size_t n; };   // where it is

    Incoming() = default;
    Incoming(const Incoming&) = delete;
    Incoming& operator=(const Incoming&) = delete;
    ~Incoming() {
        for (const Slot& s : slots_) while (!idle(s)) {}   // (the disk still writes there)
        for (const Handle h : h_) shut(h);
        if (room_) ::operator delete(room_, std::align_val_t(PAGE));
    }
    // n places for experts of `most` bytes at most, the two matrices together; false, and nothing asked is ever here, when a
    // file didn't open or there is no RAM.  piece: the bytes of a read, whole pages
    bool open(const std::vector<std::string>& files, int n, size_t most, size_t piece = (size_t) 256 << 10) {
        piece_ = pages(piece);
        if (!open_files(files)) return false;
        bytes_ = pages(most) + 4 * PAGE;   // (each matrix from the page it starts in to the one it ends in)
        room_ = (uint8_t*) ::operator new(bytes_ * n, std::align_val_t(PAGE), std::nothrow);
        if (!room_) return false;
        slots_ = std::vector<Slot>(n);
        for (int i = 0; i < n; ++i) {
            slots_[i].room = room_ + (size_t) i * bytes_;
            slots_[i].piece.reset(new Piece[bytes_ / piece_ + 4]);
        }
        return true;
    }
    bool on() const { return !slots_.empty(); }
    // the files opened again, with nothing on its way: false, a file didn't open
    bool again(const std::vector<std::string>& files) {
        for (const Handle h : h_) shut(h);
        h_.clear();
        return open_files(files);
    }

    // ---- by one thread, the one that says what is needed
    // the slot expert x is in, or on its way to; -1
    int find(int x) const {
        for (int i = 0; i < (int) slots_.size(); ++i)
            if (slots_[i].x == x) return i;
        return -1;
    }
    // a slot for expert x: the one nobody needed for longest.  Its pieces are asked for by ask() or by the first to wait for
    // them.  -1: each of them is held or still being read into
    int place(int x, const Matrix& a, const Matrix& b) {
        int k = -1;
        for (int i = 0; i < (int) slots_.size(); ++i)
            if ((k < 0 || slots_[i].used < slots_[k].used) && slots_[i].held.load(std::memory_order_acquire) == 0 && idle(slots_[i])) k = i;
        if (k < 0 || a.n + b.n + 4 * PAGE > bytes_) return -1;
        Slot& s = slots_[k];
        s.x = x;
        s.used = ++tick_;
        s.pieces = 0;
        uint8_t* to = s.room;
        for (int m = 0; m < 2; ++m) {
            const Matrix& w = m ? b : a;
            const uint64_t from = w.at / PAGE * PAGE;
            const size_t skip = (size_t) (w.at - from), whole = pages(skip + w.n);
            s.first[m] = s.pieces;
            s.skip[m] = skip;
            s.data[m] = to + skip;
            for (size_t o = 0; o < whole; o += piece_) {
                Piece& p = s.piece[s.pieces++];
                p.file = w.file;
                p.at = from + o;
                p.n = std::min(piece_, whole - o);
                p.least = std::min(p.n, skip + w.n - o);   // (the file may end before its last page does)
                p.to = to + o;
                p.state.store(NEW, std::memory_order_relaxed);
            }
            to += whole;
        }
        return k;
    }
    void needed(int slot) { slots_[slot].used = ++tick_; }
    // by: 1 before other threads are told to ask for its pieces or to read them, -1 once they have
    void hold(int slot, int by) { slots_[slot].held.fetch_add(by, std::memory_order_acq_rel); }

    // ---- by any thread, for a slot that is held
    int pieces(int slot) const { return slots_[slot].pieces; }
    void ask(int slot, int piece) { ask(slots_[slot].piece[piece]); }
    // the bytes [at, at + n) of matrix m once they are here; nullptr: they couldn't be read.  turn(word, was): a turn of the
    // wait for *word to be something else
    template <class Turn>
    const uint8_t* wait(int slot, int m, size_t at, size_t n, const Turn& turn) {
        Slot& s = slots_[slot];
        const size_t a = s.skip[m] + at;
        for (size_t k = a / piece_; k <= (a + n - 1) / piece_; ++k)
            if (!landed(s.piece[s.first[m] + (int) k], turn)) return nullptr;
        return s.data[m] + at;
    }

private:
#if defined(_WIN32)
    using Handle = HANDLE;
    static void shut(Handle h) { CloseHandle(h); }
#else
    using Handle = int;
    static void shut(Handle h) { ::close(h); }
#endif
    static constexpr size_t PAGE = 4096;
    enum : unsigned { NEW, ASKING, ASKED, HERE, FAILED };
    struct Piece {
        int file = 0;
        uint64_t at = 0;
        size_t n = 0, least = 0;
        uint8_t* to = nullptr;
        std::atomic<unsigned> state{HERE};
#if defined(_WIN32)
        OVERLAPPED ov{};
#endif
    };
    struct Slot {
        int x = -1, pieces = 0, first[2] = {};
        size_t skip[2] = {};
        const uint8_t* data[2] = {};
        uint64_t used = 0;
        std::atomic<int> held{0};
        uint8_t* room = nullptr;
        std::unique_ptr<Piece[]> piece;
    };
    bool open_files(const std::vector<std::string>& files) {
        for (const std::string& f : files) {
#if defined(_WIN32)
            const Handle h = CreateFileA(f.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                                         FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
            if (h == INVALID_HANDLE_VALUE) return false;
#else
            const Handle h = ::open(f.c_str(), O_RDONLY);
            if (h < 0) return false;
#endif
            h_.push_back(h);
        }
        return true;
    }
    static size_t pages(size_t n) { return (n + PAGE - 1) / PAGE * PAGE; }

    void ask(Piece& p) {
        unsigned was = NEW;
        if (!p.state.compare_exchange_strong(was, ASKING, std::memory_order_acq_rel)) return;
#if defined(_WIN32)
        p.ov = {};
        p.ov.Offset = (DWORD) p.at;
        p.ov.OffsetHigh = (DWORD) (p.at >> 32);
        const bool ok = ReadFile(h_[p.file], p.to, (DWORD) p.n, nullptr, &p.ov) || GetLastError() == ERROR_IO_PENDING;
        p.state.store(ok ? ASKED : FAILED, std::memory_order_release);
#else
        size_t have = 0;
        while (have < p.least) {
            const ssize_t got = ::pread(h_[p.file], p.to + have, p.n - have, (off_t) (p.at + have));
            if (got <= 0) break;
            have += (size_t) got;
        }
        p.state.store(have >= p.least ? HERE : FAILED, std::memory_order_release);
#endif
    }
    template <class Turn>
    bool landed(Piece& p, const Turn& turn) {
        for (;;) {
            const unsigned s = p.state.load(std::memory_order_acquire);
            if (s == HERE) return true;
            if (s == FAILED) return false;
            if (s == NEW) ask(p);
            else if (s == ASKING) turn(reinterpret_cast<const volatile unsigned*>(&p.state), s);
#if defined(_WIN32)
            else if (!HasOverlappedIoCompleted(&p.ov)) turn(reinterpret_cast<const volatile unsigned*>(&p.ov.Internal), (unsigned) STATUS_PENDING);
            else done(p);
#endif
        }
    }
#if defined(_WIN32)
    void done(Piece& p) {
        DWORD got = 0;
        const bool ok = GetOverlappedResult(h_[p.file], &p.ov, &got, FALSE) && got >= p.least;
        p.state.store(ok ? HERE : FAILED, std::memory_order_release);
    }
#endif
    // nothing on its way into it
    static bool idle(const Slot& s) {
        for (int i = 0; i < s.pieces; ++i) {
            const unsigned st = s.piece[i].state.load(std::memory_order_acquire);
            if (st == ASKING) return false;
#if defined(_WIN32)
            if (st == ASKED && !HasOverlappedIoCompleted(&s.piece[i].ov)) return false;
#endif
        }
        return true;
    }

    std::vector<Handle> h_;
    std::vector<Slot> slots_;
    uint8_t* room_ = nullptr;
    size_t bytes_ = 0, piece_ = 0;
    uint64_t tick_ = 0;
};

}  // namespace strata::moe
