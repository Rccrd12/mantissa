// include/strata/moe/file_read.hpp - an expert's bytes from the model's file straight into a buffer, for the threads that
// fill a prompt's pinned buffers (nemochonk_main.cu's moe_grouped).  Host code only: tests/moe/read_ahead_test.cpp runs it.
//
// The mapped file gives the same bytes, a page fault for every 4 KB the process hasn't touched, also for pages the
// system has in RAM: 8 threads copied experts at 5.7 GB/s so, 0.7 each.  A read through the system's file cache finds
// the same pages in RAM with no fault, asks the disk for the whole matrix at once when they aren't, and leaves them out
// of the process's working set.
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

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace strata::moe {

// a file open once a thread: on Windows reads of one synchronous handle wait for each other
class FileReads {
public:
    FileReads() = default;
    FileReads(const FileReads&) = delete;
    FileReads& operator=(const FileReads&) = delete;
    ~FileReads() { close(); }
    // false: a file didn't open, and read() reads nothing.  direct: past the system's file cache, for what the process
    // keeps itself (cached too, it would take twice the RAM and push out the rest of the file); on Windows only
    bool open(const std::vector<std::string>& files, int n_threads, bool direct = false) {
        close();
        n_files_ = files.size();
        direct_ = direct;
        for (int t = 0; t < n_threads; ++t)
            for (const std::string& f : files) {
#if defined(_WIN32)
                const Handle h = CreateFileA(f.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                                             direct ? FILE_FLAG_NO_BUFFERING : 0, nullptr);
                if (h == INVALID_HANDLE_VALUE) { close(); return false; }
#else
                const Handle h = ::open(f.c_str(), O_RDONLY);
                if (h < 0) { close(); return false; }
#endif
                h_.push_back(h);
            }
        return !h_.empty();
    }
    bool ready() const { return !h_.empty(); }
    // n bytes of file f from `at` on into dst, by thread t; false when they aren't all there
    bool read(int t, int f, uint64_t at, void* dst, size_t n) const {
        const size_t k = (size_t) t * n_files_ + (size_t) f;
        if (f < 0 || (size_t) f >= n_files_ || k >= h_.size()) return false;
        if (!direct_) return read_all(h_[k], at, dst, n, n);
        // (whole pages into a buffer that starts at one; the file's last page may be shorter)
        thread_local std::vector<uint8_t> room;
        const uint64_t from = at / PAGE * PAGE;
        const size_t skip = (size_t) (at - from), pages = (skip + n + PAGE - 1) / PAGE * PAGE;
        if (room.size() < pages + PAGE) room.resize(pages + PAGE);
        uint8_t* b = room.data() + (PAGE - (uintptr_t) room.data() % PAGE) % PAGE;
        if (!read_all(h_[k], from, b, pages, skip + n)) return false;
        std::memcpy(dst, b + skip, n);
        return true;
    }

private:
#if defined(_WIN32)
    using Handle = HANDLE;
#else
    using Handle = int;
#endif
    static constexpr size_t PAGE = 4096;
    // up to n bytes, at least `least`
    static bool read_all(Handle h, uint64_t at, void* dst, size_t n, size_t least) {
        uint8_t* d = (uint8_t*) dst;
        for (size_t have = 0; have < least;) {
#if defined(_WIN32)
            OVERLAPPED ov{};
            ov.Offset = (DWORD) at;
            ov.OffsetHigh = (DWORD) (at >> 32);
            DWORD got = 0;
            const DWORD ask = (DWORD) (n < ((size_t) 1 << 30) ? n : (size_t) 1 << 30);
            if (!ReadFile(h, d, ask, &got, &ov) || got == 0) return false;
#else
            const ssize_t got = ::pread(h, d, n, (off_t) at);
            if (got <= 0) return false;
#endif
            d += got;
            at += (uint64_t) got;
            n -= (size_t) got;
            have += (size_t) got;
        }
        return true;
    }
    void close() {
        for (const Handle h : h_)
#if defined(_WIN32)
            CloseHandle(h);
#else
            ::close(h);
#endif
        h_.clear();
        n_files_ = 0;
    }
    std::vector<Handle> h_;   // [thread][file]
    size_t n_files_ = 0;
    bool direct_ = false;
};

}  // namespace strata::moe
