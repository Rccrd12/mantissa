// include/strata/moe/expert_tier.hpp - the RAM tier: routed experts in the process's own memory, read from the SSD.
//
// What an engine's CPU lane reads when a model is larger than the VRAM.  Moved out of mantissa-nemochonk as it was, for
// every engine to use; it knows a layer as two matrices an expert (up with the gate in it, and down), where they are in
// the files and nothing of the model.  Host code only: tests/moe/expert_tier_test.cpp runs it.
//
// The experts the CPU lane reads, kept in the process's own memory and read into it straight from the SSD, as the Qwen4
// engine's RAM tier does (src/core/expert_source.cpp).  Read through the mapped file, a missing expert came in 4 KB
// page faults one after another (~300 MB/s on the laptop) and Windows' file cache, not the engine, chose what stayed;
// here a miss is two large unbuffered reads (FILE_FLAG_NO_BUFFERING / O_DIRECT, no second copy in the file cache), many
// at once on their own threads, and the slots follow the routing (CLOCK: the least recently routed expert goes first).
// A slot holds an expert's up and down matrices, each read rounded out to 4 KB in place, the data at its offset in it.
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
#include <sys/mman.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace strata::moe {

class ExpertTier {
public:
    struct LayerInfo { int file = -1; uint64_t up_off = 0, dn_off = 0; size_t up_bytes = 0, dn_bytes = 0; const uint8_t *map_up = nullptr, *map_dn = nullptr; };
    enum Prio { Now = 0, Soon = 1, Later = 2 };   // the lane waits for it / a guess at the next layer / warming

    ~ExpertTier() {
        {
            std::lock_guard<std::mutex> lk(m_);
            stop_ = true;
        }
        cv_.notify_all();
        for (auto& t : io_) t.join();
    }
    // budget in bytes; files the experts' files; one entry a layer; reads of chunk bytes at most (an expert's matrix
    // in up to 16 pieces, so one expert's reads go to several readers at once)
    bool init(size_t budget, const std::vector<std::string>& files, std::vector<LayerInfo> layers, int n_expert, int n_io,
              size_t chunk) {
        files_ = files;
        ly_ = std::move(layers);
        n_expert_ = n_expert;
        size_t mu = 0, md = 0, total = 0;
        for (const auto& l : ly_)
            if (l.file >= 0) {
                mu = std::max(mu, l.up_bytes);
                md = std::max(md, l.dn_bytes);
                total += (size_t) n_expert * (l.up_bytes + l.dn_bytes);
            }
        if (mu == 0) return false;
        up_span_ = round4k(mu) + 4096;
        slot_sz_ = up_span_ + round4k(md) + 4096;
        chunk_ = std::max(round4k(std::max(chunk, std::max(up_span_, slot_sz_ - up_span_) / 16)), (size_t) 4096);
        n_slots_ = (int) std::min(budget / slot_sz_, total / std::max<size_t>(1, mu + md) + 1);
        if (n_slots_ < 64) return false;
        const size_t bytes = (size_t) n_slots_ * slot_sz_;
#if defined(_WIN32)
        base_ = (uint8_t*) VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
#else
        void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        base_ = p == MAP_FAILED ? nullptr : (uint8_t*) p;
#endif
        if (base_ == nullptr) return false;
        slot_of_.assign(ly_.size() * (size_t) n_expert, -1);
        key_of_.assign(n_slots_, -1);
        word_.reset(new std::atomic<uint64_t>[n_slots_]);
        st_.reset(new std::atomic<uint32_t>[n_slots_]);
        pin_.reset(new std::atomic<int>[n_slots_]);
        for (int i = 0; i < n_slots_; ++i) { word_[i].store(0); st_[i].store(0); pin_[i].store(0); }
        ref_.assign(n_slots_, 0);
        busy_.assign(n_slots_, 0);
        for (int i = 0; i < n_io; ++i) io_.emplace_back([this] { io_loop(); });
        on_ = true;
        return true;
    }
    bool on() const { return on_; }
    bool has(int li) const { return on_ && li >= 0 && li < (int) ly_.size() && ly_[li].file >= 0; }
    int slots() const { return n_slots_; }
    size_t bytes() const { return (size_t) n_slots_ * slot_sz_; }
    size_t chunk() const { return chunk_; }
    const char* how() const { return direct_ ? "unbuffered" : "buffered"; }

    // a new round of wants: the slots wanted in it are not given to another expert until the next
    void begin() { ++epoch_; }
    // expert e of layer li wanted at priority p (Later: only into a free slot): its slot, the reads it lacks queued
    // in ups / dns (submit() sends them), -1 when no slot can take it (the mapped file then)
    int want(int li, int e, Prio p, std::vector<int>& ups, std::vector<int>& dns) {
        const size_t key = (size_t) li * n_expert_ + e;
        int s = slot_of_[key];
        if (s >= 0) {
            ref_[s] = 1;
            busy_[s] = epoch_;
            const uint32_t full = full_mask(li);
            if (p < Later && st_[s].load(std::memory_order_acquire) != full) {
                // (reads asked at a lower priority and not taken yet: asked again in front)
                const uint32_t w = (uint32_t) word_[s].load(std::memory_order_acquire);
                if ((w & 0xFFFFu) != (full & 0xFFFFu)) ups.push_back(s);
                if ((w & 0xFFFF0000u) != (full & 0xFFFF0000u)) dns.push_back(s);
            }
            if (p == Now) ++hits_;
            return s;
        }
        if (p == Later && used_ >= n_slots_) return -1;
        s = victim();
        if (s < 0) return -1;
        if (key_of_[s] >= 0) slot_of_[key_of_[s]] = -1;
        const uint64_t gen = (word_[s].load() >> 32) + 1;
        st_[s].store(0, std::memory_order_relaxed);
        key_of_[s] = (int) key;
        word_[s].store(gen << 32, std::memory_order_release);
        slot_of_[key] = s;
        ref_[s] = 1;
        busy_[s] = epoch_;
        ups.push_back(s);
        dns.push_back(s);
        if (p == Now) ++misses_;
        else if (p == Soon) ++guessed_;
        return s;
    }
    void submit(const std::vector<int>& ups, const std::vector<int>& dns, Prio p) {
        if (ups.empty() && dns.empty()) return;
        {
            std::lock_guard<std::mutex> lk(m_);
            auto& q = q_[p];
            for (int part = 0; part < 2; ++part)
                for (int s : part == 0 ? ups : dns) {
                    const uint64_t gen = word_[s].load(std::memory_order_acquire) >> 32;
                    const int n = n_chunks(key_of_[s] / n_expert_, part);
                    for (int c = 0; c < n; ++c) q.push_back({s, part * 16 + c, gen});
                }
        }
        cv_.notify_all();
    }
    // a slot's matrices, waited for until read
    const uint8_t* up(int s) {
        const int key = key_of_[s];
        const LayerInfo& l = ly_[key / n_expert_];
        wait(s, full_mask(key / n_expert_) & 0xFFFFu);
        return base_ + (size_t) s * slot_sz_ + (l.up_off + (uint64_t) (key % n_expert_) * l.up_bytes) % 4096;
    }
    const uint8_t* dn(int s) {
        const int key = key_of_[s];
        const LayerInfo& l = ly_[key / n_expert_];
        wait(s, full_mask(key / n_expert_) & 0xFFFF0000u);
        return base_ + (size_t) s * slot_sz_ + up_span_ + (l.dn_off + (uint64_t) (key % n_expert_) * l.dn_bytes) % 4096;
    }
    // a whole read slot, for a copy elsewhere (an admission to the GPU): -1 if it isn't read yet; pinned until unpin
    int ready_slot(int li, int e) {
        const int s = slot_of_[(size_t) li * n_expert_ + e];
        if (s < 0 || st_[s].load(std::memory_order_acquire) != full_mask(li)) return -1;
        pin_[s].fetch_add(1);
        return s;
    }
    void unpin(int s) { pin_[s].fetch_sub(1); }
    // the counters: lookups found, read, guessed ahead, bytes read, time the readers and the lane spent
    long hits_ = 0, misses_ = 0, guessed_ = 0;
    std::atomic<long long> rd_bytes{0}, wait_ns{0}, rd_ns{0};
    std::atomic<long> rd_fail{0};

private:
    struct Job { int s, piece; uint64_t gen; };   // piece: part * 16 + chunk
    static size_t round4k(size_t n) { return (n + 4095) / 4096 * 4096; }
    // a matrix's read: from a0 (4 KB below its start), need bytes, in n_chunks pieces of chunk_
    void span(int li, int part, int e, uint64_t& off, uint64_t& a0, size_t& need) const {
        const LayerInfo& l = ly_[li];
        const size_t len = part == 0 ? l.up_bytes : l.dn_bytes;
        off = (part == 0 ? l.up_off : l.dn_off) + (uint64_t) e * len;
        a0 = off / 4096 * 4096;
        need = (size_t) (off + len - a0);
    }
    int n_chunks(int li, int part) const {
        const LayerInfo& l = ly_[li];
        const size_t len = part == 0 ? l.up_bytes : l.dn_bytes;
        return (int) std::min<size_t>(16, (round4k(len) + 4096 + chunk_ - 1) / chunk_);
    }
    uint32_t full_mask(int li) const {
        const int nu = n_chunks(li, 0), nd = n_chunks(li, 1);
        return (uint32_t) ((1u << nu) - 1) | (uint32_t) (((1u << nd) - 1) << 16);
    }
    int victim() {
        if (used_ < n_slots_) return used_++;
        for (int k = 0; k < 3 * n_slots_; ++k) {
            const int s = hand_;
            hand_ = (hand_ + 1) % n_slots_;
            if (busy_[s] == epoch_ || pin_[s].load() > 0) continue;
            if (st_[s].load(std::memory_order_acquire) != full_mask(key_of_[s] / n_expert_)) continue;
            if (ref_[s]) { ref_[s] = 0; continue; }
            return s;
        }
        return -1;
    }
    void wait(int s, uint32_t mask) {
        if ((st_[s].load(std::memory_order_acquire) & mask) == mask) return;
        const auto t0 = std::chrono::steady_clock::now();
        while ((st_[s].load(std::memory_order_acquire) & mask) != mask) std::this_thread::yield();
        wait_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
    }
    void io_loop() {
        // (a handle a thread: reads on one synchronous handle wait for each other)
        std::vector<intptr_t> h(files_.size(), -1);
        std::vector<uint8_t> opened(files_.size(), 0);
        for (;;) {
            Job j;
            {
                std::unique_lock<std::mutex> lk(m_);
                cv_.wait(lk, [&] { return stop_ || !q_[0].empty() || !q_[1].empty() || !q_[2].empty(); });
                if (stop_) break;
                auto& q = !q_[0].empty() ? q_[0] : !q_[1].empty() ? q_[1] : q_[2];
                j = q.front();
                q.pop_front();
            }
            const uint64_t bit = 1ull << j.piece;
            uint64_t w = word_[j.s].load(std::memory_order_acquire);
            bool mine = false;
            while ((w >> 32) == j.gen && !(w & bit))
                if (word_[j.s].compare_exchange_weak(w, w | bit, std::memory_order_acq_rel)) { mine = true; break; }
            if (!mine) continue;
            const int key = key_of_[j.s];   // (fixed while the slot is being read: a slot is given away only once read)
            const int li = key / n_expert_, e = key % n_expert_, part = j.piece / 16, c = j.piece % 16;
            const LayerInfo& l = ly_[li];
            uint64_t off, a0;
            size_t need;
            span(li, part, e, off, a0, need);
            const size_t c0 = (size_t) c * chunk_;
            if (c0 < need) {
                const size_t cn = std::min(need - c0, chunk_), n = round4k(cn);
                uint8_t* dst = base_ + (size_t) j.s * slot_sz_ + (part == 0 ? 0 : up_span_) + c0;
                if (!opened[l.file]) { opened[l.file] = 1; h[l.file] = open_file(files_[l.file]); }
                const auto t0 = std::chrono::steady_clock::now();
                if (h[l.file] == -1 || !read_at(h[l.file], dst, n, a0 + c0, cn)) {
                    rd_fail.fetch_add(1);
                    // (the same bytes from the mapping: the piece's part of the matrix, and of the 4 KB around it)
                    const size_t len = part == 0 ? l.up_bytes : l.dn_bytes;
                    const uint8_t* src = (part == 0 ? l.map_up : l.map_dn) + (size_t) e * len;
                    const size_t lo = std::max(c0, (size_t) (off - a0)), hi = std::min(c0 + cn, (size_t) (off - a0) + len);
                    if (hi > lo) std::memcpy(base_ + (size_t) j.s * slot_sz_ + (part == 0 ? 0 : up_span_) + lo, src + (lo - (off - a0)), hi - lo);
                }
                rd_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
                rd_bytes += (long long) n;
            }
            st_[j.s].fetch_or((uint32_t) bit, std::memory_order_release);
        }
        for (size_t i = 0; i < h.size(); ++i)
            if (h[i] != -1) {
#if defined(_WIN32)
                CloseHandle((HANDLE) h[i]);
#else
                ::close((int) h[i]);
#endif
            }
    }
    intptr_t open_file(const std::string& path) {
#if defined(_WIN32)
        HANDLE f = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING, nullptr);
        if (f == INVALID_HANDLE_VALUE) {
            direct_ = false;
            f = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr);
        }
        return f == INVALID_HANDLE_VALUE ? -1 : (intptr_t) f;
#else
        int fd = -1;
#if defined(O_DIRECT)
        fd = ::open(path.c_str(), O_RDONLY | O_DIRECT);
#endif
        if (fd < 0) { direct_ = false; fd = ::open(path.c_str(), O_RDONLY); }
        return fd;
#endif
    }
    // n bytes (a multiple of 4 KB) at offset a0 into dst; at least need of them (the file may end before n)
    static bool read_at(intptr_t h, uint8_t* dst, size_t n, uint64_t a0, size_t need) {
        size_t got = 0;
        while (got < need) {
#if defined(_WIN32)
            OVERLAPPED ov{};
            const uint64_t o = a0 + got;
            ov.Offset = (DWORD) o;
            ov.OffsetHigh = (DWORD) (o >> 32);
            DWORD r = 0;
            if (!ReadFile((HANDLE) h, dst + got, (DWORD) (n - got), &r, &ov) || r == 0) return false;
#else
            const ssize_t r = ::pread((int) h, dst + got, n - got, (off_t) (a0 + got));
            if (r <= 0) return false;
#endif
            got += (size_t) r;
        }
        return true;
    }

    bool on_ = false, direct_ = true, stop_ = false;
    std::vector<std::string> files_;
    std::vector<LayerInfo> ly_;
    int n_expert_ = 0, n_slots_ = 0, used_ = 0, hand_ = 0;
    size_t slot_sz_ = 0, up_span_ = 0, chunk_ = 0;
    uint8_t* base_ = nullptr;
    std::vector<int> slot_of_, key_of_;
    std::unique_ptr<std::atomic<uint64_t>[]> word_;   // the slot's generation << 32 | the pieces a reader took (up 0-15, down 16-31)
    std::unique_ptr<std::atomic<uint32_t>[]> st_;     // the pieces read
    std::unique_ptr<std::atomic<int>[]> pin_;
    std::vector<uint8_t> ref_;
    std::vector<uint32_t> busy_;
    uint32_t epoch_ = 0;
    std::vector<std::thread> io_;
    std::mutex m_;
    std::condition_variable cv_;
    std::deque<Job> q_[3];
};

}  // namespace strata::moe
