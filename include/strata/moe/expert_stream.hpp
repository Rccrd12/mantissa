// include/strata/moe/expert_stream.hpp - the experts of a model larger than the RAM: the ones picked most stay in a part of
// the RAM of a size the caller gives, the others are read from the model's files as they are picked or guessed.  Host code
// only: tests/moe/expert_stream_test.cpp runs it, tools/expert_stream_replay.cpp times a disk with it.
//
// incoming.hpp brings in the few experts a store that fits nearly all of them is missing.  Here most experts are only in
// the files, and the disk is what a token waits for, so its time is what this looks after:
//   - what a layer needs now is read before anything guessed, and a guess the router didn't make is dropped if it hasn't begun;
//   - a guess that comes true while it is being read isn't read twice, and one still queued goes to the front;
//   - an expert stays by how often it was picked lately (a pick counts half after `half_life` tokens), not by when.
//
// The reads go past the system's file cache: what is kept is kept once, here.  A matrix is one read, as an SSD's speed goes
// by a read's size on some PCs, unless it is longer than `read`.
//
// Layers may keep their experts in different types.  The RAM is cut into slabs, each for experts of one size, and as the
// picks move a slab goes from one size to another.
//
// need, guess, release and step are for one thread; wait is for any, while the expert is held.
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
#ifndef O_DIRECT
#define O_DIRECT 0
#endif
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <new>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

namespace strata::moe {

class ExpertStream {
public:
    struct Matrix { int file; uint64_t at; size_t n; };   // expert 0's, n bytes; expert e's is e * n further on
    struct Options {
        size_t ram = 0;                      // bytes for the experts
        size_t slab = (size_t) 256 << 20;
        size_t read = (size_t) 16 << 20;     // the longest read, whole pages
        int threads = 8;                     // the reads under way at once
        double half_life = 32;               // tokens (DeepSeek-V4.1-Flash, 3 texts, 20 of its 98 GB here: 12.3 of 100 bytes
                                             // from the disk; 13.6 the one unused for longest out, 6.1 with the future known)
        bool direct = true;                  // past the system's file cache
        // where the slabs come from (page-aligned; an engine may want them pinned); by default ordinary RAM
        std::function<void*(size_t)> alloc;
        std::function<void(void*, size_t)> free;
    };
    struct Stats {
        long needed = 0, here = 0;           // experts picked; those already here
        long coming = 0;                     // and those a guess had already asked for
        long guessed = 0, dropped = 0;       // experts asked for ahead; those dropped before their read began
        long unused = 0;                     // and those read for nothing
        long moved = 0;                      // slabs that changed size
        uint64_t bytes = 0;                  // read from the disk
        double waited = 0;                   // seconds wait() took, all threads together
    };

    ExpertStream() = default;
    ExpertStream(const ExpertStream&) = delete;
    ExpertStream& operator=(const ExpertStream&) = delete;
    ~ExpertStream() { close(); }

    // layers[l]: the matrices of layer l's experts (none: a layer without)
    bool open(const std::vector<std::string>& files, const std::vector<std::vector<Matrix>>& layers, int n_expert,
              const Options& o, std::string& err) {
        close();
        o_ = o;
        layers_ = layers;
        n_expert_ = n_expert;
        n_files_ = files.size();
        // the sizes of an expert's room, each matrix from the page it may start in to the one it may end in
        cls_.assign(layers.size(), -1);
        for (size_t l = 0; l < layers.size(); ++l) {
            if (layers[l].empty()) continue;
            size_t n = 0;
            for (const Matrix& m : layers[l]) {
                if (m.file < 0 || (size_t) m.file >= n_files_ || m.n == 0) { err = "layer " + std::to_string(l) + ": a matrix without bytes"; return false; }
                n += pages(m.n) + PAGE;
            }
            size_t c = 0;
            while (c < room_.size() && room_[c] != n) ++c;
            if (c == room_.size()) room_.push_back(n);
            cls_[l] = (int) c;
        }
        if (room_.empty()) { err = "no experts"; return false; }
        const size_t largest = *std::max_element(room_.begin(), room_.end());
        const size_t slab = pages(std::max(o_.slab, largest));
        const size_t n_slab = o_.ram / slab;
        if (n_slab < room_.size()) { err = "too little RAM for the experts"; return false; }
        o_.slab = slab;
        o_.read = std::max(pages(o_.read), PAGE);
        per_slab_ = (int) (slab / *std::min_element(room_.begin(), room_.end()));
        for (int t = 0; t < std::max(1, o_.threads); ++t)
            for (const std::string& f : files) {
                const Handle h = open_file(f, o_.direct);
                if (h == BAD) { err = "can't open " + f; close(); return false; }
                h_.push_back(h);
            }
        slabs_.resize(n_slab);
        for (Slab& s : slabs_) {
            s.p = (uint8_t*) (o_.alloc ? o_.alloc(slab) : ::operator new(slab, std::align_val_t(PAGE), std::nothrow));
            if (!s.p) { err = "not enough RAM for the experts"; close(); return false; }
        }
        slots_ = std::vector<Slot>(n_slab * (size_t) per_slab_);
        of_.assign(layers.size() * (size_t) n_expert, -1);
        score_.assign(of_.size(), 0.0);
        // at first every size has the share its experts are of the model
        std::vector<double> all(room_.size(), 0.0);
        for (int c : cls_)
            if (c >= 0) all[(size_t) c] += (double) room_[(size_t) c];
        const std::vector<int> share = shares(all);
        size_t k = 0;
        for (size_t c = 0; c < share.size(); ++c)
            for (int i = 0; i < share[c]; ++i) cut(k++, (int) c);
        stop_ = false;
        for (int t = 0; t < std::max(1, o_.threads); ++t) readers_.emplace_back([this, t] { reader(t); });
        return true;
    }
    bool on() const { return !readers_.empty(); }
    size_t experts_held() const { return (size_t) std::count_if(of_.begin(), of_.end(), [](int s) { return s >= 0; }); }
    void clear_stats() { st_ = {}; waited_us_ = 0; bytes_ = 0; }
    Stats stats() const {
        Stats s = st_;
        s.bytes = bytes_.load();
        s.waited = (double) waited_us_.load() * 1e-6;
        return s;
    }

    // the n experts layer l runs now: slot[i] is where expert e[i] is or will be, held until release.  False: too many are
    // held already (none of these is then)
    bool need(int l, const int* e, int n, int* slot) {
        drop_guesses(l, e, n);
        for (int i = 0; i < n; ++i) {
            const size_t x = key(l, e[i]);
            score_[x] += weight_;
            ++st_.needed;
            int s = of_[x];
            if (s >= 0) {
                Slot& h = slots_[(size_t) s];
                if (h.left.load(std::memory_order_acquire) != 0) { ++st_.coming; hurry(s); }
                else if (h.failed.load(std::memory_order_acquire) && h.held == 0) ask(s, true);   // (tried again)
                else ++st_.here;
            } else {
                while ((s = place(l, e[i])) < 0 && make_room(cls_[(size_t) l])) {}
                if (s < 0) {
                    for (int j = 0; j < i; ++j) --slots_[(size_t) slot[j]].held;
                    return false;
                }
                ask(s, true);
            }
            ++slots_[(size_t) s].held;
            slot[i] = s;
        }
        return true;
    }
    // the n experts layer l will likely run, the likeliest first: read once nothing needed is waiting
    void guess(int l, const int* e, int n) {
        for (int i = 0; i < n; ++i) {
            if (of_[key(l, e[i])] >= 0) continue;
            const int s = place(l, e[i]);
            if (s < 0) return;
            slots_[(size_t) s].guess = true;
            guesses_.push_back(s);
            ++st_.guessed;
            ask(s, false);
        }
    }
    void release(const int* slot, int n) {
        for (int i = 0; i < n; ++i) --slots_[(size_t) slot[i]].held;
    }
    // a token is done
    void step() {
        weight_ *= std::exp2(1.0 / o_.half_life);
        if (weight_ > 1e100) {
            for (double& s : score_) s /= weight_;
            weight_ = 1.0;
        }
        if (++steps_ % 16 == 0) balance();
    }
    // picks from before, as so many tokens' worth: what a new chat starts with
    void seed(int l, int e, double tokens) { score_[key(l, e)] += tokens * weight_; }

    // matrix m of a held expert once all of it is here; nullptr: it couldn't be read
    const uint8_t* wait(int slot, int m) {
        Slot& s = slots_[(size_t) slot];
        if (s.left.load(std::memory_order_acquire) != 0) landed(s);
        return s.failed.load(std::memory_order_acquire) ? nullptr : s.p + s.data[m];
    }
    // waits for every read asked for, the guesses' too
    void settle() {
        std::unique_lock<std::mutex> lk(m_);
        landed_.wait(lk, [&] { return now_.empty() && later_.empty() && busy_ == 0; });
    }
    bool here(int slot) const { return slots_[(size_t) slot].left.load(std::memory_order_acquire) == 0; }

private:
    static constexpr size_t PAGE = 4096;
    static constexpr int MOST = 4;           // matrices of an expert
#if defined(_WIN32)
    using Handle = HANDLE;
    static inline const Handle BAD = INVALID_HANDLE_VALUE;
    static Handle open_file(const std::string& f, bool direct) {
        return CreateFileA(f.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, direct ? FILE_FLAG_NO_BUFFERING : 0, nullptr);
    }
    static void shut(Handle h) { CloseHandle(h); }
#else
    using Handle = int;
    static constexpr Handle BAD = -1;
    static Handle open_file(const std::string& f, bool direct) {
        const int h = direct ? ::open(f.c_str(), O_RDONLY | O_DIRECT) : -1;
        return h >= 0 ? h : ::open(f.c_str(), O_RDONLY);   // (a file system without it)
    }
    static void shut(Handle h) { ::close(h); }
#endif
    struct Slot {
        int x = -1;                          // the expert, layer * n_expert + its number
        int held = 0;
        bool guess = false;                  // held for a guess its layer hasn't answered yet
        uint8_t* p = nullptr;                // nullptr: not a slot of its slab's size
        size_t data[MOST] = {};
        int reads = 0;                       // of the expert, and those not done yet
        std::atomic<int> left{0};
        std::atomic<bool> failed{false};
    };
    struct Slab { uint8_t* p = nullptr; int cls = -1; };
    struct Read { int slot; int file; uint64_t at; size_t n, least; uint8_t* to; };

    static size_t pages(size_t n) { return (n + PAGE - 1) / PAGE * PAGE; }
    size_t key(int l, int e) const { return (size_t) l * (size_t) n_expert_ + (size_t) e; }

    void close() {
        { std::lock_guard<std::mutex> lk(m_); stop_ = true; now_.clear(); later_.clear(); }
        work_.notify_all();
        for (std::thread& t : readers_) t.join();
        readers_.clear();
        for (const Handle h : h_) shut(h);
        h_.clear();
        for (const Slab& s : slabs_)
            if (s.p) {
                if (o_.alloc) { if (o_.free) o_.free(s.p, o_.slab); }
                else ::operator delete(s.p, std::align_val_t(PAGE));
            }
        slabs_.clear();
        slots_.clear();
        guesses_.clear();
        room_.clear();
        weight_ = 1.0;
        steps_ = 0;
        clear_stats();
    }

    // slab k, whose slots are all free, for experts of size c
    void cut(size_t k, int c) {
        slabs_[k].cls = c;
        const int n = (int) (o_.slab / room_[(size_t) c]);
        for (int i = 0; i < per_slab_; ++i) {
            Slot& s = slots_[k * (size_t) per_slab_ + (size_t) i];
            s.x = -1;
            s.p = i < n ? slabs_[k].p + (size_t) i * room_[(size_t) c] : nullptr;
        }
    }
    // the slabs shared out by `want`, one at least each
    std::vector<int> shares(const std::vector<double>& want) const {
        const int n = (int) slabs_.size(), k = (int) want.size();
        const double sum = std::max(std::accumulate(want.begin(), want.end(), 0.0), 1e-300);
        std::vector<int> s((size_t) k, 1);
        for (int left = n - k; left > 0; --left) {
            int best = 0;
            for (int c = 1; c < k; ++c)
                if (want[(size_t) c] / sum * n - s[(size_t) c] > want[(size_t) best] / sum * n - s[(size_t) best]) best = c;
            ++s[(size_t) best];
        }
        return s;
    }
    bool free_to_go(const Slot& s) const { return s.held == 0 && !s.guess && s.left.load(std::memory_order_acquire) == 0; }

    // a slot for expert e of layer l: an empty one of its size, or the one of the expert picked least.  -1: none can go
    int place(int l, int e) {
        const int c = cls_[(size_t) l];
        int best = -1;
        for (size_t k = 0; k < slabs_.size(); ++k) {
            if (slabs_[k].cls != c) continue;
            for (size_t i = k * (size_t) per_slab_; i < (k + 1) * (size_t) per_slab_ && slots_[i].p; ++i) {
                const Slot& s = slots_[i];
                if (!free_to_go(s)) continue;
                if (s.x < 0) { best = (int) i; k = slabs_.size() - 1; break; }
                if (best < 0 || score_[(size_t) s.x] < score_[(size_t) slots_[(size_t) best].x]) best = (int) i;
            }
        }
        if (best < 0) return -1;
        Slot& s = slots_[(size_t) best];
        if (s.x >= 0) of_[(size_t) s.x] = -1;
        s.x = (int) key(l, e);
        of_[(size_t) s.x] = best;
        return best;
    }
    // reads all of the slot's expert
    void ask(int slot, bool now) {
        Slot& s = slots_[(size_t) slot];
        const int l = s.x / n_expert_, e = s.x % n_expert_;
        std::vector<Read> r;
        size_t to = 0;
        const std::vector<Matrix>& ms = layers_[(size_t) l];
        for (size_t m = 0; m < ms.size(); ++m) {
            const uint64_t at = ms[m].at + (uint64_t) e * ms[m].n, from = at / PAGE * PAGE;
            const size_t skip = (size_t) (at - from), whole = pages(skip + ms[m].n);
            s.data[m] = to + skip;
            for (size_t o = 0; o < whole; o += o_.read)
                r.push_back({slot, ms[m].file, from + o, std::min(o_.read, whole - o), std::min(o_.read, skip + ms[m].n - o), s.p + to + o});
            to += whole;
        }
        s.reads = (int) r.size();
        s.failed.store(false, std::memory_order_relaxed);
        s.left.store((int) r.size(), std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(m_);
            for (const Read& x : r) (now ? now_ : later_).push_back(x);
        }
        if (r.size() > 1) work_.notify_all();
        else work_.notify_one();
    }
    // a guess that came true: what is left of its reads goes with those needed
    void hurry(int slot) {
        std::lock_guard<std::mutex> lk(m_);
        for (auto it = later_.begin(); it != later_.end();) {
            if (it->slot != slot) { ++it; continue; }
            now_.push_back(*it);
            it = later_.erase(it);
        }
    }
    // layer l's router has picked: its other guesses go
    void drop_guesses(int l, const int* e, int n) {
        for (size_t i = 0; i < guesses_.size();) {
            const Slot& s = slots_[(size_t) guesses_[i]];
            if (s.x / n_expert_ != l) ++i;
            else drop_guess(i, std::find(e, e + n, s.x % n_expert_) != e + n);
        }
    }
    // guess i is answered.  One that didn't come true goes unread if nothing of it has begun
    void drop_guess(size_t i, bool came_true) {
        const int k = guesses_[i];
        Slot& s = slots_[(size_t) k];
        s.guess = false;
        guesses_.erase(guesses_.begin() + (std::ptrdiff_t) i);
        if (came_true) return;
        const auto its = [&](const Read& r) { return r.slot == k; };
        std::lock_guard<std::mutex> lk(m_);
        if (std::count_if(later_.begin(), later_.end(), its) != s.reads) { ++st_.unused; return; }
        later_.erase(std::remove_if(later_.begin(), later_.end(), its), later_.end());
        of_[(size_t) s.x] = -1;
        s.x = -1;
        s.left.store(0, std::memory_order_release);
        ++st_.dropped;
    }
    // no slot of size c can go for an expert that is needed: the last guess gives up its own, or a read nobody waits for ends.
    // False: every one is held
    bool make_room(int c) {
        for (size_t i = guesses_.size(); i-- > 0;)
            if (slabs_[(size_t) (guesses_[i] / per_slab_)].cls == c) { drop_guess(i, false); return true; }
        for (size_t i = 0; i < slots_.size(); ++i) {
            Slot& s = slots_[i];
            if (slabs_[i / (size_t) per_slab_].cls != c || !s.p || s.held != 0 || s.left.load(std::memory_order_acquire) == 0) continue;
            landed(s);
            return true;
        }
        return false;
    }
    void landed(const Slot& s) {
        const auto t = std::chrono::steady_clock::now();
        std::unique_lock<std::mutex> lk(m_);
        landed_.wait(lk, [&] { return s.left.load(std::memory_order_acquire) == 0; });
        waited_us_ += std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t).count();
    }

    // moves a slab to the size whose experts among those picked most have too few, from the one that has too many
    void balance() {
        if (room_.size() < 2) return;
        const auto worth = [&](size_t x) { return score_[x] / (double) room_[(size_t) cls_[x / (size_t) n_expert_]]; };
        order_.clear();
        for (size_t x = 0; x < score_.size(); ++x)
            if (score_[x] > 0) order_.push_back((int) x);
        std::sort(order_.begin(), order_.end(), [&](int a, int b) { return worth((size_t) a) > worth((size_t) b); });
        std::vector<double> want(room_.size(), 0.0);
        size_t left = slabs_.size() * o_.slab;
        for (int x : order_) {
            const size_t c = (size_t) cls_[(size_t) x / (size_t) n_expert_];
            if (room_[c] > left) break;
            left -= room_[c];
            want[c] += (double) room_[c];
        }
        std::vector<int> over = shares(want);
        for (int& n : over) n = -n;
        for (const Slab& s : slabs_) ++over[(size_t) s.cls];
        const size_t from = (size_t) (std::max_element(over.begin(), over.end()) - over.begin());
        const size_t to = (size_t) (std::min_element(over.begin(), over.end()) - over.begin());
        if (over[from] < 1 || over[to] > -1) return;
        // (its slab whose experts are picked least)
        int best = -1;
        double least = 0;
        for (size_t k = 0; k < slabs_.size(); ++k) {
            if (slabs_[k].cls != (int) from) continue;
            double sum = 0;
            bool can = true;
            for (size_t i = k * (size_t) per_slab_; can && i < (k + 1) * (size_t) per_slab_ && slots_[i].p; ++i) {
                can = free_to_go(slots_[i]);
                if (slots_[i].x >= 0) sum += score_[(size_t) slots_[i].x];
            }
            if (can && (best < 0 || sum < least)) { best = (int) k; least = sum; }
        }
        if (best < 0) return;
        for (size_t i = (size_t) best * (size_t) per_slab_; i < (size_t) (best + 1) * (size_t) per_slab_; ++i)
            if (slots_[i].x >= 0) of_[(size_t) slots_[i].x] = -1;
        cut((size_t) best, (int) to);
        ++st_.moved;
    }

    void reader(int t) {
        for (;;) {
            Read r;
            {
                std::unique_lock<std::mutex> lk(m_);
                work_.wait(lk, [&] { return stop_ || !now_.empty() || !later_.empty(); });
                if (stop_) return;
                std::deque<Read>& q = now_.empty() ? later_ : now_;
                r = q.front();
                q.pop_front();
                ++busy_;
            }
            Slot& s = slots_[(size_t) r.slot];
            if (!read_all(h_[(size_t) t * n_files_ + (size_t) r.file], r.at, r.to, r.n, r.least)) s.failed.store(true, std::memory_order_release);
            bytes_ += r.n;
            {   // (under the lock: a wait that has just found it missing isn't asleep yet)
                std::lock_guard<std::mutex> lk(m_);
                --busy_;
                if (s.left.fetch_sub(1, std::memory_order_acq_rel) != 1) continue;
            }
            landed_.notify_all();
        }
    }
    // up to n bytes, at least `least`
    static bool read_all(Handle h, uint64_t at, uint8_t* d, size_t n, size_t least) {
        for (size_t have = 0; have < least;) {
#if defined(_WIN32)
            OVERLAPPED ov{};
            ov.Offset = (DWORD) at;
            ov.OffsetHigh = (DWORD) (at >> 32);
            DWORD got = 0;
            if (!ReadFile(h, d, (DWORD) n, &got, &ov) || got == 0) return false;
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

    Options o_;
    std::vector<std::vector<Matrix>> layers_;
    int n_expert_ = 0, per_slab_ = 0;
    size_t n_files_ = 0;
    std::vector<int> cls_;                   // layer -> its experts' size, -1: none
    std::vector<size_t> room_;               // size -> the bytes a slot takes
    std::vector<Slab> slabs_;
    std::vector<Slot> slots_;                // [slab][per_slab_]
    std::vector<int> of_;                    // expert -> its slot, -1
    std::vector<double> score_;              // expert -> its picks, each worth weight_ as it was made
    std::vector<int> guesses_, order_;       // the slots held for a guess; balance's
    double weight_ = 1.0;
    long steps_ = 0;
    Stats st_;
    std::atomic<uint64_t> bytes_{0};
    std::atomic<long long> waited_us_{0};

    std::vector<Handle> h_;                  // [thread][file]
    std::vector<std::thread> readers_;
    std::mutex m_;                           // the queues, and the end of a slot's last read
    std::condition_variable work_, landed_;
    std::deque<Read> now_, later_;
    int busy_ = 0;                           // reads under way
    bool stop_ = false;
};

}  // namespace strata::moe
