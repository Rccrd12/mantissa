// include/strata/moe/read_ahead.hpp - what a prompt's batch asks of the model's file before the engine needs it, and how
// much of the prompt the expert cache remembers after (nemochonk_main.cu's moe_grouped and prompt_done).  Host code only:
// tests/moe/read_ahead_test.cpp runs without a GPU.
//
// A batch of 2,048 tokens picks nearly every expert of a layer, so the next layers' are read whole, but for those the
// GPU's cache holds.  A chat message of 30 tokens picks 300 at most of a layer's 512: read whole, its layers brought in
// experts nobody had picked, and with a file larger than the RAM those pushed out the ones the answer needs.  Such a
// batch asks for each layer's own picks, once the router has made them.
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

namespace strata::moe {

using ByteRange = std::pair<const void*, size_t>;

// whether a batch that picked `picked` of a layer's experts is worth reading the next layers whole: min_pct percent of
// them or more (0: always)
inline bool read_layers_whole(int picked, int n_expert, int min_pct) {
    return (long long) picked * 100 >= (long long) n_expert * min_pct;
}

// how far the cache's pick counts are shifted right once a prompt of n tokens is read: the prompt then weighs about
// what 16 generated tokens do, whatever its length, and a short message leaves the conversation's counts as they were.
// 8 from 4,096 tokens on (`most`, NEMO_FREQ_SHIFT; 31 clears the counts after any prompt)
inline int prompt_fade_shift(int n, int most) {
    if (most >= 31) return most;
    int s = 0;
    while (s < most && (n >> (s + 5)) > 0) ++s;   // (log2(n / 16), rounded down)
    return s;
}

// the experts want marks, `bytes` each from base on: a range for each run of neighbours, added to out
inline void expert_ranges(const uint8_t* base, size_t bytes, const std::vector<char>& want, std::vector<ByteRange>& out) {
    if (base == nullptr || bytes == 0) return;
    const size_t n = want.size();
    for (size_t e = 0; e < n;) {
        if (!want[e]) { ++e; continue; }
        size_t z = e + 1;
        while (z < n && want[z]) ++z;
        out.emplace_back(base + e * bytes, (z - e) * bytes);
        e = z;
    }
}

// a layer's experts want marks, as the prompt takes them: `per` experts' up matrices, then their down ones, then the
// next `per` (0: every up matrix first) - an expert runs only once both of its matrices are in
inline void layer_ranges(const uint8_t* up, size_t up_bytes, const uint8_t* dn, size_t dn_bytes, const std::vector<char>& want,
                         int per, std::vector<ByteRange>& out) {
    const size_t n = want.size(), step = per > 0 ? (size_t) per : n;
    for (size_t e = 0; e < n; e += step) {
        const std::vector<char> w(want.begin() + (std::ptrdiff_t) e, want.begin() + (std::ptrdiff_t) (e + step < n ? e + step : n));
        expert_ranges(up ? up + e * up_bytes : nullptr, up_bytes, w, out);
        expert_ranges(dn ? dn + e * dn_bytes : nullptr, dn_bytes, w, out);
    }
}

// the layers whose experts a thread or more read ahead, in order.  A layer the prompt has gone past, or a prompt that has
// ended, leaves nothing worth reading: what is queued for it is dropped, and the thread gives up what it has begun
class LayerReads {
public:
    struct Job {
        int layer = -1;
        long ticket = 0;
        std::vector<ByteRange> ranges;
    };
    void init(int n_layers) {
        n_ = n_layers;
        passed_.reset(new std::atomic<long>[(size_t) n_layers]);
        for (int i = 0; i < n_layers; ++i) passed_[(size_t) i].store(0);
    }
    bool ready() const { return n_ > 0; }
    bool queued(int layer) {
        std::lock_guard<std::mutex> lk(m_);
        return queued_locked(layer);
    }
    void push(int layer, std::vector<ByteRange>&& ranges) {
        {
            std::lock_guard<std::mutex> lk(m_);
            if (ranges.empty() || queued_locked(layer)) return;
            q_.push_back({layer, passed_[(size_t) layer].load(), std::move(ranges)});
        }
        cv_.notify_all();
    }
    // the next job, or its first `most` ranges (0: all), the rest left for the next pop; waits for one
    Job pop(size_t most = 0) {
        std::unique_lock<std::mutex> lk(m_);
        cv_.wait(lk, [&] { return !q_.empty(); });
        Job& f = q_.front();
        if (most > 0 && f.ranges.size() > most) {
            Job j{f.layer, f.ticket, {f.ranges.begin(), f.ranges.begin() + (std::ptrdiff_t) most}};
            f.ranges.erase(f.ranges.begin(), f.ranges.begin() + (std::ptrdiff_t) most);
            return j;
        }
        Job j = std::move(f);
        q_.pop_front();
        return j;
    }
    bool wanted(const Job& j) const { return passed_[(size_t) j.layer].load(std::memory_order_acquire) == j.ticket; }
    void passed(int layer) {
        std::lock_guard<std::mutex> lk(m_);
        passed_[(size_t) layer].fetch_add(1, std::memory_order_release);
        for (auto it = q_.begin(); it != q_.end();) it = it->layer == layer ? q_.erase(it) : it + 1;
    }
    void drop_all() {
        std::lock_guard<std::mutex> lk(m_);
        for (int i = 0; i < n_; ++i) passed_[(size_t) i].fetch_add(1, std::memory_order_release);
        q_.clear();
    }

private:
    bool queued_locked(int layer) const {
        for (const Job& j : q_)
            if (j.layer == layer) return true;
        return false;
    }
    int n_ = 0;
    std::unique_ptr<std::atomic<long>[]> passed_;   // how many times each layer has been gone past
    std::mutex m_;
    std::condition_variable cv_;
    std::deque<Job> q_;
};

}  // namespace strata::moe
