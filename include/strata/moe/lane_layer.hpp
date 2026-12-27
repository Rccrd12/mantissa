// include/strata/moe/lane_layer.hpp - a layer's experts on the CPU, for the engines whose experts are a gate / up matrix
// and a down one (mantissa-gemma4's models): cpu_lane.hpp's rows, and the experts a layer is likely to need read into
// the cores' caches before it asks for them.
//
// A layer's router, given the layer's input before its attention, already names most of the experts it will pick.  RAM
// is what holds the CPU back on 4-bit experts (62 GB/s from RAM, 137 from cache on a Core Ultra 9 285H), and it rests
// while the GPU does the attention: guess() has every thread read its part of the likely experts then, and run() gives
// each thread the rows it read.  A wrong guess costs only that reading: run() computes what it is asked for.
#pragma once

#include "strata/moe/cpu_lane.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace strata::moe::cpu {

/// A layer's experts in host memory: expert e's gate then up rows at gu + e gu_bytes, its down rows at dn + e dn_bytes.
struct LaneExperts {
    int gu_type = -1, dn_type = -1, n_embd = 0, n_ff = 0;
    size_t gu_row = 0, dn_row = 0, gu_bytes = 0, dn_bytes = 0;
    const uint8_t *gu = nullptr, *dn = nullptr;
    bool silu = false;   // the gate's activation: SiLU, or GELU's tanh form
};

/// Token t takes expert e with weight w.
struct LaneJob {
    int e, t;
    float w;
};

/// y = act(g) * u, n values
void gated(const float* g, const float* u, float* y, int n, bool silu);

/// Two words another thread or the GPU writes: guess() stops as soon as either differs from what it was.
struct LaneStop {
    const volatile uint32_t *a = nullptr, *b = nullptr;
    uint32_t was_a = 0, was_b = 0;
    bool now() const { return (a && *a != was_a) || (b && *b != was_b); }
};

class LaneLayer {
public:
    explicit LaneLayer(Pool& pool);
    /// Whether run() takes experts of this shape (n_ff a multiple of 64, types rows() reads).
    static bool takes(const LaneExperts& x);
    /// Reads experts ids[0 .. n - 1] of `layer`, the likeliest first, into the caches of the threads that will compute
    /// them, max_bytes at most, until `stop`.  Ids below 0 are skipped, repeated ones read once.
    void guess(const LaneExperts& x, int layer, const int32_t* ids, int n, size_t max_bytes, const LaneStop& stop);
    /// out[t] = sum of w * expert e (z[t]) over the jobs, t < T; z and out are [T][n_embd].
    void run(const LaneExperts& x, int layer, const LaneJob* jobs, int nj, int T, const float* z, float* out);

    // since the start: experts read ahead, those run() then computed, all it computed, and the bytes read ahead
    long guessed = 0, guessed_right = 0, computed = 0;
    double guess_s = 0, run_s = 0, guess_bytes = 0, run_bytes = 0;

private:
    static constexpr int kRows = 64;      // rows an item (of the gate and of the up, or of the down)
    static constexpr int kThreads = 64;   // threads with a queue of their own
    static constexpr int kGroups = 512;   // experts a call
    struct alignas(64) Head { std::atomic<int> v{0}; };
    struct Queue {
        std::vector<int> items;
        Head next;
        void clear() { items.clear(); next.v.store(0, std::memory_order_relaxed); }
    };
    int thread_index();

    Pool& pool_;
    uint64_t id_;                        // (this lane's, for the threads' indices)
    std::atomic<int> n_threads_{0};
    std::unique_ptr<Queue[]> gu_q_, dn_q_;   // [kThreads + 1]: the last one anybody's
    std::unique_ptr<std::atomic<int>[]> left_, block_left_;
    // the last guess: its layer, its experts and who read each of their items
    int g_layer_ = -1;
    std::vector<int> g_ids_;
    std::vector<int8_t> g_owner_;
    // run()'s buffers, kept from layer to layer
    std::vector<Q8> zq_, aq_;
    std::vector<float> gu_, act_, y_;
    std::vector<int> order_, start_;
    std::vector<char> need_;
};

}  // namespace strata::moe::cpu
