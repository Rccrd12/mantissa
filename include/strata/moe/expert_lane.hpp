// include/strata/moe/expert_lane.hpp - a layer's experts on the CPU lane (cpu_lane.hpp's rows and pool): gate and up,
// act(gate) x up (or relu(up)^2), down, and each token's weighted sum, in one batch of the pool, whatever the model's shapes and types.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "strata/moe/cpu_lane.hpp"

namespace strata::moe::cpu {

class ExpertLane {
public:
    /// A layer's experts in host memory, one after another: gu the gate's rows then the up's (gateless: the up's alone),
    /// dn the down's.
    struct Layer {
        const uint8_t *gu, *dn;
        size_t gu_bytes, dn_bytes;   // (an expert's)
        size_t gu_row, dn_row;       // (a row's)
        int gu_type, dn_type;
        int n_embd, n_ff;
        bool silu;                   // (else GELU)
        bool gateless = false;       // no gate: relu(up)^2 (Nemotron 3's)
    };
    /// Expert e for token t, its output times w.
    struct Job { int e, t; float w; };
    /// out[t] = the sum over t's jobs, in their order, of w x expert(z[t]); T rows of n_embd values each, zeros for a
    /// token without jobs.  An expert more tokens chose is read from memory once.
    void run(Pool& pool, const Layer& l, const std::vector<Job>& jobs, int T, const float* z, float* out);

private:
    // (kept from layer to layer: a layer's allocations cost as much as a small expert)
    std::vector<Q8> zq_, aq_;
    std::vector<char> need_;
    std::vector<float> gu_, act_, y_;
    std::vector<int> ord_, start_;
    struct Item { int g, r0, r1; bool down; };
    std::vector<Item> items_;
    struct Counts {
        std::unique_ptr<std::atomic<int>[]> n;
        size_t size = 0;
        void set(size_t count, int to);
    };
    Counts piece_, hidden_, range_;
    std::atomic<uint64_t> sink_{0};
};

}  // namespace strata::moe::cpu
