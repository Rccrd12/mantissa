// include/strata/moe/group_launch.cuh - a group of a prompt pass's experts (prompt_groups.hpp) on the GPU: their weights where
// they are or side by side, both products in one launch each, the rows added into their tokens' sums.  The formula between
// the products is the engine's.
#pragma once

#include "strata/moe/prompt_groups.hpp"
#include "strata/prefill/moe_mmq.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <utility>

namespace strata::moe {

constexpr int GROUP_BLOCK = 256;   // (the kernels' threads a block)

// The weights of a group's experts, from[i] to place i of dst, stride16 apart: used16 of 16 bytes each, a thread each
constexpr int GROUP_MAX = 32;
struct GroupSlots { const uint4* p[GROUP_MAX]; };
__global__ void k_group_weights(GroupSlots from, uint4* __restrict__ dst, size_t stride16, size_t used16) {
    const uint4* a = from.p[blockIdx.y];
    uint4* d = dst + (size_t) blockIdx.y * stride16;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < used16; i += (size_t) gridDim.x * blockDim.x) d[i] = a[i];
}

// The group's rows y into their tokens' sums: block b is token tok[b], its rows row[first[b]] .. in the experts' order, each
// added as an expert a launch would add it (the same bits, in that order)
__global__ void k_group_add(const float* __restrict__ y, const int* __restrict__ tok, const int* __restrict__ first,
                            const int* __restrict__ row, const float* __restrict__ w, float* __restrict__ dst, int n) {
    const int b = blockIdx.x, r0 = first[b], r1 = first[b + 1];
    float* a = dst + (size_t) tok[b] * n;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float v = a[i];
        for (int r = r0; r < r1; ++r) v += w[r] * y[(size_t) row[r] * n + i];
        a[i] = v;
    }
}

// What a layer's groups read and write, on the GPU
struct GroupLayer {
    int up_type = -1, down_type = -1;            // the matrices' GGML types
    int n_embd = 0, n_up = 0, n_ff = 0;          // up [n_up][n_embd] (the gate in it, if any), down [n_embd][n_ff]
    size_t stride = 0, down_at = 0;              // from an expert to the next; from its up matrix to its down
    const float* x = nullptr;                    // [T][n_embd]: the experts' input
    const int *tok = nullptr, *row = nullptr, *ints = nullptr;   // group_tables' tok, row, ints
    const float* wt = nullptr;                   // ... and wt_by_token
    const int32_t* ids = nullptr;                // 0, 1, 2, ..: MMQ's rows
    void *xq = nullptr, *hq = nullptr;           // the products' quantized inputs (may be the same memory)
    float *up = nullptr, *hidden = nullptr, *down = nullptr;   // up's rows, what `act` makes of them, down's
    // `act` is silu(gate) * up, or gelu(gate) * up, its rows gate then up, and glu_supported(up_type, n_ff): up's product writes
    // hidden at once, neither `up` nor `act` used
    bool swiglu = false, geglu = false;
    float* sum = nullptr;                        // [T][n_embd]: added to
};

// Group g.  weights(down): its experts' up or down matrices, l.stride apart - or, with at, each at[i] bytes after it (where
// own_addresses()) - asked for just before their product.  act(rows): l.hidden [rows][n_ff] from l.up [rows][n_up], on stream
// s; or, true, l.hq from it already
template <class Weights, class Act>
void run_group_of(strata::prefill::mmq::Context& ctx, const GroupLayer& l, const Group& g, Weights&& weights, Act&& act, cudaStream_t s,
                  const int64_t* at = nullptr) {
    namespace mq = strata::prefill::mmq;
    mq::Product pr;
    pr.n = g.n; pr.bounds = l.ints + g.bnd; pr.ids = l.ids; pr.total_rows = g.rows; pr.max_rows = g.most;
    pr.expert_bytes = l.stride; pr.tile_rows = g.tile; pr.at = at;
    mq::quantize(l.x, l.tok + g.at, l.xq, l.up_type, l.n_embd, l.n_embd, g.rows, s);
    pr.w = weights(false); pr.type = l.up_type; pr.w_rows = l.n_up; pr.w_cols = l.n_embd;
    pr.xq = l.xq;
    bool rounded = false;
    if (l.swiglu || l.geglu) {
        pr.dst = l.hidden; pr.ld_dst = l.n_ff;
        if (l.geglu) ctx.run_geglu(pr, s);
        else ctx.run_glu(pr, std::numeric_limits<float>::infinity(), s);
    } else {
        pr.dst = l.up; pr.ld_dst = l.n_up;
        ctx.run(pr, s);
        if constexpr (std::is_same_v<decltype(act(g.rows)), bool>) rounded = act(g.rows);
        else act(g.rows);
    }
    if (!rounded) mq::quantize(l.hidden, nullptr, l.hq, l.down_type, l.n_ff, l.n_ff, g.rows, s);
    pr.w = weights(true); pr.type = l.down_type; pr.w_rows = l.n_embd; pr.w_cols = l.n_ff;
    pr.xq = l.hq; pr.dst = l.down; pr.ld_dst = l.n_embd;
    ctx.run(pr, s);
    k_group_add<<<g.n_tok, GROUP_BLOCK, 0, s>>>(l.down, l.ints + g.tok, l.ints + g.tok + g.n_tok, l.row + g.at, l.wt + g.at,
                                                l.sum, l.n_embd);
}
// Group g, its experts' weights from w on
template <class Act>
void run_group(strata::prefill::mmq::Context& ctx, const GroupLayer& l, const Group& g, const uint8_t* w, Act&& act, cudaStream_t s,
               const int64_t* at = nullptr) {
    run_group_of(ctx, l, g, [&](bool down) { return w + (down ? l.down_at : 0); }, std::forward<Act>(act), s, at);
}

}  // namespace strata::moe
