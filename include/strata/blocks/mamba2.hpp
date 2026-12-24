// include/strata/blocks/mamba2.hpp - the Mamba-2 mixer (NVIDIA's Nemotron 3 family, `nemotron_h_moe`) as a building
// block, beside the attention ones (attn_blocks.hpp).
//
// A layer reads its rows through one projection into a gate z, the values x, the state's input and output vectors B and
// C and a step dt a head; x, B and C pass a causal convolution over d_conv tokens; a state [n_head][head][d_state] then
// takes each token in turn (state = state * exp(dt * A) + dt * B * x, y = C . state + D * x), and y, gated by silu(z)
// and normed in groups, goes through the output projection.
//
// A state cannot give tokens back as a KV cache does, and a drafter's refused guesses or a conversation that changes
// its last words need that.  So a pass leaves the state kMambaKeep tokens short of its end and keeps those tokens'
// inputs in the history; the next pass says how many of them hold (`replay`) and takes them again before its own.
//
// tests/blocks/mamba2_test.cu checks it against a CPU reference written the plain way.
#pragma once

#include "strata/blocks/attn_blocks.hpp"
#include "strata/core/model_spec.hpp"

#include <cstddef>
#include <functional>

namespace strata::blocks {

/// The tokens a pass keeps in the history (all of them in a context that is still shorter), so the most a context can go
/// back without a copy of the state.
constexpr int kMambaKeep = 16;
/// How many the history holds after a pass of T tokens that took `replay` of them again.
constexpr int mamba2_kept(int replay, int T) { return replay + T < kMambaKeep ? replay + T : kMambaKeep; }

struct Mamba2Weights {
    Linear in, out;                       ///< [n_embd -> 2 d_inner + 2 n_group d_state + n_head], [d_inner -> n_embd]
    const float* attn_norm = nullptr;     ///< [n_embd]
    const float* conv = nullptr;          ///< [d_inner + 2 n_group d_state][d_conv], the oldest token first
    const float* conv_b = nullptr;        ///< [d_inner + 2 n_group d_state]
    const float* dt_b = nullptr;          ///< [n_head]
    const float* a = nullptr;             ///< [n_head], negative
    const float* d = nullptr;             ///< [n_head]
    const float* norm = nullptr;          ///< [d_inner]
};

/// One layer's state: zeros at the start of a context.
struct Mamba2State {
    float* ssm = nullptr;                 ///< [n_head][head][d_state]
    float* hist = nullptr;                ///< the projection's rows (without z) before the next token, the oldest first:
                                          ///< the convolution's d_conv - 1, then up to kMambaKeep the state has not taken
};
std::size_t mamba2_ssm_bytes(const core::AttnSpec& a);
std::size_t mamba2_hist_bytes(const core::AttnSpec& a);

/// Bytes of scratch a forward of up to `max_t` tokens needs.
std::size_t mamba2_scratch_bytes(const core::AttnSpec& a, int n_embd, int max_t);

/// An engine's own product for the two projections: y [T][n_out] = W x [T][n_in]; false: linear()'s.
using Product = std::function<bool(const Linear& w, const float* x, float* y, int T)>;

/// x [T][n_embd] -> out [T][n_embd].  `replay`: how many of the tokens in the history are still the context's, at most
/// mamba2_kept() of the pass before (read on the device from d_replay when not null: a CUDA graph's pass).  false (and a
/// message on stderr) for a shape the kernels do not take.
bool mamba2_forward(const core::AttnSpec& a, int n_embd, float eps, const Mamba2Weights& w, Mamba2State& st,
                    const float* x, float* out, int T, int replay, void* scratch, Stream s,
                    const int* d_replay = nullptr, const Product& product = {});

}  // namespace strata::blocks
