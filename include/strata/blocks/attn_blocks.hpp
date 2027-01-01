// include/strata/blocks/attn_blocks.hpp - the two attention layers most mixture-of-experts models are made of, as
// building blocks an engine puts together from a ModelSpec (include/strata/core/model_spec.hpp):
//
//   * GQA / MHA, over the whole context or a sliding window: Q, K, V projections, per-head Q / K RMS norms, rope (NEOX
//     or the interleaved form, frequency factors), a K / V cache in FP16 (a ring of `slots` positions: a sliding layer
//     needs only its window), causal attention with grouped KV heads, an optional logit soft-cap and per-head sinks,
//     the output projection;
//   * MLA (DeepSeek V2 / V3, Kimi K2, GLM-4.5's latent form): Q through its low-rank pair (or one projection), the KV
//     compressed to a latent row and a shared rope key per token - the cache holds only those, FP16 - and attention in
//     the latent space: W_kb absorbed into the query, W_vb applied to the latent sum after it.
//
// Both take the residual stream's rows (T tokens at positions pos0 .. pos0 + T - 1, after the cache's earlier
// positions), apply the layer's attention norm, and write the attention's output rows (before the residual add) - the
// engine's own residual, post-norms and FFN go around them.  The weights are on the GPU: F32, F16, or any type
// native_mmvq has a kernel for (the activations then go through Q8_1, as an engine's do).
//
// tests/blocks/attn_blocks_test.cu checks both against a CPU reference written the plain way (MLA's with K and V
// decompressed per head) on small synthetic layers.
#pragma once

#include "strata/core/model_spec.hpp"

#include <cstddef>
#include <functional>
#include <cstdint>

struct CUstream_st;

namespace strata::blocks {

using Stream = CUstream_st*;

/// A linear layer's weight on the GPU: n_out rows of n_in values (GGUF's layout), F32 (0), F16 (1), BF16 (30) or
/// quantized.
struct Linear {
    const void* w = nullptr;
    int type = 0;
    int n_in = 0, n_out = 0;
};

struct GqaWeights {
    Linear q, k, v, o;                    ///< v unused when the spec says V = K
    const float* attn_norm = nullptr;     ///< [n_embd] (nullptr: the rows come normed)
    const float* q_norm = nullptr;        ///< [head_k] when spec.q_norm
    const float* k_norm = nullptr;        ///< [head_k] when spec.k_norm
    const float* sinks = nullptr;         ///< [n_head] when spec.sinks
    const float* rope_freqs = nullptr;    ///< [n_rot / 2] when spec.rope.freq_factors
};

/// The K / V cache of one GQA layer: [slots][n_head_kv][head] FP16 each; position p in slot p % slots.
struct GqaCache {
    void* k = nullptr;
    void* v = nullptr;
    int slots = 0;
};

struct MlaWeights {
    Linear q_a, q_b;                      ///< the query's low-rank pair (spec.q_lora_rank > 0) ...
    Linear q;                             ///< ... or its one projection [n_embd -> n_head * head_k]
    Linear kv_a;                          ///< [n_embd -> kv_lora_rank + head_rope]
    Linear o;                             ///< [n_head * head_v -> n_embd]
    const float* attn_norm = nullptr;
    const float* q_a_norm = nullptr;      ///< [q_lora_rank]
    const float* kv_a_norm = nullptr;     ///< [kv_lora_rank]
    /// W_kb [n_head][kv_lora_rank][head_nope] and W_vb [n_head][head_v][kv_lora_rank] (GGUF's attn_k_b / attn_v_b), F32
    /// or F16 (kb_type / vb_type 0 / 1), or a GGUF's Q8_0 as head_q8_pack leaves it (8)
    const void* k_b = nullptr;
    const void* v_b = nullptr;
    int kb_type = 0, vb_type = 0;
};

/// W_kb and W_vb kept on their Q8_0 codes (kb_type / vb_type 8): whether rows of `cols` values can be, `head_q8_bytes(n)` for
/// n of them, packed from the file's blocks.  head_q8_f16: the same n values as FP16, on the device.
bool head_q8_ok(int cols);
std::size_t head_q8_bytes(std::size_t n);
void head_q8_pack(const std::uint8_t* q8_0, std::size_t n, std::uint8_t* out);
void head_q8_f16(const void* packed, std::size_t n, void* f16, Stream s);

/// The MLA cache: [slots][kv_lora_rank] latent rows and [slots][head_rope] rope keys, FP16.
struct MlaCache {
    void* latent = nullptr;
    void* k_rope = nullptr;
    int slots = 0;
};

/// mla_forward's attention alone, for a check of another path's: the products of the query [T][n_head * head_k] and of
/// the KV [T][kv_lora_rank + head_rope] (before its norm and the ropes) read from here, the heads' values
/// [T][n_head * head_v] written here, and neither w.o nor `out` used.
struct MlaGiven {
    const float *q = nullptr, *kva = nullptr;
    float* values = nullptr;
};

/// The attention in MLA's latent space by an engine's own kernel: from the queries [T][n_head][kv_lora_rank] and their
/// rope parts (rows n_head * head_k and head_k apart), both unscaled, over the cache, to the latent values
/// [T][n_head][kv_lora_rank]; false: the block's.
using MlaAttention = std::function<bool(const float* qlat, const float* qrope, float* olat, float scale)>;

/// What a pass has ready for its MLA layers (each null: the layer computes it).  angles: mla_angles' table for the pass's
/// tokens, [T][head_rope / 2] pairs of doubles, for layers of one head_rope and base; with it the layer's small kernels run
/// in two launches instead of seven, with the same bits.  normed: x after the attention's norm; normed8, for up to 8 tokens:
/// its Q8_1 copy (kernels/q8_1.cuh).
struct MlaPass {
    const void* angles = nullptr;
    const float* normed = nullptr;
    const void* normed8 = nullptr;
};
void mla_angles(const core::AttnSpec& a, void* angles, int T, int pos0, const int* d_pos, Stream s);

/// Bytes of scratch a forward of up to `max_t` tokens needs (one buffer, reused by both kinds).
std::size_t gqa_scratch_bytes(const core::AttnSpec& a, int n_embd, int max_t);
std::size_t mla_scratch_bytes(const core::AttnSpec& a, int n_embd, int max_t);

/// x [T][n_embd] -> out [T][n_embd].  false (and a message on stderr) for a shape the kernels do not take.
/// attn_softcap: the logits soft-capped at it before the softmax (0: none).
/// d_pos: the first position read on the device when not null (a CUDA graph's pass, captured once and replayed at
/// other positions); pos0 then only sizes the host's checks.
bool gqa_forward(const core::AttnSpec& a, int n_embd, float eps, float attn_softcap, const GqaWeights& w, GqaCache& c,
                 const float* x, float* out, int T, int pos0, void* scratch, Stream s, const int* d_pos = nullptr);
bool mla_forward(const core::AttnSpec& a, int n_embd, float eps, const MlaWeights& w, MlaCache& c, const float* x,
                 float* out, int T, int pos0, void* scratch, Stream s, const int* d_pos = nullptr,
                 const MlaGiven* given = nullptr, const MlaAttention& attn = {}, const MlaPass* pass = nullptr);

/// y [T][n_out] = W x [T][n_in] (the blocks' own projection; exposed for engines and tests).  `q8` scratch: at least
/// native_q8_1_bytes(n_in, T) for a quantized W.
bool linear(const Linear& l, const float* x, float* y, int T, void* q8, Stream s);

}  // namespace strata::blocks
