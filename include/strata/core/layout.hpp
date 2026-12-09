// include/strata/core/layout.hpp - the pack's LAYOUT, resolved by name and checked against the kernels.
//
// `WeightTable` answers "where are the bytes".  This answers "is this the tensor I think it is", and it is
// the layer where a pack and a kernel disagree - which is the failure this project keeps paying for.  Two
// examples, both real:
//
//   * round 194 sized the indexer key store from `indexer.head_count = 4`, which counts QUERY heads.  The
//     cached key is ONE shared head of 128 (`indexer.k_proj` is [2560, 128]), so the term was 4x too big and
//     the error survived a round because it moved in the direction that TIGHTENS the budget.
//   * `docs/semantics.md` and the tensor manifest agree on every dimension here, but nothing CHECKED that a
//     named tensor had the shape the kernel reading it assumes.
//
// So this header does two things: it names the tensors per layer type, and it asserts every shape the
// kernels depend on.  A mismatch is reported with the tensor name, the shape found and the shape required,
// at LOAD time - not as a wrong number inside a GEMV at token 4000.
#pragma once

#include "strata/core/weights.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace strata::core {

/// The model's geometry, taken from `docs/semantics.md` and the artifact's own metadata.  Every field here
/// is a number a kernel depends on, so a change is a change to a kernel contract and not a tuning knob.
struct ModelGeometry {
    int64_t n_embd = 2560;
    int64_t n_layers = 48;
    int64_t qsa_interval = 4;      ///< every 4th layer is full attention: layers 3, 7, ... 47 (when `full_attention` is empty)
    /// Which layers are full attention, one entry per layer (1 = QSA, 0 = GDN).  `geometry_from_gguf` fills it from
    /// the file's own tensors, so the engine runs the layers a model has wherever they are, and not only every
    /// `qsa_interval`-th.  Empty means the interval: the defaults, and a geometry no file was read into.
    std::vector<uint8_t> full_attention;

    // GDN (36 layers)
    int64_t ssm_state_size = 128;
    int64_t ssm_k_heads = 16;
    int64_t ssm_v_heads = 48;
    int64_t ssm_d_conv = 4;
    int64_t ssm_conv_channels = 10240;   ///< 2*128*16 + 128*48
    int64_t ssm_value_dim = 6144;        ///< 128 * 48

    // QSA (12 layers)
    int64_t n_head = 24;
    int64_t n_head_kv = 2;
    int64_t head_dim = 256;
    int64_t idx_q_heads = 4;
    int64_t idx_key_dim = 128;

    // gated residual, on every layer
    int64_t hc = 4;
    int64_t hc_lr = 320;

    // MoE, on every layer
    int64_t n_expert = 512;
    int64_t n_ff = 640;              ///< the routed experts' width (the shared expert's is n_ff_shexp)
    int64_t n_expert_used = 10;      ///< experts per token
    int64_t n_ff_shexp = 640;

    // the n-gram table (PLE) and the vocabulary
    int64_t ple_head_dim = 160;      ///< `embedding_length_per_layer_input`: 16 heads of it make n_embd
    int64_t n_vocab = 248320;

    int64_t hc_dim() const { return hc * n_embd; }
    /// The full-attention layers, counted from `full_attention` (or the interval when it is empty).  Derived, not a
    /// second number to keep in step.
    int64_t n_qsa_layers() const {
        if (full_attention.empty()) return n_layers / qsa_interval;
        int64_t n = 0;
        for (uint8_t q : full_attention) n += q != 0;
        return n;
    }
    int64_t n_gdn_layers() const { return n_layers - n_qsa_layers(); }
};

/// The geometry of a qwen4exp GGUF, read from its metadata: Qwen3.8-Flash-Next and Qwen4 35B-A3B share the
/// architecture and differ in every size (2560/2048 wide, 48/40 layers, 512/256 experts, ...).  Fails, naming the
/// key, when the file is not qwen4exp or a size is missing; the defaults above are Qwen3.8-Flash-Next's.
/// `path` is the model GGUF (its first shard is enough: the sizes are in every shard's metadata).
bool geometry_from_gguf(const std::string& path, ModelGeometry& g, std::string& err);

/// True when `g` has Qwen3.8-Flash-Next's sizes, the ones every kernel was first written for.
inline bool geometry_is_canonical(const ModelGeometry& g) {
    return g.n_embd == 2560 && g.n_layers == 48 && g.n_head == 24 && g.hc_lr == 320 && g.ssm_v_heads == 48 &&
           g.n_ff == 640;
}

/// True for the full-attention layers: the per-layer list read from the model file, and the interval for a
/// geometry without one (`docs/semantics.md`: `full_attention_interval = 4` on Qwen3.8 and Qwen4, which is the
/// same list).
inline bool is_qsa_layer(const ModelGeometry& g, int64_t layer) {
    if (layer >= 0 && (size_t) layer < g.full_attention.size()) return g.full_attention[(size_t) layer] != 0;
    return layer % g.qsa_interval == g.qsa_interval - 1;
}

/// One layer's tensors, resolved by NAME.  `get("attn_qkv.weight")` looks up `blk.<layer>.attn_qkv.weight`
/// and returns null if the pack does not have it - a null is information, because a GDN layer has no
/// `attn_q` and a QSA layer has no `attn_qkv`.
///
/// Holds a reference to the table; the table must outlive it.
class LayerView {
public:
    LayerView(const WeightTable& table, int64_t layer) : table_(&table), layer_(layer) {}

    int64_t layer() const { return layer_; }
    std::string name(const char* suffix) const;
    const WeightRef* get(const char* suffix) const { return table_->find(name(suffix)); }

private:
    const WeightTable* table_;
    int64_t layer_;
};

/// Every shape the kernels depend on, asserted for ONE layer.  Returns false and fills `err` with the first
/// mismatch, naming the tensor, what it has and what is required.
///
/// This is deliberately a separate function from `LayerView`: a caller that only wants the pointers should
/// not pay for the checks, and a caller that wants the checks should get ALL of them rather than the ones
/// its own call site happens to touch.
bool check_layer(const WeightTable& table, const ModelGeometry& g, int64_t layer, std::string& err);

/// `check_layer` over every layer, plus the cross-layer properties: as many QSA layers as the geometry says, at
/// its indices, every GDN layer having the GDN set and no QSA tensor, and vice versa.  Returns the first failure.
bool check_all(const WeightTable& table, const ModelGeometry& g, std::string& err);

}  // namespace strata::core
