// include/strata/core/model_spec.hpp - one description of a model's layers, read from its GGUF: what each layer's
// attention and feed-forward are, with their sizes, whatever the architecture's own names for them.
//
// The engines each read their own model's metadata (src/core/layout.cpp for Qwen4, src/gemma4 for Gemma 4, src/ik2
// for Inkling); this is the description they have in common, and the one a new mixture-of-experts model is checked
// against: a layer the building blocks cover (GQA with or without a sliding window, MLA, Gated DeltaNet, a MoE with
// a shared expert or a dense block beside it) or one no engine has.  It reads the header only (metadata and tensor
// names and shapes): no weights, no GPU.
//
//   ModelSpec spec;
//   std::string err;
//   if (!read_model_spec(gguf, spec, err)) ...           // or with the other parts of a split model
//   spec.layers[l].attn.kind == AttnKind::Sliding ...
//   std::puts(describe(spec).c_str());
#pragma once

#include "strata/artifact/gguf_reader.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace strata::core {

enum class AttnKind : uint8_t {
    None,            ///< no attention tensors (a layer this reader does not know)
    Full,            ///< GQA / MHA over the whole context
    Sliding,         ///< GQA / MHA over a window of the latest `window` positions
    Mla,             ///< multi-head latent attention (DeepSeek's): a compressed KV row per token
    GatedDeltaNet,   ///< linear attention with a recurrent state (Qwen3.8 / Qwen4's GDN layers)
    Qsa,             ///< full attention with a block-sparse indexer (Qwen4's)
    Mamba2,          ///< a Mamba-2 state-space mixer (Nemotron 3's): a recurrent state, no K / V
    Custom,          ///< an architecture's own attention (Inkling's relative bias): its engine's
};
enum class FfnKind : uint8_t { None, Dense, Moe };
enum class Activation : uint8_t {
    SwiGlu,
    GeluTanh,
    ReluSquared,     ///< relu(up)^2, no gate (Nemotron's)
    Custom,
};
enum class Gating : uint8_t { Softmax, Sigmoid };

struct RopeSpec {
    int n_rot = 0;                 ///< dims rotated (0: no rope on this layer)
    double base = 0;
    bool freq_factors = false;     ///< a rope_freqs tensor scales the frequencies (Gemma 4's full layers, Llama 3's)
    bool neox = true;              ///< pairs (i, i + n_rot/2) - Qwen, Gemma, gpt-oss; false: (2i, 2i + 1) - Llama, DeepSeek
};

struct AttnSpec {
    AttnKind kind = AttnKind::None;
    int n_head = 0, n_head_kv = 0;
    int head_k = 0, head_v = 0;    ///< per-head widths of K (and Q) and of V
    int window = 0;                ///< Sliding: positions a query sees, itself included
    RopeSpec rope;
    bool q_norm = false, k_norm = false;   ///< RMS norms per head on Q / K
    bool v_is_k = false;           ///< no attn_v: V is K (Gemma 4's full layers)
    bool v_norm = false;           ///< V through an RMS norm without weights, per head (Gemma 3n / 4)
    bool output_gate = false;      ///< a sigmoid gate on the attention's output (Qwen3-Next's attn_gate)
    bool sinks = false;            ///< a learned sink logit per head (gpt-oss)
    float scale = 0;               ///< the logits' scale (0: 1 / sqrt(head_k))
    // MLA
    int q_lora_rank = 0, kv_lora_rank = 0, head_rope = 0;   ///< head_k = head_nope + head_rope
    // Mamba-2 (n_head: its heads, d_inner / n_head values each)
    int d_inner = 0, d_state = 0, d_conv = 0, n_group = 0;
};

struct FfnSpec {
    FfnKind kind = FfnKind::None;
    Activation act = Activation::SwiGlu;
    int n_ff = 0;                  ///< Dense: its width; Moe: a dense block's beside the experts (0: none)
    int n_expert = 0, n_used = 0, n_ff_exp = 0;
    int n_shared = 0, n_ff_shexp = 0;   ///< shared experts (summed for every token) and their width
    Gating gating = Gating::Softmax;
    bool norm_topk = true;         ///< the picked experts' weights renormalised to 1
    bool expert_bias = false;      ///< a per-expert bias on the router's scores (DeepSeek V3's exp_probs_b)
    bool gate_up_fused = false;    ///< gate and up in one tensor (ffn_gate_up_exps)
    bool latent = false;           ///< the experts in a narrower space, between two projections (ffn_latent_down / up)
    float weights_scale = 1.0f;    ///< the routed experts' sum scaled (expert_weights_scale)
    /// group-limited routing (expert_group_count / expert_group_used_count; DeepSeek V3, Ling 2): the experts in
    /// n_group groups, only those of the n_group_used groups whose two best scores sum highest picked (0: none)
    int n_group = 0, n_group_used = 0;
};

/// (Nemotron's layers are one or the other: a mixer without a feed-forward, or a feed-forward without a mixer)
struct LayerSpec {
    AttnSpec attn;
    FfnSpec ffn;
    bool post_attn_norm = false, post_ffn_norm = false;   ///< norms on a block's output before the residual (Gemma)
    bool out_scale = false;        ///< a learned scale on the layer's output (Gemma 4's layer_output_scale)
};

struct ModelSpec {
    std::string arch, name;
    int n_embd = 0, n_layer = 0, n_vocab = 0;
    int n_nextn = 0;               ///< MTP / NextN layers after the model's own (not in `layers`)
    float eps = 1e-6f;
    float logit_softcap = 0;       ///< final_logit_softcapping (0: none)
    float attn_softcap = 0;        ///< attn_logit_softcapping (0: none)
    bool embed_scaled = false;     ///< the token embedding times sqrt(n_embd) (Gemma)
    bool tied_head = false;        ///< no output.weight: the head is the token embedding
    std::vector<LayerSpec> layers;
    /// the MTP / NextN layers after the model's own, read as any layer is (the block's attention and feed-forward; its
    /// own nextn.* tensors - eh_proj, enorm, hnorm, shared_head_* - are the engine's to find)
    std::vector<LayerSpec> nextn_layers;

    int count(AttnKind k) const;
    int count(FfnKind k) const;
};

/// Reads `first` (and, for a split model, the other parts' tensors).  false with `err` when the file is not a model
/// this reader can describe: an unknown architecture still reads where the tensors say what a layer is.
bool read_model_spec(const strata::GgufFile& first, ModelSpec& out, std::string& err,
                     const std::vector<const strata::GgufFile*>& others = {});

/// A few lines a person can read: the model, then each run of layers of the same kind.
std::string describe(const ModelSpec& spec);

const char* name(AttnKind k);
const char* name(FfnKind k);

}  // namespace strata::core
