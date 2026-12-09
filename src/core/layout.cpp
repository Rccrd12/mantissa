// src/core/layout.cpp - the shape checks.  See the header for why this exists.
#include "strata/core/layout.hpp"

#include "strata/artifact/gguf_reader.hpp"

#include <algorithm>
#include <cmath>
#include <vector>
#include <cstdio>

namespace strata::core {
namespace {

/// A required 2-D shape.  `ne0` is the CONTIGUOUS axis, matching the manifest and `s_gemv`'s convention
/// (`y[o] = sum_i x[i]*W[i][o]`, row o contiguous of length ne0).
struct Want2 {
    const char* suffix;
    int64_t ne0;
    int64_t ne1;
    bool qsa_only;
    bool gdn_only;
};

/// A required element count and ENGINE FORM for a 1-D tensor.
///
/// `kind` is not decoration.  The engine form of a 1-D tensor is whatever `WeightKind` the loader applied -
/// `F32` copies 4 B/elem, `Bf16InF32` re-rounds to 2 - and a consumer that casts either one to `const float*`
/// reads 2x its length.  **THAT IS NOT HYPOTHETICAL: `ffn_gate_inp_shexp.weight` is BF16, so the arena holds
/// 5120 B for 2560 elements, and `shared_expert` read it as f32.  Every one of the 2560 MoE outputs came out
/// non-finite** - a wrong answer loud enough to notice, which is the lucky version.  Reading 5120 B past the
/// end of a tensor inside a 4.5 GiB arena does not fault, so the same mistake on a tensor followed by
/// plausible bytes would have produced plausible logits.
struct Want1 {
    const char* suffix;
    int64_t elements;
    WeightKind kind;
    bool qsa_only;
    bool gdn_only;
};

bool fail(std::string& err, const LayerView& v, const char* suffix, const char* what, int64_t got,
          int64_t want) {
    char buf[512];
    std::snprintf(buf, sizeof buf, "layer %lld: %s %s is %lld, the kernels require %lld",
                  (long long) v.layer(), v.name(suffix).c_str(), what, (long long) got, (long long) want);
    err = buf;
    return false;
}

bool check_one(const WeightTable& t, const ModelGeometry& g, int64_t layer, std::string& err) {
    const LayerView v(t, layer);
    const bool qsa = is_qsa_layer(g, layer);

    // ---- the 2-D tensor set, per layer family
    const Want2 want2[] = {
        // gated residual, EVERY layer - `gr_read` takes w_down (hc_lr, hc_dim) and w_up (hc_lr, hc_dim)
        // after its own transpose, so the pack's orientation is [hc_dim, hc_lr] and [hc_lr, hc_dim].
        {"hc_attn_down.weight", g.hc_dim(), g.hc_lr, false, false},
        {"hc_attn_up.weight", g.hc_lr, g.hc_dim(), false, false},
        {"hc_attn_inject.weight", g.hc_dim(), g.hc, false, false},
        {"hc_ffn_down.weight", g.hc_dim(), g.hc_lr, false, false},
        {"hc_ffn_up.weight", g.hc_lr, g.hc_dim(), false, false},
        {"hc_ffn_inject.weight", g.hc_dim(), g.hc, false, false},
        // MoE, EVERY layer
        {"ffn_gate_inp.weight", g.n_embd, g.n_expert, false, false},
        {"ffn_gate_shexp.weight", g.n_embd, g.n_ff, false, false},
        {"ffn_up_shexp.weight", g.n_embd, g.n_ff, false, false},
        {"ffn_down_shexp.weight", g.n_ff, g.n_embd, false, false},
        // GDN only
        {"attn_qkv.weight", g.n_embd, g.ssm_conv_channels, false, true},
        {"attn_gate.weight", g.n_embd, g.ssm_value_dim, false, true},
        {"ssm_out.weight", g.ssm_value_dim, g.n_embd, false, true},
        {"ssm_conv1d.weight", g.ssm_d_conv, g.ssm_conv_channels, false, true},
        {"ssm_alpha.weight", g.n_embd, g.ssm_v_heads, false, true},
        {"ssm_beta.weight", g.n_embd, g.ssm_v_heads, false, true},
        // QSA only
        {"attn_q.weight", g.n_embd, 2 * g.n_head * g.head_dim, true, false},
        {"attn_k.weight", g.n_embd, g.n_head_kv * g.head_dim, true, false},
        {"attn_v.weight", g.n_embd, g.n_head_kv * g.head_dim, true, false},
        {"attn_output.weight", g.n_head * g.head_dim, g.n_embd, true, false},
        // THE INDEXER.  `q_proj` is the QUERY count and `k_proj` is the KEY width, and they are different
        // numbers - conflating them is what made the planner's indexer term 4x too big in round 194.
        {"indexer.q_proj.weight", g.n_embd, g.idx_q_heads * g.idx_key_dim, true, false},
        {"indexer.k_proj.weight", g.n_embd, g.idx_key_dim, true, false},
    };
    for (const Want2& w : want2) {
        if (w.qsa_only && !qsa) continue;
        if (w.gdn_only && qsa) continue;
        const WeightRef* r = v.get(w.suffix);
        if (!r) {
            err = "layer " + std::to_string(layer) + ": missing " + v.name(w.suffix);
            return false;
        }
        if (r->ne0 != w.ne0) return fail(err, v, w.suffix, "ne0", r->ne0, w.ne0);
        if (r->ne1 != w.ne1) return fail(err, v, w.suffix, "ne1", r->ne1, w.ne1);
    }

    // ---- the 1-D set.  EVERY ONE OF THESE IS `F32` EXCEPT the shared expert's scalar gate, which is BF16 -
    // and that single exception is the one a reader would not guess, so it is written down rather than
    // inferred from the tensor count.
    const Want1 want1[] = {
        {"hc_attn_norm.weight", g.hc_dim(), WeightKind::F32, false, false},
        {"hc_ffn_norm.weight", g.hc_dim(), WeightKind::F32, false, false},
        {"ffn_gate_inp_shexp.weight", g.n_embd, WeightKind::Bf16InF32, false, false},
        {"ssm_a", g.ssm_v_heads, WeightKind::F32, false, true},
        {"ssm_dt.bias", g.ssm_v_heads, WeightKind::F32, false, true},
        {"ssm_norm.weight", g.ssm_state_size, WeightKind::F32, false, true},
        {"attn_q_norm.weight", g.head_dim, WeightKind::F32, true, false},
        {"attn_k_norm.weight", g.head_dim, WeightKind::F32, true, false},
        {"indexer.q_norm.weight", g.idx_key_dim, WeightKind::F32, true, false},
        {"indexer.k_norm.weight", g.idx_key_dim, WeightKind::F32, true, false},
    };
    for (const Want1& w : want1) {
        if (w.qsa_only && !qsa) continue;
        if (w.gdn_only && qsa) continue;
        const WeightRef* r = v.get(w.suffix);
        if (!r) {
            err = "layer " + std::to_string(layer) + ": missing " + v.name(w.suffix);
            return false;
        }
        if (r->elements != w.elements) return fail(err, v, w.suffix, "elements", r->elements, w.elements);
        if (r->kind != w.kind) {
            // The byte count is what makes this a REAL check and not a label: a 4 B/elem tensor holds
            // `elements * 4`, a 2 B/elem one holds `elements * 2`, and a consumer reading it as the wrong one
            // walks off the end.
            const uint64_t want_bytes = (uint64_t) w.elements *
                                        (w.kind == WeightKind::Bf16InF32 ? 2u : 4u);
            char buf[512];
            std::snprintf(buf, sizeof buf,
                          "layer %lld: %s is engine form %d (%llu B), the kernels read it as form %d (%llu B)",
                          (long long) layer, v.name(w.suffix).c_str(), (int) r->kind,
                          (unsigned long long) r->bytes, (int) w.kind, (unsigned long long) want_bytes);
            err = buf;
            return false;
        }
    }
    return true;
}

}  // namespace

std::string LayerView::name(const char* suffix) const {
    return "blk." + std::to_string(layer_) + "." + suffix;
}

bool check_layer(const WeightTable& table, const ModelGeometry& g, int64_t layer, std::string& err) {
    if (layer < 0 || layer >= g.n_layers) {
        err = "layer " + std::to_string(layer) + " is outside 0.." + std::to_string(g.n_layers - 1);
        return false;
    }
    return check_one(table, g, layer, err);
}

bool check_all(const WeightTable& table, const ModelGeometry& g, std::string& err) {
    int64_t n_qsa = 0, n_gdn = 0;
    for (int64_t l = 0; l < g.n_layers; ++l) {
        if (!check_one(table, g, l, err)) return false;
        if (is_qsa_layer(g, l)) {
            ++n_qsa;
        } else {
            ++n_gdn;
        }
    }
    // The split comes from the model file's per-layer list (`full_attention`; Qwen3.8: 36 GDN and 12 QSA, the
    // interval's).  Counting them here is the check that the LAYER TYPE PREDICATE and
    // the pack agree, which no per-tensor shape check can see.
    if (n_qsa != g.n_qsa_layers() || n_gdn != g.n_gdn_layers()) {
        char buf[256];
        std::snprintf(buf, sizeof buf, "layer split is %lld QSA / %lld GDN, the geometry says %lld / %lld",
                      (long long) n_qsa, (long long) n_gdn, (long long) g.n_qsa_layers(),
                      (long long) g.n_gdn_layers());
        err = buf;
        return false;
    }
    return true;
}

bool geometry_from_gguf(const std::string& path, ModelGeometry& g, std::string& err) {
    try {
        strata::GgufFile f(path);
        if (std::string e = strata::check_architecture(f); !e.empty()) {
            err = path + ": " + e;
            return false;
        }
        auto u = [&](const char* key, int64_t& out, bool required) -> bool {
            const strata::MetaValue* v = f.get(std::string("qwen4exp.") + key);
            if (v == nullptr || !v->is_num()) {
                if (required) err = path + ": missing qwen4exp." + key;
                return !required;
            }
            out = (int64_t) v->num();
            return true;
        };
        ModelGeometry r = g;
        int64_t blocks = 0, nextn = 0;
        if (!u("block_count", blocks, true) || !u("nextn_predict_layers", nextn, false)) return false;
        r.n_layers = blocks - nextn;
        if (!u("embedding_length", r.n_embd, true) || !u("attention.head_count", r.n_head, true) ||
            !u("expert_count", r.n_expert, true) || !u("expert_used_count", r.n_expert_used, true) ||
            !u("ssm.state_size", r.ssm_state_size, false) || !u("ssm.group_count", r.ssm_k_heads, false) ||
            !u("ssm.time_step_rank", r.ssm_v_heads, false) || !u("ssm.conv_kernel", r.ssm_d_conv, false) ||
            !u("attention.key_length", r.head_dim, false) || !u("attention.indexer.head_count", r.idx_q_heads, false) ||
            !u("attention.indexer.key_length", r.idx_key_dim, false) || !u("hyper_connection.count", r.hc, false) ||
            !u("hyper_connection.low_rank", r.hc_lr, false) || !u("expert_feed_forward_length", r.n_ff, false) ||
            !u("expert_shared_feed_forward_length", r.n_ff_shexp, false) ||
            !u("embedding_length_per_layer_input", r.ple_head_dim, false) || !u("vocab_size", r.n_vocab, false))
            return false;
        // head_count_kv may be a per-layer array (0 on the linear layers): the attention layers' value is the max
        if (const strata::MetaValue* v = f.get("qwen4exp.attention.head_count_kv")) {
            if (v->type == strata::MetaType::ARRAY) {
                int64_t m = 0;
                for (const auto& it : v->items) m = std::max<int64_t>(m, (int64_t) it.num());
                if (m > 0) r.n_head_kv = m;
            } else if (v->is_num()) {
                r.n_head_kv = (int64_t) v->num();
            }
        }
        // the shapes the metadata may leave out, from the tensors themselves
        if (const strata::TensorInfo* t = f.find("blk.0.hc_attn_up.weight"); t != nullptr && t->shape.size() >= 1)
            r.hc_lr = (int64_t) t->shape[0];
        if (const strata::TensorInfo* t = f.find("blk.0.ssm_alpha.weight"); t != nullptr && t->shape.size() >= 2)
            r.ssm_v_heads = (int64_t) t->shape[1];
        if (const strata::TensorInfo* t = f.find("blk.0.ffn_down_shexp.weight"); t != nullptr && t->shape.size() >= 2)
            r.n_ff_shexp = (int64_t) t->shape[0];
        if (const strata::TensorInfo* t = f.find("token_embd.weight"); t != nullptr && t->shape.size() >= 2)
            r.n_vocab = (int64_t) t->shape[1];
        // expert_feed_forward_length may be a per-layer array (llama.cpp reads it with get_key_or_arr): one width for
        // every trunk layer is what the expert lane takes; anything else is refused rather than left at the default
        if (const strata::MetaValue* v = f.get("qwen4exp.expert_feed_forward_length");
            v != nullptr && v->type == strata::MetaType::ARRAY) {
            int64_t w = 0;
            for (size_t il = 0; il < v->items.size() && (int64_t) il < r.n_layers; ++il) {
                const int64_t x = (int64_t) v->items[il].num();
                if (w == 0) w = x;
                else if (x != w) {
                    err = path + ": qwen4exp.expert_feed_forward_length differs between layers (" + std::to_string(w) +
                          " and " + std::to_string(x) + "): the expert lane takes one width";
                    return false;
                }
            }
            if (w > 0) r.n_ff = w;
        }
        if (const strata::TensorInfo* t = f.find("blk.0.ffn_gate_up_exps.weight"); t != nullptr) {
            err = path + ": the experts' gate and up are one fused tensor (ffn_gate_up_exps, the converter's "
                         "--fuse-gate-up-exps): not supported, use a GGUF with ffn_gate_exps and ffn_up_exps";
            return false;
        }
        // the attention constants the kernels compile in (qsa.hpp qsa_real_shapes / qsa_rms_eps / qsa_freq_base):
        // a file that states other values is refused, not run with these (the review of the Qwen4 port)
        {
            auto num = [&](const char* key, double& out) -> bool {
                const strata::MetaValue* v = f.get(std::string("qwen4exp.") + key);
                if (v == nullptr || !v->is_num()) return false;
                out = v->num();
                return true;
            };
            auto refuse = [&](const std::string& what) {
                err = path + ": qwen4exp." + what + " - the engine's attention kernels are built for Qwen3.8/Qwen4's "
                      "values (rms eps 1e-6, rope base 1e7, 64 rotated dims, indexer top-k 2048 over blocks of 4)";
                return false;
            };
            double x = 0;
            if (num("attention.layer_norm_rms_epsilon", x) && std::fabs(x - 1e-6) > 1e-9)
                return refuse("attention.layer_norm_rms_epsilon is " + std::to_string(x));
            if (num("rope.freq_base", x) && std::fabs(x - 1e7) > 0.5)
                return refuse("rope.freq_base is " + std::to_string(x));
            if (num("rope.dimension_count", x) && (int64_t) x != 64)
                return refuse("rope.dimension_count is " + std::to_string((int64_t) x));
            if (num("attention.indexer.top_k", x) && (int64_t) x != 2048)
                return refuse("attention.indexer.top_k is " + std::to_string((int64_t) x));
            if (const strata::MetaValue* v = f.get("qwen4exp.attention.compress_ratios")) {
                std::vector<int64_t> rs;
                if (v->type == strata::MetaType::ARRAY) for (const auto& it : v->items) rs.push_back((int64_t) it.num());
                else if (v->is_num()) rs.push_back((int64_t) v->num());
                for (int64_t q : rs)
                    if (q != 0 && q != 4) return refuse("attention.compress_ratios holds " + std::to_string(q));
            }
            if (num("full_attention_interval", x)) {
                if ((int64_t) x < 1) return refuse("full_attention_interval is " + std::to_string((int64_t) x));
                r.qsa_interval = (int64_t) x;
            }
        }
        // which layers are full attention, one by one (the ModelSpec): the file's own tensors say it - attn_q on a
        // full-attention layer, attn_qkv on a linear one - and `attention.recurrent_layers`, when the file has it, must
        // agree.  A layer with neither tensor (a header-only file) takes the recurrent_layers entry, then the interval.
        {
            const strata::MetaValue* rec = f.get("qwen4exp.attention.recurrent_layers");
            if (rec != nullptr && rec->type != strata::MetaType::ARRAY) rec = nullptr;
            std::vector<uint8_t> fa((size_t) std::max<int64_t>(r.n_layers, 0), 0);
            for (int64_t il = 0; il < r.n_layers; ++il) {
                const std::string b = "blk." + std::to_string(il) + ".";
                const bool q = f.find(b + "attn_q.weight") != nullptr, lin = f.find(b + "attn_qkv.weight") != nullptr;
                const bool listed = rec != nullptr && (size_t) il < rec->items.size();
                if (q && lin) {
                    err = path + ": layer " + std::to_string(il) + " has both attn_q (full attention) and attn_qkv "
                          "(linear attention)";
                    return false;
                }
                bool full = il % r.qsa_interval == r.qsa_interval - 1;
                if (q || lin) full = q;
                else if (listed) full = rec->items[(size_t) il].num() == 0;
                if (listed && (rec->items[(size_t) il].num() == 0) != full) {
                    err = path + ": qwen4exp.attention.recurrent_layers says layer " + std::to_string(il) + " is " +
                          (full ? "linear" : "full") + " attention and its tensors say " + (full ? "full" : "linear");
                    return false;
                }
                fa[(size_t) il] = full ? 1 : 0;
            }
            r.full_attention = std::move(fa);
        }
        // the shared expert is sized by n_ff in the decode and verify paths (verify.cpp's shared_expert calls): only
        // a model whose shared expert is as wide as its routed ones (Qwen3.8 640/640, Qwen4 512/512) runs right
        if (r.n_ff_shexp != r.n_ff) {
            err = path + ": the shared expert is " + std::to_string(r.n_ff_shexp) + " wide and the routed experts " +
                  std::to_string(r.n_ff) + ": the engine sizes both by the routed width";
            return false;
        }
        r.ssm_value_dim = r.ssm_state_size * r.ssm_v_heads;
        r.ssm_conv_channels = 2 * r.ssm_state_size * r.ssm_k_heads + r.ssm_value_dim;
        // the session lays out at least one layer of each kind (the GDN states are split per layer, the first QSA
        // state carries the RoPE table the others borrow)
        if (r.n_layers <= 0 || r.n_qsa_layers() == 0 || r.n_gdn_layers() == 0 || r.n_head_kv <= 0 ||
            r.n_head % r.n_head_kv != 0) {
            err = path + ": qwen4exp sizes the engine cannot lay out (" + std::to_string(r.n_layers) + " layers, " +
                  std::to_string(r.n_head) + "/" + std::to_string(r.n_head_kv) + " heads)";
            return false;
        }
        g = r;
        return true;
    } catch (const std::exception& e) {
        err = path + ": " + e.what();
        return false;
    }
}

}  // namespace strata::core
