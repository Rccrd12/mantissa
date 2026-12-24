// src/core/model_spec.cpp - ModelSpec read from a GGUF header (include/strata/core/model_spec.hpp).
//
// A layer's kind comes from its own tensors, as tools/gguf_inspect.py reads them (ssm_* with a conv and a beta: Gated
// DeltaNet; ssm_in with an ssm_norm: Mamba-2; attn_kv_a_mqa: MLA; an indexer beside attn_q / attn_k: QSA; attn_q +
// attn_k or attn_qkv: GQA, sliding where the metadata's pattern says so), its sizes from the architecture's metadata in
// llama.cpp's names - a value that is an array is a layer's own (Gemma 4's head_count_kv, Qwen4's), a number is every
// layer's.
#include "strata/core/model_spec.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <map>
#include <set>
#include <sstream>

namespace strata::core {

namespace {

struct Meta {
    const strata::GgufFile& g;
    std::string p;   // "<arch>."
    const strata::MetaValue* get(const std::string& k) const { return g.get(p + k); }
    bool has(const std::string& k) const { return get(k) != nullptr; }
    // a number, or a layer's entry of an array (the first when `layer` is past it), or `dflt`
    double num(const std::string& k, double dflt = 0, int layer = -1) const {
        const strata::MetaValue* v = get(k);
        if (!v) return dflt;
        if (v->is_num()) return v->num();
        if (v->type != strata::MetaType::ARRAY || v->count == 0) return dflt;
        strata::MetaValue full;
        const strata::MetaValue* a = v;
        if (v->items.size() < v->count && g.get_full(p + k, full)) a = &full;
        if (a->items.empty()) return dflt;
        const size_t i = layer >= 0 && (size_t) layer < a->items.size() ? (size_t) layer : 0;
        return a->items[i].is_num() ? a->items[i].num() : dflt;
    }
    // an array's entries (empty when it is a number or missing)
    std::vector<double> arr(const std::string& k) const {
        std::vector<double> out;
        const strata::MetaValue* v = get(k);
        if (!v || v->type != strata::MetaType::ARRAY) return out;
        strata::MetaValue full;
        const strata::MetaValue* a = v;
        if (v->items.size() < v->count && g.get_full(p + k, full)) a = &full;
        for (const auto& it : a->items) out.push_back(it.is_num() ? it.num() : 0);
        return out;
    }
};

bool starts(const std::string& s, const char* p) { return s.compare(0, std::strlen(p), p) == 0; }

// a layer's tensors, by their names after "blk.N." without ".weight" / ".bias", with their shapes
using Tensors = std::map<std::string, std::vector<uint64_t>>;

bool has(const Tensors& t, const char* name) { return t.count(name) != 0; }
bool has_prefix(const Tensors& t, const char* p) {
    for (const auto& [n, s] : t)
        if (starts(n, p)) return true;
    return false;
}
// the size of dim `d` of a tensor, 0 when absent
int dim(const Tensors& t, const char* name, size_t d) {
    auto it = t.find(name);
    return it != t.end() && d < it->second.size() ? (int) it->second[d] : 0;
}

}  // namespace

int ModelSpec::count(AttnKind k) const {
    return (int) std::count_if(layers.begin(), layers.end(), [&](const LayerSpec& l) { return l.attn.kind == k; });
}
int ModelSpec::count(FfnKind k) const {
    return (int) std::count_if(layers.begin(), layers.end(), [&](const LayerSpec& l) { return l.ffn.kind == k; });
}

const char* name(AttnKind k) {
    switch (k) {
    case AttnKind::None: return "none";
    case AttnKind::Full: return "full GQA";
    case AttnKind::Sliding: return "sliding-window GQA";
    case AttnKind::Mla: return "MLA";
    case AttnKind::GatedDeltaNet: return "Gated DeltaNet";
    case AttnKind::Qsa: return "QSA (full + indexer)";
    case AttnKind::Mamba2: return "Mamba-2";
    case AttnKind::Custom: return "the architecture's own";
    }
    return "?";
}
const char* name(FfnKind k) {
    switch (k) {
    case FfnKind::None: return "none";
    case FfnKind::Dense: return "dense";
    case FfnKind::Moe: return "MoE";
    }
    return "?";
}

bool read_model_spec(const strata::GgufFile& first, ModelSpec& out, std::string& err,
                     const std::vector<const strata::GgufFile*>& others) {
    out = ModelSpec();
    const strata::MetaValue* a = first.get("general.architecture");
    if (!a || a->type != strata::MetaType::STRING) { err = "no general.architecture"; return false; }
    out.arch = a->s;
    if (const strata::MetaValue* n = first.get("general.name"); n && n->type == strata::MetaType::STRING) out.name = n->s;
    const Meta m{first, out.arch + "."};
    out.n_embd = (int) m.num("embedding_length");
    const int n_block = (int) m.num("block_count");
    out.n_nextn = (int) m.num("nextn_predict_layers");
    if (out.n_embd <= 0 || n_block <= 0) { err = out.arch + ": no embedding_length / block_count"; return false; }
    if (out.n_nextn < 0 || out.n_nextn >= n_block) out.n_nextn = 0;
    out.n_layer = n_block - out.n_nextn;
    out.eps = (float) m.num("attention.layer_norm_rms_epsilon", m.num("attention.layer_norm_epsilon", 1e-6));
    out.logit_softcap = (float) m.num("final_logit_softcapping");
    out.attn_softcap = (float) m.num("attn_logit_softcapping");
    out.embed_scaled = starts(out.arch, "gemma");

    // every part's tensors, by layer
    std::vector<Tensors> per(n_block);
    bool head = false;
    auto take = [&](const strata::GgufFile& g) {
        for (const auto& t : g.tensors()) {
            if (t.name == "output.weight") head = true;
            if (t.name == "token_embd.weight" && t.shape.size() >= 2) out.n_vocab = (int) t.shape[1];
            if (!starts(t.name, "blk.")) continue;
            const size_t dot = t.name.find('.', 4);
            if (dot == std::string::npos) continue;
            const int l = std::atoi(t.name.c_str() + 4);
            if (l < 0 || l >= n_block) continue;
            std::string rest = t.name.substr(dot + 1);
            bool bias = false;
            for (const char* suf : {".weight", ".bias"})
                if (rest.size() > std::strlen(suf) && rest.compare(rest.size() - std::strlen(suf), std::string::npos, suf) == 0) {
                    rest.resize(rest.size() - std::strlen(suf));
                    bias = suf[1] == 'b';
                    break;
                }
            if (bias) per[(size_t) l].emplace(rest, t.shape);   // (a weight's shape stays, whichever comes first)
            else per[(size_t) l][rest] = t.shape;
        }
    };
    take(first);
    for (const auto* g : others) if (g) take(*g);
    out.tied_head = !head;
    if (out.n_vocab == 0) out.n_vocab = (int) m.num("vocab_size");

    // the sliding layers: the pattern (an array: true = sliding; a number n: every n-th layer full), else none
    const int window = (int) m.num("attention.sliding_window");
    const std::vector<double> pat = m.arr("attention.sliding_window_pattern");
    const double pat_n = pat.empty() ? m.num("attention.sliding_window_pattern") : 0;
    auto sliding = [&](int l) {
        if (window <= 0) return false;
        if (!pat.empty()) return (size_t) l < pat.size() && pat[(size_t) l] != 0;
        if (pat_n > 0) return l % (int) pat_n != (int) pat_n - 1;
        return out.arch == "gpt-oss" ? l % 2 == 0 : true;   // (gpt-oss: even layers sliding, as llama.cpp has it)
    };

    const int n_head0 = (int) m.num("attention.head_count");
    const int key_len = (int) m.num("attention.key_length"), val_len = (int) m.num("attention.value_length");
    const int key_swa = (int) m.num("attention.key_length_swa"), val_swa = (int) m.num("attention.value_length_swa");
    const int n_rot = (int) m.num("rope.dimension_count"), n_rot_swa = (int) m.num("rope.dimension_count_swa");
    const double base = m.num("rope.freq_base", 10000.0), base_swa = m.num("rope.freq_base_swa", 0);
    const int n_expert = (int) m.num("expert_count"), n_used = (int) m.num("expert_used_count");
    const int n_ff_exp = (int) m.num("expert_feed_forward_length");
    const int n_shared = (int) m.num("expert_shared_count");
    const int n_ff_sh = (int) m.num("expert_shared_feed_forward_length");
    const int gating = (int) m.num("expert_gating_func");
    const bool norm_topk = m.has("expert_weights_norm") ? m.num("expert_weights_norm") != 0 : true;
    const float w_scale = (float) m.num("expert_weights_scale", 1.0);
    const int n_group = (int) m.num("expert_group_count"), n_group_used = (int) m.num("expert_group_used_count");
    const int q_lora = (int) m.num("attention.q_lora_rank"), kv_lora = (int) m.num("attention.kv_lora_rank");
    const bool global_rope_freqs = first.find("rope_freqs.weight") != nullptr;
    // attention.rope_pattern: a layer whose entry is 0 has no rope (NoPE - Flint's full layers, as llama.cpp's
    // llama_hparams::rope_pattern says)
    const std::vector<double> rope_pattern = m.arr("attention.rope_pattern");
    const bool gemma = starts(out.arch, "gemma");
    // (Nemotron 3's attention has no rope whatever rope.dimension_count says, as llama.cpp runs it)
    const bool nemotron_h = starts(out.arch, "nemotron_h");
    // (llama.cpp's rope types: NORM for these, NEOX for the others this reader meets)
    const bool rope_norm = out.arch == "llama" || out.arch == "deepseek2" || out.arch == "deepseek" ||
                           out.arch == "mistral3" || out.arch == "granitemoe" || out.arch == "glm4moe_norm";

    out.layers.resize((size_t) n_block);
    for (int l = 0; l < n_block; ++l) {
        const Tensors& t = per[(size_t) l];
        LayerSpec& L = out.layers[(size_t) l];
        AttnSpec& at = L.attn;
        const bool indexer = has_prefix(t, "indexer");
        // ---- the mixer
        if (has_prefix(t, "ssm_conv1d") && (has_prefix(t, "ssm_beta") || has_prefix(t, "ssm_ba") || has_prefix(t, "ssm_alpha")))
            at.kind = AttnKind::GatedDeltaNet;
        else if (has(t, "ssm_in") && has(t, "ssm_conv1d") && has(t, "ssm_norm"))   // (Mamba-1 has no norm)
            at.kind = AttnKind::Mamba2;
        else if (has(t, "attn_kv_a_mqa"))
            at.kind = AttnKind::Mla;
        else if (has_prefix(t, "attn_rel") || has_prefix(t, "attn_k_conv") || has_prefix(t, "attn_r_clip"))
            at.kind = AttnKind::Custom;
        else if ((has(t, "attn_q") && has(t, "attn_k")) || (has(t, "attn_qkv") && !has_prefix(t, "ssm_")))
            at.kind = indexer ? AttnKind::Qsa : sliding(l) ? AttnKind::Sliding : AttnKind::Full;
        const bool swa = at.kind == AttnKind::Sliding;
        at.n_head = (int) m.num("attention.head_count", n_head0, l);
        at.n_head_kv = (int) m.num("attention.head_count_kv", at.n_head, l);
        if (at.kind == AttnKind::Full || at.kind == AttnKind::Sliding || at.kind == AttnKind::Qsa ||
            at.kind == AttnKind::Custom) {
            at.head_k = swa && key_swa ? key_swa : key_len;
            at.head_v = swa && val_swa ? val_swa : val_len;
            // (the projections' widths say it where the metadata does not: attn_q [n_embd, n_head * head])
            if (!at.head_k && at.n_head) at.head_k = dim(t, "attn_q", 1) / at.n_head;
            if (!at.head_k && at.n_head) at.head_k = out.n_embd / at.n_head;
            if (!at.head_v) at.head_v = at.head_k;
            // a per-layer head_count_kv the projections contradict (an array that lists 0 for other kinds): theirs
            if (dim(t, "attn_k", 1) && at.head_k) at.n_head_kv = dim(t, "attn_k", 1) / at.head_k;
            // (no head_count in the metadata: attn_q's width - which may hold a gate beside Q, as Qwen4's does, so
            // only then)
            if (!at.n_head && dim(t, "attn_q", 1) && at.head_k) at.n_head = dim(t, "attn_q", 1) / at.head_k;
            at.window = swa ? window : 0;
            // (a sliding layer without its own key rotates what fits its head: Gemma's rope.dimension_count is the
            // full layers' 512)
            at.rope.n_rot = swa && n_rot_swa ? n_rot_swa : (n_rot && n_rot <= at.head_k ? n_rot : at.head_k);
            at.rope.base = swa && base_swa > 0 ? base_swa : base;
            if (((size_t) l < rope_pattern.size() && rope_pattern[(size_t) l] == 0) || nemotron_h) at.rope.n_rot = 0;
            at.rope.freq_factors = global_rope_freqs && !swa;
            at.v_is_k = has(t, "attn_k") && !has(t, "attn_v") && !has(t, "attn_qkv");
        } else if (at.kind == AttnKind::Mla) {
            at.q_lora_rank = has(t, "attn_q_a") ? q_lora : 0;
            at.kv_lora_rank = kv_lora ? kv_lora : dim(t, "attn_kv_a_norm", 0);
            at.head_rope = n_rot;
            // key_length: nope + rope of a head (key_length_mla where the file has the MQA form's widths)
            at.head_k = (int) m.num("attention.key_length_mla", key_len);
            at.head_v = (int) m.num("attention.value_length_mla", val_len);
            at.n_head_kv = at.n_head;
            at.rope.n_rot = n_rot;
            at.rope.base = base;
        } else if (at.kind == AttnKind::Mamba2) {
            at.n_head = dim(t, "ssm_dt", 0);   // (a step a head)
            at.n_head_kv = 0;
            at.d_inner = dim(t, "ssm_out", 0);
            at.d_conv = dim(t, "ssm_conv1d", 0);
            at.n_group = dim(t, "ssm_norm", 1);
            at.d_state = (int) m.num("ssm.state_size");
        }
        at.rope.neox = !rope_norm;
        at.q_norm = has(t, "attn_q_norm");
        at.k_norm = has(t, "attn_k_norm");
        at.sinks = has(t, "attn_sinks");
        at.output_gate = has(t, "attn_gate") && at.kind != AttnKind::GatedDeltaNet;
        if (gemma && (at.kind == AttnKind::Full || at.kind == AttnKind::Sliding) && at.q_norm)
            at.scale = 1.0f;   // (Gemma 3n / 4: the Q / K norms take the place of 1 / sqrt(d))
        at.v_norm = gemma && at.q_norm && (at.kind == AttnKind::Full || at.kind == AttnKind::Sliding) &&
                    (out.arch == "gemma4" || out.arch == "gemma3n");   // (V through an RMS norm without weights)
        // ---- the feed-forward
        FfnSpec& f = L.ffn;
        const bool exps = has(t, "ffn_gate_up_exps") || (has(t, "ffn_up_exps") && has(t, "ffn_down_exps"));
        const bool dense = has(t, "ffn_up") && has(t, "ffn_down");
        if (exps) {
            f.kind = FfnKind::Moe;
            f.gate_up_fused = has(t, "ffn_gate_up_exps");
            f.latent = has(t, "ffn_latent_down") || has(t, "ffn_latent_up");
            f.n_expert = n_expert;
            f.n_used = n_used;
            f.n_ff_exp = n_ff_exp ? n_ff_exp : dim(t, "ffn_down_exps", 0);
            if (dense) f.n_ff = dim(t, "ffn_up", 1) ? dim(t, "ffn_up", 1) : (int) m.num("feed_forward_length", 0, l);
            if (has(t, "ffn_up_shexp") || has(t, "ffn_down_shexp")) {
                f.n_shared = n_shared ? n_shared : 1;
                f.n_ff_shexp = n_ff_sh ? n_ff_sh : dim(t, "ffn_down_shexp", 0) / f.n_shared;
            }
            f.gating = gating == 2 || has(t, "exp_probs_b") ? Gating::Sigmoid : Gating::Softmax;
            f.expert_bias = has(t, "exp_probs_b");
            f.norm_topk = norm_topk;
            f.weights_scale = w_scale;
            if (n_group > 1 && n_group_used > 0 && n_group_used < n_group) {
                f.n_group = n_group;
                f.n_group_used = n_group_used;
            }
        } else if (dense) {
            f.kind = FfnKind::Dense;
            f.n_ff = dim(t, "ffn_up", 1) ? dim(t, "ffn_up", 1) : (int) m.num("feed_forward_length", 0, l);
        }
        if (gemma) f.act = Activation::GeluTanh;
        else if (nemotron_h) f.act = Activation::ReluSquared;
        else if (out.arch == "inkling2" || out.arch == "inkling2_loop") f.act = Activation::Custom;
        else f.act = Activation::SwiGlu;
        L.post_attn_norm = has(t, "post_attention_norm");
        L.post_ffn_norm = has(t, "post_ffw_norm") || has(t, "post_ffw_norm_1");
        L.out_scale = has(t, "layer_output_scale");
    }
    out.nextn_layers.assign(out.layers.begin() + out.n_layer, out.layers.end());
    out.layers.resize((size_t) out.n_layer);
    // (an MTP-only file - the nextn block apart from its model - has attention in that block alone)
    const bool nextn_attn = std::any_of(out.nextn_layers.begin(), out.nextn_layers.end(),
                                        [](const LayerSpec& l) { return l.attn.kind != AttnKind::None; });
    if (out.count(AttnKind::None) == out.n_layer && !nextn_attn) { err = out.arch + ": no layer has attention tensors"; return false; }
    return true;
}

std::string describe(const ModelSpec& s) {
    std::ostringstream o;
    o << s.arch << (s.name.empty() ? "" : " (" + s.name + ")") << ": " << s.n_layer << " layers, " << s.n_embd
      << " wide, vocab " << s.n_vocab;
    if (s.n_nextn) o << ", " << s.n_nextn << " MTP layer" << (s.n_nextn > 1 ? "s" : "");
    if (s.logit_softcap > 0) o << ", logits soft-capped at " << s.logit_softcap;
    if (s.tied_head) o << ", head tied to the embedding";
    o << "\n";
    // runs of layers alike (kind, heads, widths, window, FFN)
    auto key = [](const LayerSpec& l) {
        std::ostringstream k;
        const AttnSpec& a = l.attn;
        k << name(a.kind);
        if (a.kind == AttnKind::Mla)
            k << " " << a.n_head << " heads, latent " << a.kv_lora_rank << (a.q_lora_rank ? ", q rank " + std::to_string(a.q_lora_rank) : "")
              << ", rope " << a.head_rope;
        else if (a.kind == AttnKind::Mamba2)
            k << " " << a.n_head << " heads of " << a.d_inner / std::max(1, a.n_head) << ", state " << a.d_state;
        else if (a.kind != AttnKind::GatedDeltaNet && a.kind != AttnKind::None)
            k << " " << a.n_head << "/" << a.n_head_kv << " heads of " << a.head_k
              << (a.head_v != a.head_k ? "/" + std::to_string(a.head_v) : "") << (a.window ? ", window " + std::to_string(a.window) : "")
              << ", rope " << a.rope.n_rot << " base " << a.rope.base << (a.rope.freq_factors ? " (factors)" : "")
              << (a.q_norm ? ", q/k norm" : "") << (a.v_is_k ? ", V = K" : "") << (a.v_norm ? ", V normed" : "") << (a.sinks ? ", sinks" : "")
              << (a.output_gate ? ", output gate" : "");
        const FfnSpec& f = l.ffn;
        k << " | " << name(f.kind);
        if (f.kind == FfnKind::Moe) {
            k << " " << f.n_used << " of " << f.n_expert << " experts " << f.n_ff_exp << " wide";
            if (f.n_shared) k << " + " << f.n_shared << " shared " << f.n_ff_shexp;
            if (f.n_ff) k << " + dense " << f.n_ff;
            k << (f.gating == Gating::Sigmoid ? ", sigmoid" : ", softmax") << (f.expert_bias ? " + bias" : "");
            if (f.n_group) k << ", " << f.n_group_used << " of " << f.n_group << " groups";
        } else if (f.kind == FfnKind::Dense) {
            k << " " << f.n_ff;
        }
        return k.str();
    };
    std::vector<std::pair<std::string, std::vector<int>>> runs;
    for (int l = 0; l < s.n_layer; ++l) {
        const std::string k = key(s.layers[(size_t) l]);
        auto it = std::find_if(runs.begin(), runs.end(), [&](const auto& r) { return r.first == k; });
        if (it == runs.end()) runs.push_back({k, {l}});
        else it->second.push_back(l);
    }
    for (const auto& [k, ls] : runs) {
        o << "  " << ls.size() << " x  " << k << "\n      layers ";
        for (size_t i = 0; i < ls.size();) {
            size_t j = i;
            while (j + 1 < ls.size() && ls[j + 1] == ls[j] + 1) ++j;
            o << (i ? "," : "") << ls[i];
            if (j > i) o << "-" << ls[j];
            i = j + 1;
        }
        o << "\n";
    }
    return o.str();
}

}  // namespace strata::core
