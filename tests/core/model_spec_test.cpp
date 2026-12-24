// tests/core/model_spec_test.cpp - ModelSpec read from synthetic GGUF headers (no weights, no GPU): the four kinds of
// model it is the common description of, written with their own metadata names and tensor names.
//
//   1. Gemma 4 26B-A4B: 25 sliding layers (window 1024, 8 KV heads of 256) and 5 full ones (2 KV heads of 512, no
//      attn_v: V = K, rope_freqs), a MoE of 8 of 128 experts with a dense block beside it, post-norms, the output scale,
//      soft-capped logits, the head tied to the embedding;
//   2. Qwen4-35B-A3B: Gated DeltaNet and QSA (an indexer) layers where their tensors are, a shared expert, the MTP
//      layer after them counted apart;
//   3. a Qwen3-MoE-shaped model: plain GQA on every layer, q/k norms, 8 of 128 experts and no shared one;
//   4. a DeepSeek-V3-shaped model: MLA (q and kv ranks), three dense layers first, then sigmoid-gated experts with a
//      bias, picked in 4 of 8 groups, and a shared expert;
//   5. a Nemotron-3-Nano-shaped model: Mamba-2, attention without rope and gateless experts, each a layer of its own;
//   6. a file with no layer this reader knows is refused, saying so.
#include "strata/core/model_spec.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

using namespace strata::core;

namespace {
int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %-90s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

template <class T> void put(std::vector<uint8_t>& b, T v) {
    const auto n = b.size();
    b.resize(n + sizeof(T));
    std::memcpy(b.data() + n, &v, sizeof(T));
}
void put_str(std::vector<uint8_t>& b, const std::string& s) {
    put<uint64_t>(b, s.size());
    b.insert(b.end(), s.begin(), s.end());
}

// metadata values: a U32, an F32, a string, or an array of U32 / BOOL
struct Kv {
    std::string key;
    int kind;                    // 0 u32, 1 f32, 2 string, 3 u32 array, 4 bool array
    double num = 0;
    std::string s;
    std::vector<uint32_t> arr;
};
Kv U(const std::string& k, double v) { return {k, 0, v, {}, {}}; }
Kv F(const std::string& k, double v) { return {k, 1, v, {}, {}}; }
Kv S(const std::string& k, const std::string& v) { return {k, 2, 0, v, {}}; }
Kv A(const std::string& k, std::vector<uint32_t> v) { return {k, 3, 0, {}, std::move(v)}; }
Kv B(const std::string& k, std::vector<uint32_t> v) { return {k, 4, 0, {}, std::move(v)}; }

struct T { std::string name; std::vector<uint64_t> shape; };

ModelSpec read(const std::vector<Kv>& kv, const std::vector<T>& ts, const char* file, bool& ok, std::string& err) {
    std::vector<uint8_t> b;
    put<uint32_t>(b, 0x46554747u);
    put<uint32_t>(b, 3);
    put<uint64_t>(b, ts.size());
    put<uint64_t>(b, kv.size());
    for (const Kv& k : kv) {
        put_str(b, k.key);
        switch (k.kind) {
        case 0: put<uint32_t>(b, 4); put<uint32_t>(b, (uint32_t) k.num); break;
        case 1: put<uint32_t>(b, 6); put<float>(b, (float) k.num); break;
        case 2: put<uint32_t>(b, 8); put_str(b, k.s); break;
        default:
            put<uint32_t>(b, 9);
            put<uint32_t>(b, k.kind == 3 ? 4 : 7);
            put<uint64_t>(b, k.arr.size());
            for (uint32_t x : k.arr) {
                if (k.kind == 3) put<uint32_t>(b, x);
                else put<uint8_t>(b, (uint8_t) x);
            }
        }
    }
    for (size_t i = 0; i < ts.size(); ++i) {
        put_str(b, ts[i].name);
        put<uint32_t>(b, (uint32_t) ts[i].shape.size());
        for (uint64_t d : ts[i].shape) put<uint64_t>(b, d);
        put<uint32_t>(b, 0);            // F32 (no data is read)
        put<uint64_t>(b, 32 * i);
    }
    b.resize((b.size() + 31) / 32 * 32 + 32 * ts.size(), 0);
    const auto path = std::filesystem::temp_directory_path() / file;
    std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(b.data()), (std::streamsize) b.size());
    ModelSpec spec;
    {
        strata::GgufFile g(path.string());
        ok = read_model_spec(g, spec, err);
    }
    std::filesystem::remove(path);
    return spec;
}

void blk(std::vector<T>& ts, int l, const std::string& n, std::vector<uint64_t> shape) {
    ts.push_back({"blk." + std::to_string(l) + "." + n + ".weight", std::move(shape)});
}
}  // namespace

int main() {
    std::printf("model_spec_test\n");
    {   // 1. Gemma 4 26B-A4B
        const int L = 30, E = 2816;
        std::vector<uint32_t> pat, kvh;
        for (int l = 0; l < L; ++l) { pat.push_back(l % 6 != 5); kvh.push_back(l % 6 == 5 ? 2 : 8); }
        std::vector<Kv> kv = {S("general.architecture", "gemma4"), S("general.name", "Gemma-4-26B-A4B-It"),
                              U("gemma4.block_count", L), U("gemma4.embedding_length", E),
                              U("gemma4.attention.head_count", 16), A("gemma4.attention.head_count_kv", kvh),
                              U("gemma4.attention.key_length", 512), U("gemma4.attention.value_length", 512),
                              U("gemma4.attention.key_length_swa", 256), U("gemma4.attention.value_length_swa", 256),
                              U("gemma4.attention.sliding_window", 1024), B("gemma4.attention.sliding_window_pattern", pat),
                              U("gemma4.rope.dimension_count", 512), U("gemma4.rope.dimension_count_swa", 256),
                              F("gemma4.rope.freq_base", 1e6), F("gemma4.rope.freq_base_swa", 1e4),
                              F("gemma4.attention.layer_norm_rms_epsilon", 1e-6), U("gemma4.expert_count", 128),
                              U("gemma4.expert_used_count", 8), U("gemma4.expert_feed_forward_length", 704),
                              U("gemma4.feed_forward_length", 2112), F("gemma4.final_logit_softcapping", 30)};
        std::vector<T> ts = {{"token_embd.weight", {E, 262144}}, {"rope_freqs.weight", {256}}};
        for (int l = 0; l < L; ++l) {
            const bool full = l % 6 == 5;
            const uint64_t D = full ? 512 : 256, kvn = full ? 2 : 8;
            blk(ts, l, "attn_q", {E, 16 * D});
            blk(ts, l, "attn_k", {E, kvn * D});
            if (!full) blk(ts, l, "attn_v", {E, kvn * D});
            blk(ts, l, "attn_output", {16 * D, E});
            blk(ts, l, "attn_q_norm", {D});
            blk(ts, l, "attn_k_norm", {D});
            blk(ts, l, "post_attention_norm", {E});
            blk(ts, l, "ffn_gate", {E, 2112});
            blk(ts, l, "ffn_up", {E, 2112});
            blk(ts, l, "ffn_down", {2112, E});
            blk(ts, l, "ffn_gate_inp", {E, 128});
            blk(ts, l, "ffn_gate_up_exps", {E, 1408, 128});
            blk(ts, l, "ffn_down_exps", {704, E, 128});
            blk(ts, l, "post_ffw_norm", {E});
            blk(ts, l, "layer_output_scale", {1});
        }
        bool ok; std::string err;
        const ModelSpec s = read(kv, ts, "strata_spec_gemma4.gguf", ok, err);
        check(ok, "Gemma 4 26B-A4B is read" + (ok ? std::string() : ": " + err));
        if (ok) {
            check(s.n_layer == 30 && s.n_embd == E && s.n_vocab == 262144, "30 layers, 2816 wide, vocab 262144");
            check(s.count(AttnKind::Sliding) == 25 && s.count(AttnKind::Full) == 5, "25 sliding and 5 full layers");
            const AttnSpec& a0 = s.layers[0].attn;
            const AttnSpec& a5 = s.layers[5].attn;
            check(a0.window == 1024 && a0.n_head == 16 && a0.n_head_kv == 8 && a0.head_k == 256 && !a0.v_is_k &&
                  a0.rope.n_rot == 256 && a0.rope.base == 1e4 && !a0.rope.freq_factors,
                  "a sliding layer: window 1024, 16 / 8 heads of 256, rope 256 base 1e4");
            check(a5.window == 0 && a5.n_head_kv == 2 && a5.head_k == 512 && a5.v_is_k && a5.rope.n_rot == 512 &&
                  a5.rope.base == 1e6 && a5.rope.freq_factors,
                  "a full layer: 2 KV heads of 512, V = K, rope 512 base 1e6 with its factors");
            check(a0.q_norm && a0.k_norm && a0.scale == 1.0f && a0.v_norm && a5.v_norm, "q / k norms, V normed, logits unscaled");
            const FfnSpec& f = s.layers[0].ffn;
            check(f.kind == FfnKind::Moe && f.n_expert == 128 && f.n_used == 8 && f.n_ff_exp == 704 && f.n_ff == 2112 &&
                  f.gate_up_fused && f.act == Activation::GeluTanh && f.gating == Gating::Softmax,
                  "8 of 128 experts 704 wide (gate+up fused), a dense GELU block 2112 beside them");
            check(s.layers[0].post_attn_norm && s.layers[0].post_ffn_norm && s.layers[0].out_scale,
                  "post-attention / post-FFN norms and the layer's output scale");
            check(s.logit_softcap == 30 && s.tied_head && s.embed_scaled, "logits capped at 30, head tied, embedding scaled");
        }
        std::printf("%s", describe(s).c_str());
    }
    {   // 2. Qwen4-35B-A3B: GDN / QSA by tensors, the MTP layer apart
        const int L = 40, E = 2048;
        std::vector<Kv> kv = {S("general.architecture", "qwen4exp"), U("qwen4exp.block_count", L + 1),
                              U("qwen4exp.nextn_predict_layers", 1), U("qwen4exp.embedding_length", E),
                              U("qwen4exp.attention.head_count", 16), U("qwen4exp.attention.head_count_kv", 2),
                              U("qwen4exp.attention.key_length", 256), U("qwen4exp.attention.value_length", 256),
                              U("qwen4exp.rope.dimension_count", 64), F("qwen4exp.rope.freq_base", 1e7),
                              U("qwen4exp.expert_count", 256), U("qwen4exp.expert_used_count", 8),
                              U("qwen4exp.expert_feed_forward_length", 512),
                              U("qwen4exp.expert_shared_feed_forward_length", 512)};
        std::vector<T> ts = {{"token_embd.weight", {E, 248320}}, {"output.weight", {E, 248320}}};
        for (int l = 0; l <= L; ++l) {
            if (l % 4 == 3 || l == L) {
                blk(ts, l, "attn_q", {E, 16 * 256 * 2});   // (Q and its gate)
                blk(ts, l, "attn_k", {E, 512});
                blk(ts, l, "attn_v", {E, 512});
                blk(ts, l, "attn_q_norm", {256});
                blk(ts, l, "attn_k_norm", {256});
                if (l < L) { blk(ts, l, "indexer.q_proj", {E, 512}); blk(ts, l, "indexer.k_proj", {E, 128}); }
            } else {
                blk(ts, l, "attn_qkv", {E, 8192});
                blk(ts, l, "attn_gate", {E, 4096});
                blk(ts, l, "ssm_conv1d", {4, 8192});
                blk(ts, l, "ssm_beta", {E, 32});
                blk(ts, l, "ssm_a", {32});
            }
            blk(ts, l, "ffn_gate_inp", {E, 256});
            blk(ts, l, "ffn_gate_exps", {E, 512, 256});
            blk(ts, l, "ffn_up_exps", {E, 512, 256});
            blk(ts, l, "ffn_down_exps", {512, E, 256});
            blk(ts, l, "ffn_gate_shexp", {E, 512});
            blk(ts, l, "ffn_up_shexp", {E, 512});
            blk(ts, l, "ffn_down_shexp", {512, E});
        }
        bool ok; std::string err;
        const ModelSpec s = read(kv, ts, "strata_spec_qwen4.gguf", ok, err);
        check(ok, "Qwen4-35B-A3B is read" + (ok ? std::string() : ": " + err));
        if (ok) {
            check(s.n_layer == 40 && s.n_nextn == 1, "40 layers and the MTP layer apart");
            check(s.nextn_layers.size() == 1 && s.nextn_layers[0].attn.kind == AttnKind::Full &&
                      s.nextn_layers[0].ffn.kind == FfnKind::Moe && s.nextn_layers[0].ffn.n_expert == 256,
                  "the MTP layer read as a layer: full attention (no indexer), 256 experts");
            check(s.count(AttnKind::GatedDeltaNet) == 30 && s.count(AttnKind::Qsa) == 10 && s.layers[3].attn.kind == AttnKind::Qsa,
                  "30 Gated DeltaNet layers, 10 QSA (layer 3 the first)");
            check(s.layers[3].attn.n_head == 16 && s.layers[3].attn.n_head_kv == 2 && s.layers[3].attn.head_k == 256 &&
                  s.layers[3].attn.rope.n_rot == 64 && s.layers[3].attn.rope.base == 1e7,
                  "QSA: 16 / 2 heads of 256 (Q's gate not counted as heads), rope 64 base 1e7");
            const FfnSpec& f = s.layers[0].ffn;
            check(f.kind == FfnKind::Moe && f.n_used == 8 && f.n_expert == 256 && f.n_shared == 1 && f.n_ff_shexp == 512 &&
                  f.n_ff == 0 && !f.gate_up_fused, "8 of 256 experts and a shared one 512 wide");
            check(!s.tied_head && s.layers[0].attn.output_gate == false, "its own head; a GDN layer's gate is GDN's");
        }
        // an MTP-only file: the same metadata, the tensors of the MTP layer alone
        std::vector<T> mt;
        for (const T& t : ts)
            if (t.name.rfind("blk." + std::to_string(L) + ".", 0) == 0) mt.push_back(t);
        const ModelSpec m = read(kv, mt, "strata_spec_qwen4_mtp.gguf", ok, err);
        check(ok && m.nextn_layers.size() == 1 && m.nextn_layers[0].attn.kind == AttnKind::Full &&
                  m.count(AttnKind::None) == L,
              "an MTP-only file is read: its layer apart, the model's empty" + (ok ? std::string() : ": " + err));
        std::printf("%s", describe(s).c_str());
    }
    {   // 3. Qwen3-MoE-shaped
        const int L = 4, E = 2048;
        std::vector<Kv> kv = {S("general.architecture", "qwen3moe"), U("qwen3moe.block_count", L),
                              U("qwen3moe.embedding_length", E), U("qwen3moe.attention.head_count", 32),
                              U("qwen3moe.attention.head_count_kv", 4), U("qwen3moe.attention.key_length", 128),
                              U("qwen3moe.attention.value_length", 128), F("qwen3moe.rope.freq_base", 1e6),
                              U("qwen3moe.expert_count", 128), U("qwen3moe.expert_used_count", 8),
                              U("qwen3moe.expert_feed_forward_length", 768)};
        std::vector<T> ts = {{"token_embd.weight", {E, 151936}}, {"output.weight", {E, 151936}}};
        for (int l = 0; l < L; ++l) {
            blk(ts, l, "attn_q", {E, 4096});
            blk(ts, l, "attn_k", {E, 512});
            blk(ts, l, "attn_v", {E, 512});
            blk(ts, l, "attn_q_norm", {128});
            blk(ts, l, "attn_k_norm", {128});
            blk(ts, l, "ffn_gate_inp", {E, 128});
            blk(ts, l, "ffn_gate_exps", {E, 768, 128});
            blk(ts, l, "ffn_up_exps", {E, 768, 128});
            blk(ts, l, "ffn_down_exps", {768, E, 128});
        }
        bool ok; std::string err;
        const ModelSpec s = read(kv, ts, "strata_spec_qwen3moe.gguf", ok, err);
        check(ok && s.count(AttnKind::Full) == 4, "Qwen3-MoE: 4 full GQA layers");
        if (ok) {
            const AttnSpec& a = s.layers[0].attn;
            check(a.n_head == 32 && a.n_head_kv == 4 && a.head_k == 128 && a.rope.n_rot == 128 && a.q_norm && a.scale == 0,
                  "32 / 4 heads of 128, rope on all 128 dims, q / k norms, 1/sqrt(d)");
            check(s.layers[0].ffn.n_shared == 0 && s.layers[0].ffn.act == Activation::SwiGlu && !s.embed_scaled,
                  "SwiGLU experts, no shared one, the embedding unscaled");
        }
        std::printf("%s", describe(s).c_str());
    }
    {   // Flint-shaped: sliding and full layers, the full ones without rope (attention.rope_pattern), sinks
        const int L = 4, E = 512;
        std::vector<uint32_t> swa = {1, 1, 1, 0}, rp = {1, 1, 1, 0};
        std::vector<Kv> kv = {S("general.architecture", "flint"), U("flint.block_count", L), U("flint.embedding_length", E),
                              U("flint.attention.head_count", 8), U("flint.attention.head_count_kv", 2),
                              U("flint.attention.key_length", 64), U("flint.attention.value_length", 64),
                              U("flint.rope.dimension_count", 64), F("flint.rope.freq_base", 1e6),
                              U("flint.attention.sliding_window", 128), B("flint.attention.sliding_window_pattern", swa),
                              B("flint.attention.rope_pattern", rp), U("flint.expert_count", 16), U("flint.expert_used_count", 2)};
        std::vector<T> ts = {{"token_embd.weight", {E, 1000}}, {"output.weight", {E, 1000}}};
        for (int l = 0; l < L; ++l) {
            blk(ts, l, "attn_q", {E, 512});
            blk(ts, l, "attn_k", {E, 128});
            blk(ts, l, "attn_v", {E, 128});
            blk(ts, l, "attn_sinks", {8});
            blk(ts, l, "ffn_gate_inp", {E, 16});
            blk(ts, l, "ffn_gate_exps", {E, 64, 16});
            blk(ts, l, "ffn_up_exps", {E, 64, 16});
            blk(ts, l, "ffn_down_exps", {64, E, 16});
        }
        bool ok; std::string err;
        const ModelSpec s = read(kv, ts, "strata_spec_flint.gguf", ok, err);
        check(ok && s.layers[0].attn.rope.n_rot == 64 && s.layers[3].attn.rope.n_rot == 0 && s.layers[3].attn.sinks,
              "Flint: rope on the sliding layers, none on the full one (rope_pattern), sinks");
    }
    {   // 4. DeepSeek-V3-shaped (MLA)
        const int L = 5, E = 7168;
        std::vector<Kv> kv = {S("general.architecture", "deepseek2"), U("deepseek2.block_count", L),
                              U("deepseek2.embedding_length", E), U("deepseek2.attention.head_count", 128),
                              U("deepseek2.attention.head_count_kv", 128), U("deepseek2.attention.key_length", 192),
                              U("deepseek2.attention.value_length", 128), U("deepseek2.attention.q_lora_rank", 1536),
                              U("deepseek2.attention.kv_lora_rank", 512), U("deepseek2.rope.dimension_count", 64),
                              U("deepseek2.leading_dense_block_count", 3), U("deepseek2.expert_count", 256),
                              U("deepseek2.expert_used_count", 8), U("deepseek2.expert_feed_forward_length", 2048),
                              U("deepseek2.expert_shared_count", 1), U("deepseek2.expert_gating_func", 2),
                              F("deepseek2.expert_weights_scale", 2.5), U("deepseek2.feed_forward_length", 18432),
                              U("deepseek2.expert_group_count", 8), U("deepseek2.expert_group_used_count", 4)};
        std::vector<T> ts = {{"token_embd.weight", {E, 129280}}, {"output.weight", {E, 129280}}};
        for (int l = 0; l < L; ++l) {
            blk(ts, l, "attn_q_a", {E, 1536});
            blk(ts, l, "attn_q_a_norm", {1536});
            blk(ts, l, "attn_q_b", {1536, 128 * 192});
            blk(ts, l, "attn_kv_a_mqa", {E, 576});
            blk(ts, l, "attn_kv_a_norm", {512});
            blk(ts, l, "attn_k_b", {128, 512, 128});
            blk(ts, l, "attn_v_b", {512, 128, 128});
            blk(ts, l, "attn_output", {128 * 128, E});
            if (l < 3) {
                blk(ts, l, "ffn_gate", {E, 18432});
                blk(ts, l, "ffn_up", {E, 18432});
                blk(ts, l, "ffn_down", {18432, E});
            } else {
                blk(ts, l, "ffn_gate_inp", {E, 256});
                blk(ts, l, "exp_probs_b", {256});
                blk(ts, l, "ffn_gate_exps", {E, 2048, 256});
                blk(ts, l, "ffn_up_exps", {E, 2048, 256});
                blk(ts, l, "ffn_down_exps", {2048, E, 256});
                blk(ts, l, "ffn_gate_shexp", {E, 2048});
                blk(ts, l, "ffn_up_shexp", {E, 2048});
                blk(ts, l, "ffn_down_shexp", {2048, E});
            }
        }
        bool ok; std::string err;
        const ModelSpec s = read(kv, ts, "strata_spec_deepseek.gguf", ok, err);
        check(ok && s.count(AttnKind::Mla) == 5, "DeepSeek-V3: 5 MLA layers");
        if (ok) {
            const AttnSpec& a = s.layers[0].attn;
            check(!a.rope.neox && a.q_lora_rank == 1536 && a.kv_lora_rank == 512 && a.head_rope == 64 && a.head_k == 192 && a.head_v == 128,
                  "q rank 1536, latent 512, rope 64, heads 192 / 128");
            check(s.count(FfnKind::Dense) == 3 && s.layers[0].ffn.n_ff == 18432, "three dense layers 18432 wide first");
            const FfnSpec& f = s.layers[4].ffn;
            check(f.kind == FfnKind::Moe && f.gating == Gating::Sigmoid && f.expert_bias && f.n_shared == 1 &&
                  f.n_ff_shexp == 2048 && f.weights_scale == 2.5f,
                  "then sigmoid-gated experts with a bias, one shared expert, weights scaled 2.5");
            check(f.n_group == 8 && f.n_group_used == 4 && s.layers[0].ffn.n_group == 0,
                  "picked in 4 of 8 groups (expert_group_count / _used_count), the dense layers without");
        }
        std::printf("%s", describe(s).c_str());
    }
    {   // 5. Nemotron-3-Nano-shaped: a layer is a mixer or a feed-forward, never both
        const int L = 5, E = 2688;
        std::vector<Kv> kv = {S("general.architecture", "nemotron_h_moe"), U("nemotron_h_moe.block_count", L),
                              U("nemotron_h_moe.embedding_length", E),
                              A("nemotron_h_moe.feed_forward_length", {0, 1856, 0, 1856, 1856}),
                              U("nemotron_h_moe.attention.head_count", 32),
                              A("nemotron_h_moe.attention.head_count_kv", {0, 0, 2, 0, 0}),
                              U("nemotron_h_moe.attention.key_length", 128), U("nemotron_h_moe.attention.value_length", 128),
                              F("nemotron_h_moe.attention.layer_norm_rms_epsilon", 1e-5),
                              U("nemotron_h_moe.rope.dimension_count", 84), F("nemotron_h_moe.rope.freq_base", 1e4),
                              U("nemotron_h_moe.ssm.conv_kernel", 4), U("nemotron_h_moe.ssm.state_size", 128),
                              U("nemotron_h_moe.ssm.group_count", 8), U("nemotron_h_moe.ssm.inner_size", 4096),
                              U("nemotron_h_moe.expert_count", 128), U("nemotron_h_moe.expert_used_count", 6),
                              U("nemotron_h_moe.expert_feed_forward_length", 1856),
                              U("nemotron_h_moe.expert_shared_feed_forward_length", 3712),
                              U("nemotron_h_moe.expert_shared_count", 1), F("nemotron_h_moe.expert_weights_scale", 2.5)};
        std::vector<T> ts = {{"token_embd.weight", {E, 131072}}, {"output.weight", {E, 131072}}};
        for (int l = 0; l < L; ++l) {
            blk(ts, l, "attn_norm", {E});
            if (l == 0) {
                blk(ts, l, "ssm_in", {E, 10304});
                blk(ts, l, "ssm_conv1d", {4, 6144});
                ts.push_back({"blk.0.ssm_conv1d.bias", {6144}});
                ts.push_back({"blk.0.ssm_dt.bias", {64}});
                ts.push_back({"blk.0.ssm_a", {1, 64}});
                ts.push_back({"blk.0.ssm_d", {1, 64}});
                blk(ts, l, "ssm_norm", {512, 8});
                blk(ts, l, "ssm_out", {4096, E});
            } else if (l == 2) {
                blk(ts, l, "attn_q", {E, 4096});
                blk(ts, l, "attn_k", {E, 256});
                blk(ts, l, "attn_v", {E, 256});
                blk(ts, l, "attn_output", {4096, E});
            } else {
                blk(ts, l, "ffn_gate_inp", {E, 128});
                ts.push_back({"blk." + std::to_string(l) + ".exp_probs_b.bias", {128}});
                blk(ts, l, "ffn_up_exps", {E, 1856, 128});
                blk(ts, l, "ffn_down_exps", {1856, E, 128});
                blk(ts, l, "ffn_up_shexp", {E, 3712});
                blk(ts, l, "ffn_down_shexp", {3712, E});
                if (l == 4) blk(ts, l, "ffn_latent_down", {E, 1024});
            }
        }
        bool ok; std::string err;
        const ModelSpec s = read(kv, ts, "strata_spec_nemotron.gguf", ok, err);
        check(ok, "Nemotron 3 Nano is read" + (ok ? std::string() : ": " + err));
        if (ok) {
            const AttnSpec& m = s.layers[0].attn;
            check(m.kind == AttnKind::Mamba2 && m.n_head == 64 && m.d_inner == 4096 && m.d_state == 128 && m.d_conv == 4 &&
                  m.n_group == 8 && s.layers[0].ffn.kind == FfnKind::None,
                  "a Mamba-2 layer: 64 heads of 64, state 128, convolution 4, 8 groups, no feed-forward");
            const AttnSpec& a = s.layers[2].attn;
            check(a.kind == AttnKind::Full && a.n_head == 32 && a.n_head_kv == 2 && a.head_k == 128 && a.rope.n_rot == 0 &&
                  s.layers[2].ffn.kind == FfnKind::None, "an attention layer: 32 / 2 heads of 128, no rope, no feed-forward");
            const FfnSpec& f = s.layers[1].ffn;
            check(s.layers[1].attn.kind == AttnKind::None && f.kind == FfnKind::Moe && f.n_used == 6 && f.n_ff_exp == 1856 &&
                  f.n_ff_shexp == 3712 && f.act == Activation::ReluSquared && f.gating == Gating::Sigmoid && f.expert_bias &&
                  !f.latent, "an expert layer without a mixer: 6 of 128 experts and a shared one, relu squared, no gate");
            check(s.layers[4].ffn.latent, "experts between two projections are marked (ffn_latent_down)");
        }
        std::printf("%s", describe(s).c_str());
    }
    {   // 6. nothing this reader knows
        std::vector<Kv> kv = {S("general.architecture", "mystery"), U("mystery.block_count", 2),
                              U("mystery.embedding_length", 64)};
        std::vector<T> ts = {{"blk.0.foo.weight", {64}}, {"blk.1.foo.weight", {64}}};
        bool ok; std::string err;
        read(kv, ts, "strata_spec_mystery.gguf", ok, err);
        check(!ok && err.find("no layer has attention") != std::string::npos, "an unknown file is refused: " + err);
    }
    std::printf("model_spec_test: %s\n", g_fail ? "FAILED" : "all passed");
    return g_fail ? 1 : 0;
}
