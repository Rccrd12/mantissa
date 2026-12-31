// tests/core/layer_kinds_test.cpp - which layers are full attention, read from the model file (the ModelSpec's first
// step: `ModelGeometry::full_attention`, filled by `geometry_from_gguf`).  Synthetic qwen4exp GGUFs, no model, no GPU.
//
//   1. a Qwen4-shaped file (attn_q on 3, 7, ... 39, attn_qkv elsewhere, an MTP block after them): the list is the
//      interval rule the engine used before, layer by layer, and the counts are 10 / 30;
//   2. a header-only file (no tensors) falls back to the interval, as before;
//   3. a file whose full-attention layers are not every 4th: the engine takes them where they are;
//   4. `attention.recurrent_layers` that disagrees with the tensors is refused, naming the layer;
//   5. a layer with both attn_q and attn_qkv is refused;
//   6. a file with no full-attention layer is refused (the session lays out one of each kind);
//   7. a default geometry, read from no file, is Qwen3.8's interval: 12 / 36;
//   8. Agnes 3.1 Flash, Qwen4's sizes with 48 layers, is read: 12 / 36; the same sizes with 44 layers are refused.
//
// layout.cpp's per-layer shape checks read a `WeightTable`, which lives in the CUDA runtime: this test does not
// touch them, and the stub below keeps the link to host code.
#include "strata/core/layout.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <set>
#include <string>
#include <vector>

namespace strata::core {
const WeightRef* WeightTable::find(const std::string&) const { return nullptr; }
}  // namespace strata::core

namespace {
int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %-78s %s\n", what.c_str(), ok ? "ok" : "FAIL");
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

struct Fixture {
    int64_t layers = 40, nextn = 1;
    std::set<int64_t> full;            ///< layers with attn_q; the others get attn_qkv
    bool tensors = true;               ///< false: a header-only file
    std::vector<uint32_t> recurrent;   ///< attention.recurrent_layers, when not empty
    std::set<int64_t> both;            ///< layers that also get the other family's tensor
};

// A GGUF v3 qwen4exp file: Qwen4 35B-A3B's sizes in the metadata and F32[8] stand-ins for the tensors.
std::filesystem::path write_gguf(const Fixture& fx, const char* name) {
    std::vector<std::string> names;
    if (fx.tensors)
        for (int64_t l = 0; l < fx.layers + fx.nextn; ++l) {
            const bool q = fx.full.count(l) != 0 || l >= fx.layers;
            names.push_back("blk." + std::to_string(l) + (q ? ".attn_q.weight" : ".attn_qkv.weight"));
            if (fx.both.count(l)) names.push_back("blk." + std::to_string(l) + (q ? ".attn_qkv.weight" : ".attn_q.weight"));
        }
    const std::pair<const char*, uint32_t> u32[] = {
        {"qwen4exp.block_count", (uint32_t) (fx.layers + fx.nextn)},
        {"qwen4exp.nextn_predict_layers", (uint32_t) fx.nextn},
        {"qwen4exp.embedding_length", 2048},
        {"qwen4exp.attention.head_count", 16},
        {"qwen4exp.attention.head_count_kv", 2},
        {"qwen4exp.expert_count", 256},
        {"qwen4exp.expert_used_count", 8},
        {"qwen4exp.expert_feed_forward_length", 512},
        {"qwen4exp.expert_shared_feed_forward_length", 512},
        {"qwen4exp.full_attention_interval", 4},
    };
    std::vector<uint8_t> b;
    put<uint32_t>(b, 0x46554747u);   // "GGUF"
    put<uint32_t>(b, 3);
    put<uint64_t>(b, names.size());
    put<uint64_t>(b, 1 + std::size(u32) + (fx.recurrent.empty() ? 0 : 1));
    put_str(b, "general.architecture");
    put<uint32_t>(b, 8);             // STRING
    put_str(b, "qwen4exp");
    for (const auto& [k, v] : u32) {
        put_str(b, k);
        put<uint32_t>(b, 4);         // U32
        put<uint32_t>(b, v);
    }
    if (!fx.recurrent.empty()) {
        put_str(b, "qwen4exp.attention.recurrent_layers");
        put<uint32_t>(b, 9);         // ARRAY
        put<uint32_t>(b, 4);         // of U32
        put<uint64_t>(b, fx.recurrent.size());
        for (uint32_t x : fx.recurrent) put<uint32_t>(b, x);
    }
    for (size_t i = 0; i < names.size(); ++i) {
        put_str(b, names[i]);
        put<uint32_t>(b, 1);         // n_dims
        put<uint64_t>(b, 8);
        put<uint32_t>(b, 0);         // F32
        put<uint64_t>(b, 32 * i);    // offset from data_start
    }
    b.resize((b.size() + 31) / 32 * 32 + 32 * names.size(), 0);
    const auto path = std::filesystem::temp_directory_path() / name;
    std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(b.data()), (std::streamsize) b.size());
    return path;
}

bool read(const Fixture& fx, const char* name, strata::core::ModelGeometry& g, std::string& err) {
    const auto path = write_gguf(fx, name);
    const bool ok = strata::core::geometry_from_gguf(path.string(), g, err);
    std::filesystem::remove(path);
    return ok;
}

bool old_rule(int64_t l) { return l % 4 == 3; }   // the engine's rule before the per-layer list
}  // namespace

int main() {
    using strata::core::is_qsa_layer;
    std::printf("layer_kinds_test\n");

    {  // 1. Qwen4: the same layers as the interval, one by one
        Fixture fx;
        std::vector<uint32_t> rec;
        for (int64_t l = 0; l < 40; ++l) {
            if (old_rule(l)) fx.full.insert(l);
            rec.push_back(old_rule(l) ? 0 : 1);
        }
        fx.recurrent = rec;
        strata::core::ModelGeometry g;
        std::string err;
        const bool ok = read(fx, "strata_layer_kinds_qwen4.gguf", g, err);
        check(ok, "Qwen4-shaped file is read" + (ok ? std::string() : ": " + err));
        bool same = g.full_attention.size() == 40;
        for (int64_t l = 0; l <= 40; ++l) same = same && is_qsa_layer(g, l) == old_rule(l);
        check(same, "every layer (and the MTP block after them) is what the interval said");
        check(g.n_qsa_layers() == 10 && g.n_gdn_layers() == 30, "10 full-attention and 30 linear layers");
    }
    {  // 2. no tensors: the interval
        Fixture fx;
        fx.tensors = false;
        strata::core::ModelGeometry g;
        std::string err;
        const bool ok = read(fx, "strata_layer_kinds_header.gguf", g, err);
        bool same = ok;
        for (int64_t l = 0; l < 40; ++l) same = same && is_qsa_layer(g, l) == old_rule(l);
        check(same && g.n_qsa_layers() == 10, "a header-only file takes the interval" + (ok ? std::string() : ": " + err));
    }
    {  // 3. full attention where the file has it
        Fixture fx;
        fx.full = {5, 11, 12, 39};
        strata::core::ModelGeometry g;
        std::string err;
        const bool ok = read(fx, "strata_layer_kinds_irregular.gguf", g, err);
        bool same = ok;
        for (int64_t l = 0; l < 40; ++l) same = same && is_qsa_layer(g, l) == (fx.full.count(l) != 0);
        check(same && g.n_qsa_layers() == 4 && g.n_gdn_layers() == 36,
              "layers 5, 11, 12, 39 are the full-attention ones" + (ok ? std::string() : ": " + err));
    }
    {  // 4. recurrent_layers against the tensors
        Fixture fx;
        std::vector<uint32_t> rec;
        for (int64_t l = 0; l < 40; ++l) {
            if (old_rule(l)) fx.full.insert(l);
            rec.push_back(old_rule(l) ? 0 : 1);
        }
        rec[7] = 1;
        fx.recurrent = rec;
        strata::core::ModelGeometry g;
        std::string err;
        const bool ok = read(fx, "strata_layer_kinds_disagree.gguf", g, err);
        check(!ok && err.find("layer 7") != std::string::npos, "recurrent_layers against the tensors: refused, naming layer 7");
    }
    {  // 5. both families on one layer
        Fixture fx;
        for (int64_t l = 0; l < 40; ++l) if (old_rule(l)) fx.full.insert(l);
        fx.both = {9};
        strata::core::ModelGeometry g;
        std::string err;
        const bool ok = read(fx, "strata_layer_kinds_both.gguf", g, err);
        check(!ok && err.find("layer 9") != std::string::npos, "attn_q and attn_qkv on one layer: refused, naming layer 9");
    }
    {  // 6. no full-attention layer
        Fixture fx;
        strata::core::ModelGeometry g;
        std::string err;
        const bool ok = read(fx, "strata_layer_kinds_none.gguf", g, err);
        check(!ok, "no full-attention layer: refused");
    }
    {  // 7. the defaults
        const strata::core::ModelGeometry g;
        bool same = g.full_attention.empty();
        for (int64_t l = 0; l < 48; ++l) same = same && is_qsa_layer(g, l) == old_rule(l);
        check(same && g.n_qsa_layers() == 12 && g.n_gdn_layers() == 36, "a geometry from no file: Qwen3.8's interval, 12 / 36");
    }
    {  // 8. Agnes 3.1 Flash: Qwen4 35B-A3B's sizes, 48 layers
        Fixture fx;
        fx.layers = 48;
        for (int64_t l = 0; l < 48; ++l) if (old_rule(l)) fx.full.insert(l);
        strata::core::ModelGeometry g;
        std::string err;
        const bool ok = read(fx, "strata_layer_kinds_agnes.gguf", g, err);
        check(ok && g.n_layers == 48 && g.n_embd == 2048 && g.n_qsa_layers() == 12 && g.n_gdn_layers() == 36,
              "Agnes 3.1 Flash, 48 layers 2048 wide, is read: 12 / 36" + (ok ? std::string() : ": " + err));
        fx.layers = 44;
        const bool other = read(fx, "strata_layer_kinds_44.gguf", g, err);
        check(!other && err.find("44 layers") != std::string::npos, "44 layers of the same sizes: refused, naming them");
    }

    std::printf(g_fail ? "FAILED (%d)\n" : "all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
