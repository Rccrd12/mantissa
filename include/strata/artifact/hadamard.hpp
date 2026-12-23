// include/strata/artifact/hadamard.hpp - the rotation a Gyro GGUF declares (prism.hadamard.*, AgentionAI's format,
// SPEC.md section 8 of gitlab.com/agentionai-group/agention-gyro): the weights it lists are stored with every row w as
// H (s * w), H the normalised Walsh-Hadamard matrix over each `block` values and s a +-1 vector for the row's width.
// H is its own inverse and s its own reciprocal, so W x = W_stored (H (s * x)): the engine rotates the input.
#pragma once

#include "strata/artifact/gguf_reader.hpp"

#include <cmath>
#include <cstdint>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata {

struct Hadamard {
    int block = 0;                              // 0: the file declares no rotation
    std::map<int, std::vector<float>> signs;    // by input width
    std::set<std::string> weights;              // the tensors stored rotated

    bool rotated(const std::string& tensor) const { return weights.count(tensor) != 0; }
    /// The signs of an input of `width` values.
    const std::vector<float>& signs_for(int width) const {
        const auto it = signs.find(width);
        if (it == signs.end()) throw std::runtime_error("prism.hadamard: no signs for a width of " + std::to_string(width));
        return it->second;
    }
};

/// A file's rotation (File: get and get_full by key, as GgufFile's).  Throws on one this reader does not know: read as
/// plain weights it would give noise.
template <class File>
inline Hadamard read_hadamard(const File& f) {
    Hadamard h;
    const std::string p = "prism.hadamard.";
    const MetaValue* ver = f.get(p + "version");
    if (ver == nullptr) return h;
    auto bad = [](const std::string& what) { throw std::runtime_error("prism.hadamard: " + what); };
    auto text = [&](const char* k) { const MetaValue* v = f.get(p + k); return v ? v->s : std::string(); };
    auto list = [&](const char* k) {
        MetaValue v;
        if (!f.get_full(p + k, v) || v.type != MetaType::ARRAY) bad(std::string("no list ") + k);
        return v.items;
    };
    if (ver->num() != 1) bad("version " + std::to_string((int) ver->num()) + ", this engine reads 1");
    if (text("transform") != "normalized-sylvester-walsh-hadamard") bad("transform " + text("transform"));
    if (text("axis") != "input-last-dimension") bad("axis " + text("axis"));
    for (const char* k : {"inverse_weight_names", "tied_output", "gdn_v_grouped"})
        if (f.get(p + k) != nullptr) bad(std::string(k) + " is not supported");
    const MetaValue* b = f.get(p + "block_size");
    h.block = b ? (int) b->num() : 0;
    if (h.block != 128) bad("block_size " + std::to_string(h.block) + ", this engine reads 128");
    for (const MetaValue& w : list("weight_names")) h.weights.insert(w.s);
    const std::string mode = text("sign_mode");
    if (mode != "explicit") bad("sign_mode " + mode);
    const auto widths = list("sign_widths"), values = list("sign_values");
    size_t at = 0;
    for (const MetaValue& w : widths) {
        const int n = (int) w.num();
        if (n <= 0 || n % h.block != 0 || at + (size_t) n > values.size() || h.signs.count(n)) bad("sign_widths");
        std::vector<float>& s = h.signs[n];
        for (int i = 0; i < n; ++i) {
            const int64_t v = (int64_t) values[at + (size_t) i].u;   // (a negative integer is kept in u, sign-extended)
            if (v != 1 && v != -1) bad("sign_values");
            s.push_back((float) v);
        }
        at += (size_t) n;
    }
    if (at != values.size()) bad("sign_values");
    return h;
}

/// x (n values, a multiple of 128) rotated in place: each 128 values H (s * x).  s: their signs (nullptr: all +1).
inline void hadamard128(float* x, const float* s, int n) {
    for (int b = 0; b < n; b += 128) {
        float* v = x + b;
        if (s != nullptr)
            for (int i = 0; i < 128; ++i) v[i] *= s[b + i];
        for (int h = 1; h < 128; h *= 2)
            for (int i = 0; i < 128; i += 2 * h)
                for (int j = i; j < i + h; ++j) {
                    const float a = v[j], c = v[j + h];
                    v[j] = a + c;
                    v[j + h] = a - c;
                }
        for (int i = 0; i < 128; ++i) v[i] *= 0.08838834764831845f;   // 1 / sqrt(128)
    }
}

}  // namespace strata
