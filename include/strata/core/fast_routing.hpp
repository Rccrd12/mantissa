// include/strata/core/fast_routing.hpp - Fast routing: an opt-in that skips some of a token's routed experts the CPU
// would compute.  NOT LOSSLESS: off by default, and an answer computed with it on is not the model's own answer.
//
// The router picks k experts a token (Qwen4: 8 of 256) and weighs them; the light ones of the tail add little to the
// layer's output.  When one of them is a miss (not in the VRAM tier, so the CPU or the PCIe share would compute it),
// Fast routing leaves it out:
//   - an entry is a candidate when its rank among the token's k is `keep` or below (the top `keep` always run), it is
//     a miss, and its weight is under `min_weight` or the experts ranked above it already hold `mass` of the weight;
//   - an expert is left out of a window only when EVERY entry routed to it in that window is a candidate: one the CPU
//     computes anyway for another token costs almost nothing more, so its other rows keep it;
//   - with `renorm`, each token's kept weights are scaled back to a sum of 1 (the router's own normalisation, over the
//     experts that ran); without it a skipped expert's share is simply missing.
// The VRAM tier's hits always run: they are cheap on the GPU, and skipping them would cost quality for no speed.
//
// Header-only and free of CUDA, so tests/fast_routing_test.cpp checks the rule on the host alone.
#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

namespace strata::core {

struct FastRouting {
    float min_weight = 0.0f;   ///< a missed tail expert under this weight may be left out (0: no weight rule)
    float mass = 1.0f;         ///< ...or once the experts ranked above it hold this much weight (1: no mass rule)
    int keep = 64;             ///< the top `keep` of a token's experts always run
    bool renorm = true;        ///< scale the kept weights back to a sum of 1
    bool on() const { return keep >= 1 && keep < 64 && (min_weight > 0.0f || mass < 1.0f); }
};

/// "off", "tail", "mass", or a list of key=value: w (min_weight), p (mass), keep, renorm (0/1).  Presets:
///   tail  w=0.04 keep=6 renorm=1   (the 7th and 8th experts when they are light misses)
///   mass  p=0.90 keep=4 renorm=1   (a dynamic top-k: the misses past 90% of the weight, from the 5th on)
/// A key list may start from a preset: "tail,w=0.03".  ';' and '/' separate as ',' does ("tail/w=0.03" passes through
/// tools that split their own lists on commas).  False and a message for anything else.
inline bool parse_fast_routing(const std::string& spec, FastRouting& out, std::string& err) {
    FastRouting f;
    if (spec.empty() || spec == "off" || spec == "0") { out = f; return true; }
    std::string rest = spec;
    for (char& c : rest)
        if (c == ';' || c == '/') c = ',';
    auto take = [&](const char* name) {
        const size_t n = std::strlen(name);
        if (rest.compare(0, n, name) == 0 && (rest.size() == n || rest[n] == ',')) {
            rest.erase(0, rest.size() == n ? n : n + 1);
            return true;
        }
        return false;
    };
    if (take("tail")) { f.min_weight = 0.04f; f.keep = 6; }
    else if (take("mass")) { f.mass = 0.90f; f.keep = 4; }
    while (!rest.empty()) {
        const size_t comma = rest.find(',');
        const std::string item = rest.substr(0, comma);
        rest.erase(0, comma == std::string::npos ? rest.size() : comma + 1);
        const size_t eq = item.find('=');
        if (eq == std::string::npos || eq + 1 >= item.size()) {
            err = "fast routing: '" + item + "' is not key=value (w, p, keep, renorm), nor off / tail / mass";
            return false;
        }
        const std::string key = item.substr(0, eq), val = item.substr(eq + 1);
        char* end = nullptr;
        const double v = std::strtod(val.c_str(), &end);
        if (end == val.c_str() || *end != '\0') { err = "fast routing: '" + val + "' is not a number"; return false; }
        if (key == "w" && v >= 0.0 && v < 1.0) f.min_weight = (float) v;
        else if (key == "p" && v > 0.0 && v <= 1.0) f.mass = (float) v;
        else if (key == "keep" && v >= 1.0 && v <= 64.0 && v == (double) (int) v) f.keep = (int) v;
        else if (key == "renorm" && (v == 0.0 || v == 1.0)) f.renorm = v != 0.0;
        else {
            err = "fast routing: " + item + " is out of range (w in [0,1), p in (0,1], keep 1-64, renorm 0 or 1)";
            return false;
        }
    }
    if (!f.on() && (f.min_weight > 0.0f || f.mass < 1.0f || f.keep < 64)) {
        // a spec that names a rule but leaves every expert in (keep=64, or no w / p): say so rather than run as off
        if (f.keep >= 64) { err = "fast routing: give keep below the experts a token routes (Qwen4: 8)"; return false; }
        err = "fast routing: give w (a weight) or p (a share of the weight) for the experts past keep";
        return false;
    }
    out = f;
    return true;
}

/// One window's decision.  `ids` / `weights`: n_tok rows of k (the router's order, any); `resident(e)` is true for an
/// expert of this layer in the VRAM tier.  `skip[i]` (n_tok * k entries) is set to 1 for an entry left out, else 0.
/// With `f.renorm`, `weights` is rewritten for the tokens that lost an entry (skipped entries get 0).
/// Returns the entries left out.  k <= 64, n_tok * k <= 1024.
template <class Resident>
int fast_routing_decide(const FastRouting& f, const int32_t* ids, float* weights, int n_tok, int k, int n_expert,
                        Resident resident, uint8_t* skip) {
    const int n = n_tok * k;
    std::memset(skip, 0, (size_t) (n > 0 ? n : 0));
    if (!f.on() || n_tok < 1 || k < 1 || k > 64 || n > 1024 || ids == nullptr || weights == nullptr) return 0;
    uint8_t cand[1024];
    int any = 0;
    for (int t = 0; t < n_tok; ++t) {
        const int32_t* id = ids + t * k;
        const float* w = weights + t * k;
        for (int j = 0; j < k; ++j) {
            // its rank and the weight ranked above it, whatever order the router wrote (ties: the lower slot first)
            int rank = 0;
            float above = 0.0f;
            for (int q = 0; q < k; ++q)
                if (w[q] > w[j] || (w[q] == w[j] && q < j)) { ++rank; above += w[q]; }
            const int32_t e = id[j];
            const bool c = rank >= f.keep && e >= 0 && e < n_expert && !resident(e) &&
                           ((f.min_weight > 0.0f && w[j] < f.min_weight) || (f.mass < 1.0f && above >= f.mass));
            cand[t * k + j] = c ? 1 : 0;
            any |= c ? 1 : 0;
        }
    }
    if (!any) return 0;
    int skipped = 0;
    for (int i = 0; i < n; ++i) {
        if (!cand[i]) continue;
        bool all = true;   // every entry of this expert in the window is a candidate
        for (int q = 0; q < n && all; ++q)
            if (ids[q] == ids[i] && !cand[q]) all = false;
        if (all) { skip[i] = 1; ++skipped; }
    }
    if (skipped == 0 || !f.renorm) return skipped;
    for (int t = 0; t < n_tok; ++t) {
        float kept = 0.0f;
        bool lost = false;
        for (int j = 0; j < k; ++j) {
            if (skip[t * k + j]) lost = true;
            else kept += weights[t * k + j];
        }
        if (!lost) continue;
        const float s = kept > 6.103515625e-5f ? 1.0f / kept : 1.0f;
        for (int j = 0; j < k; ++j) weights[t * k + j] = skip[t * k + j] ? 0.0f : weights[t * k + j] * s;
    }
    return skipped;
}

}  // namespace strata::core
