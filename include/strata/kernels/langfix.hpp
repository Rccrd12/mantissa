// include/strata/kernels/langfix.hpp - a language-conditioned correction of the head's logits (Qwen4-35B-A3B's
// language mixing: Chinese characters and English words inside answers in other languages).
//
// The method and the fitted tables are yi-sudo's qwen4-langfix (https://github.com/yi-sudo/qwen4-langfix, Apache-2.0),
// ported here after its Basalt port (https://github.com/yi-sudo/qwen4-langfix-basalt, Apache-2.0); see
// src/kernels/cuda/langfix.cu.  For every row the verifier scores, with head input h (the output head's input: the
// final hyper-connection read's `mixed`, n_embd wide):
//
//   p = softmax(D . h + b)            D [K][n_embd], b [K]: a linear probe over K languages
//   g = clamp((max p - t0) / (t1 - t0), 0, 1)                  (file version 2; version 1: g = 1)
//   logits[v] += beta * (g * (A[v] . p) + (1 - g) * agreed[v])  A [n_vocab][K]: per token and language, a log-score shift
//
// agreed[v] is the largest (mildest) A[v][k] over the plausible languages, p_k >= min(rho, max p), and 0 when no
// language has A[v][k] >= 0 (a script no language in the file uses).  A row the probe is unsure about keeps only what
// its candidate languages agree on.  A only lowers scripts a language practically never uses (Han characters in
// Italian, English words in German...), so the order inside a script is unchanged and a translation asked for still
// works: p follows the text being written.
//
// The file is the Basalt port's langfix.bin ("LFX1", written by its tools/convert_langfix.py):
//    0 char[4] "LFX1" | 4 u32 version 1 or 2 | 8 u32 K | 12 u32 n_embd | 16 u32 n_vocab | 20 f32 beta |
//   24 u32 names_bytes (K * 16) | 28 u32 0 | version 2: 32 f32 t0 | 36 f32 t1 | 40 f32 rho | 44 u32 0 |
//   char[K][16] names | f32 D[K][n_embd] | f32 b[K] | f32 A[n_vocab][K]          (little-endian)
//
// Off unless MANTISSA_LANGFIX names such a file: unset, nothing is loaded, no kernel is recorded and the engine's
// output is bitwise what it was.  The reader and the reference below are host code (tests/langfix_test.cpp);
// langfix_prepare / langfix_apply are the CUDA side.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace strata::kernels {

constexpr int kLangfixMaxLang = 32;   // K the kernels take (the published v4 file: 30 languages)

struct LangfixTables {
    int K = 0, N = 0, V = 0;
    int version = 0;
    float beta = 0.0f;
    float gate_t0 = 0.0f, gate_t1 = 0.0f, gate_rho = 0.0f;   // t1 <= t0 (and version 1): no gate, g = 1
    std::vector<std::string> names;
    std::vector<float> D, b, A;

    bool gated() const { return gate_t1 > gate_t0; }
};

/// Read a LFX1 file.  False with `err` on a file that is not one, or is cut short.
inline bool langfix_read(const std::string& path, LangfixTables& out, std::string& err) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    auto fail = [&](const std::string& why) {
        err = "langfix: " + path + ": " + why;
        if (f) std::fclose(f);
        return false;
    };
    if (f == nullptr) return fail("cannot open");
    char magic[4];
    uint32_t ver = 0, K = 0, N = 0, V = 0, names_bytes = 0, reserved = 0, reserved2 = 0;
    float beta = 0.0f, gate[3] = {0.0f, 0.0f, 0.0f};
    if (std::fread(magic, 1, 4, f) != 4 || std::memcmp(magic, "LFX1", 4) != 0) return fail("not a LFX1 file");
    if (std::fread(&ver, 4, 1, f) != 1 || std::fread(&K, 4, 1, f) != 1 || std::fread(&N, 4, 1, f) != 1 ||
        std::fread(&V, 4, 1, f) != 1 || std::fread(&beta, 4, 1, f) != 1 || std::fread(&names_bytes, 4, 1, f) != 1 ||
        std::fread(&reserved, 4, 1, f) != 1)
        return fail("short header");
    if (ver == 2 && (std::fread(gate, 4, 3, f) != 3 || std::fread(&reserved2, 4, 1, f) != 1)) return fail("short header");
    if ((ver != 1 && ver != 2) || K == 0 || K > (uint32_t) kLangfixMaxLang || N == 0 || V == 0 || names_bytes != K * 16 ||
        N > (1u << 20) || V > (1u << 24) || !std::isfinite(beta) || !std::isfinite(gate[0]) || !std::isfinite(gate[1]) ||
        !std::isfinite(gate[2]))
        return fail("bad header (version " + std::to_string(ver) + ", " + std::to_string(K) + " languages)");
    std::vector<char> names(names_bytes);
    LangfixTables t;
    t.D.resize((size_t) K * N);
    t.b.resize(K);
    t.A.resize((size_t) V * K);
    if (std::fread(names.data(), 1, names_bytes, f) != names_bytes || std::fread(t.D.data(), 4, t.D.size(), f) != t.D.size() ||
        std::fread(t.b.data(), 4, t.b.size(), f) != t.b.size() || std::fread(t.A.data(), 4, t.A.size(), f) != t.A.size())
        return fail("truncated tables");
    std::fclose(f);
    for (uint32_t k = 0; k < K; ++k) {
        const char* s = names.data() + 16 * k;
        t.names.emplace_back(s, (size_t) (std::find(s, s + 16, '\0') - s));
    }
    t.K = (int) K; t.N = (int) N; t.V = (int) V; t.version = (int) ver; t.beta = beta;
    if (gate[1] > gate[0]) { t.gate_t0 = gate[0]; t.gate_t1 = gate[1]; t.gate_rho = gate[2]; }
    out = std::move(t);
    return true;
}

/// The probe of one row: g * p into gp[0, K), and 1 - g for the plausible languages (0 for the rest) into q[0, K).
/// Returns the argmax language.
inline int langfix_probe_row(const LangfixTables& t, const float* h, float* gp, float* q) {
    std::vector<double> z((size_t) t.K);
    for (int k = 0; k < t.K; ++k) {
        double s = 0.0;
        for (int i = 0; i < t.N; ++i) s += (double) t.D[(size_t) k * t.N + i] * h[i];
        z[(size_t) k] = s + t.b[(size_t) k];
    }
    const int am = (int) (std::max_element(z.begin(), z.end()) - z.begin());
    const double m = z[(size_t) am];
    double sum = 0.0;
    for (double& v : z) { v = std::exp(v - m); sum += v; }
    const double top = 1.0 / sum;
    const double g = t.gated() ? std::min(std::max((top - t.gate_t0) / (t.gate_t1 - t.gate_t0), 0.0), 1.0) : 1.0;
    const double cut = std::min((double) t.gate_rho, top);
    for (int k = 0; k < t.K; ++k) {
        const double pk = z[(size_t) k] / sum;
        gp[k] = (float) (g * pk);
        q[k] = (g < 1.0 && pk >= cut) ? (float) (1.0 - g) : 0.0f;
    }
    return am;
}

/// The reference the CUDA kernels are checked against: T rows of h (n_embd apart) correct T rows of logits (ld apart)
/// in place; rows past the file's vocabulary are left as they are.
inline void langfix_reference(const LangfixTables& t, const float* h, float* logits, int T, int64_t ld) {
    std::vector<float> gp((size_t) t.K), q((size_t) t.K);
    const int64_t Vc = std::min<int64_t>(t.V, ld);
    for (int r = 0; r < T; ++r) {
        langfix_probe_row(t, h + (int64_t) r * t.N, gp.data(), q.data());
        const float w = *std::max_element(q.begin(), q.end());   // 1 - g (0 when sure, or without the gate)
        for (int64_t v = 0; v < Vc; ++v) {
            const float* a = t.A.data() + (size_t) v * t.K;
            double c = 0.0, amax = -INFINITY, mild = -INFINITY;
            for (int k = 0; k < t.K; ++k) {
                c += (double) a[k] * gp[(size_t) k];
                amax = std::max(amax, (double) a[k]);
                if (q[(size_t) k] > 0.0f) mild = std::max(mild, (double) a[k]);
            }
            if (w > 0.0f && amax >= 0.0) c += (double) w * mild;
            logits[(int64_t) r * ld + v] += (float) (t.beta * c);
        }
    }
}

/// MANTISSA_LANGFIX names a file (non-empty).  Read once.
bool langfix_requested();

/// The file MANTISSA_LANGFIX names, or "".
std::string langfix_path();

/// Load the file (once per process) and put its tables on the CURRENT device (once per device); checks its n_embd
/// against the head input's.  Call outside a stream capture.
bool langfix_prepare(int64_t n_embd, int64_t n_vocab, std::string& err);

/// The scratch langfix_apply needs for `max_rows` rows, in floats.
int64_t langfix_scratch_floats(int max_rows);

/// Correct T rows in place: row t's head input is h + t * n_embd and its logits logits + t * n_vocab.  `scratch`
/// holds langfix_scratch_floats(T) floats on the current device.  Two kernel launches on `stream` (capturable).
void langfix_apply(const float* h, float* logits, int T, int64_t n_embd, int64_t n_vocab, float* scratch, void* stream);

}  // namespace strata::kernels
