// tests/langfix_test.cpp - the language correction's file reader and host reference (include/strata/kernels/
// langfix.hpp): host code only, no GPU.  A synthetic LFX1 file (two languages, a tiny vocabulary) is written, read
// back and refused when it is cut short or is not one; the reference's numbers are checked by hand, with the gate on
// a sure row and on an unsure one.  With LANGFIX_FILE set, that real file's header is read too (the published v4:
// 30 languages, n_embd 2048, vocabulary 248320).
#include "strata/kernels/langfix.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using strata::kernels::LangfixTables;

static int g_bad = 0;
#define CHECK(c, ...)                                         \
    do {                                                      \
        if (!(c)) {                                           \
            ++g_bad;                                          \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
            std::fprintf(stderr, __VA_ARGS__);                \
            std::fprintf(stderr, "\n");                       \
        }                                                     \
    } while (0)

static bool near(double a, double b, double tol = 1e-5) { return std::fabs(a - b) <= tol * (1.0 + std::fabs(b)); }

// K = 2 languages ("it", "zh_hans"), N = 2, V = 3: D picks h[0] for it and h[1] for zh, b = 0.  A: token 0 neutral
// (0, 0), token 1 Han (-5 for it, 0 for zh), token 2 a script neither uses (-4, -3).
static void write_file(const std::string& path, int version, size_t cut = 0) {
    std::vector<unsigned char> out;
    auto put = [&](const void* p, size_t n) { out.insert(out.end(), (const unsigned char*) p, (const unsigned char*) p + n); };
    auto u32 = [&](uint32_t v) { put(&v, 4); };
    auto f32 = [&](float v) { put(&v, 4); };
    put("LFX1", 4);
    u32((uint32_t) version); u32(2); u32(2); u32(3); f32(1.0f); u32(32); u32(0);
    if (version == 2) { f32(0.9f); f32(0.99f); f32(0.1f); u32(0); }
    char names[32] = {0};
    std::snprintf(names, 16, "it");
    std::snprintf(names + 16, 16, "zh_hans");
    put(names, 32);
    for (float v : {1.0f, 0.0f, 0.0f, 1.0f}) f32(v);    // D
    for (float v : {0.0f, 0.0f}) f32(v);                // b
    for (float v : {0.0f, 0.0f, -5.0f, 0.0f, -4.0f, -3.0f}) f32(v);   // A
    if (cut) out.resize(out.size() - cut);
    std::FILE* f = std::fopen(path.c_str(), "wb");
    std::fwrite(out.data(), 1, out.size(), f);
    std::fclose(f);
}

int main() {
    const std::string dir = std::getenv("TMPDIR") ? std::getenv("TMPDIR") : "/tmp";
    const std::string path = dir + "/langfix_test.bin";
    std::string err;

    // ---- version 1: no gate, g = 1
    write_file(path, 1);
    LangfixTables t;
    CHECK(strata::kernels::langfix_read(path, t, err), "read v1: %s", err.c_str());
    CHECK(t.K == 2 && t.N == 2 && t.V == 3 && t.version == 1 && !t.gated(), "v1 header");
    CHECK(t.names.size() == 2 && t.names[0] == "it" && t.names[1] == "zh_hans", "v1 names");
    {
        // h = (4, 0): p = softmax(4, 0) -> p_it = 1 / (1 + e^-4)
        const float h[2] = {4.0f, 0.0f};
        float logits[3] = {1.0f, 2.0f, 3.0f};
        strata::kernels::langfix_reference(t, h, logits, 1, 3);
        const double pit = 1.0 / (1.0 + std::exp(-4.0)), pzh = 1.0 - pit;
        CHECK(near(logits[0], 1.0), "v1 neutral token moved: %f", logits[0]);
        CHECK(near(logits[1], 2.0 - 5.0 * pit), "v1 Han token: %f, want %f", logits[1], 2.0 - 5.0 * pit);
        CHECK(near(logits[2], 3.0 - 4.0 * pit - 3.0 * pzh), "v1 foreign script: %f", logits[2]);
    }

    // ---- version 2: the gate
    write_file(path, 2);
    CHECK(strata::kernels::langfix_read(path, t, err), "read v2: %s", err.c_str());
    CHECK(t.version == 2 && t.gated() && near(t.gate_t0, 0.9) && near(t.gate_t1, 0.99) && near(t.gate_rho, 0.1), "v2 gate");
    {
        // a sure row (max p > 0.99): g = 1, the plain A . p
        const float h[2] = {8.0f, 0.0f};
        float logits[3] = {0.0f, 0.0f, 0.0f};
        strata::kernels::langfix_reference(t, h, logits, 1, 3);
        const double pit = 1.0 / (1.0 + std::exp(-8.0));
        CHECK(near(logits[1], -5.0 * pit), "v2 sure row, Han token: %f", logits[1]);
    }
    {
        // an unsure row: p_it = 0.75 (h = (ln 3, 0)), g = 0 (below t0): both languages plausible (p >= 0.1), so
        // the Han token gets the mildest of their penalties (0: zh uses it) and the foreign script stays untouched by
        // the agreed term (no language has A >= 0 there: amax < 0) - only g * A . p, which is 0
        const float h[2] = {(float) std::log(3.0), 0.0f};
        float logits[3] = {0.0f, 0.0f, 0.0f};
        strata::kernels::langfix_reference(t, h, logits, 1, 3);
        CHECK(near(logits[1], 0.0, 1e-6), "v2 unsure row, Han token: %f, want 0", logits[1]);
        CHECK(near(logits[2], 0.0, 1e-6), "v2 unsure row, foreign script: %f, want 0", logits[2]);
        // halfway up the ramp: max p = 0.945, g = 0.5
        const double pit = 0.945, hz = std::log(pit / (1.0 - pit));
        const float h2[2] = {(float) hz, 0.0f};
        float l2[3] = {0.0f, 0.0f, 0.0f};
        strata::kernels::langfix_reference(t, h2, l2, 1, 3);
        // plausible: it (0.945) only - zh's 0.055 < min(0.1, 0.945); agreed for Han = A[1][it] = -5
        const double want = 0.5 * (-5.0 * pit) + 0.5 * (-5.0);
        CHECK(near(l2[1], want, 1e-4), "v2 half gate, Han token: %f, want %f", l2[1], want);
    }
    {
        // two rows, and a logits row wider than the file's vocabulary: the extra column is left as it is
        const float h[4] = {8.0f, 0.0f, 0.0f, 8.0f};
        float logits[8] = {0, 0, 0, 7, 0, 0, 0, 7};
        strata::kernels::langfix_reference(t, h, logits, 2, 4);
        CHECK(logits[3] == 7.0f && logits[7] == 7.0f, "a column past the vocabulary moved");
        CHECK(logits[1] < -4.9f && near(logits[5], 0.0, 1e-2), "row 0 Italian, row 1 Chinese: %f %f", logits[1], logits[5]);
    }

    // ---- refusals
    write_file(path, 2, 4);
    CHECK(!strata::kernels::langfix_read(path, t, err) && err.find("truncated") != std::string::npos, "cut file: %s",
          err.c_str());
    {
        std::FILE* f = std::fopen(path.c_str(), "wb");
        std::fputs("GGUF and more", f);
        std::fclose(f);
    }
    CHECK(!strata::kernels::langfix_read(path, t, err) && err.find("not a LFX1") != std::string::npos, "not LFX1: %s",
          err.c_str());
    CHECK(!strata::kernels::langfix_read(dir + "/no-such-langfix.bin", t, err), "a missing file read");
    std::remove(path.c_str());

    // ---- the published file, when given
    if (const char* real = std::getenv("LANGFIX_FILE")) {
        CHECK(strata::kernels::langfix_read(real, t, err), "%s: %s", real, err.c_str());
        CHECK(t.N == 2048 && t.V == 248320 && t.K <= strata::kernels::kLangfixMaxLang, "real file shape %d %d %d", t.K, t.N,
              t.V);
        bool it = false;
        for (const std::string& n : t.names) it = it || n == "it";
        CHECK(it, "the real file has no Italian");
        std::printf("langfix_test: %s: %d languages, version %d\n", real, t.K, t.version);
    }

    if (g_bad) {
        std::fprintf(stderr, "langfix_test: %d failure(s)\n", g_bad);
        return 1;
    }
    std::printf("langfix_test: ok\n");
    return 0;
}
