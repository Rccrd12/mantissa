// tests/gyro_test.cpp - Gyro's formats on the CPU, against the worked examples of AgentionAI's specification (SPEC.md
// sections 10 and 8 of gitlab.com/agentionai-group/agention-gyro): the trellis blocks (src/kernels/cpu/tq_rows.hpp),
// the CPU lane's row products of them, and the rotation with its metadata (include/strata/artifact/hadamard.hpp).
#include "strata/moe/cpu_lane.hpp"
#include "../src/kernels/cpu/tq_rows.hpp"
#include "strata/artifact/dequant.hpp"
#include "strata/artifact/hadamard.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace g4cpu = strata::moe::cpu;

static int fails = 0, checks = 0;
static void check(bool ok, const char* what, double v = 0) {
    ++checks;
    if (!ok) ++fails;
    std::printf("%s %s (%.2e)\n", ok ? "ok  " : "FAIL", what, v);
}

// section 10.1: a TQK4 block, d = 1, and its 128 weights
static const uint8_t kTqk4[18] = {0x00, 0x3c, 0x07, 0x18, 0x29, 0x3a, 0x4b, 0x5c, 0x6d, 0x7e, 0x8f, 0xa0, 0xb1, 0xc2,
                                  0xd3, 0xe4, 0xf5, 0x06};
static const float kTqk4Weights[128] = {
    0.986816f,  0.455322f,  -0.211914f, 0.653809f,  -0.363281f, -0.655762f, 1.682617f,  0.349121f,
    -1.328125f, -1.093750f, 1.550781f,  0.284668f,  -0.833008f, -0.468506f, -0.644531f, 3.388672f,
    -0.148438f, -1.610352f, -0.192505f, 1.069336f,  0.129639f,  0.837402f,  2.464844f,  -1.177734f,
    -0.071106f, 0.053070f,  0.496826f,  0.335449f,  1.415039f,  -1.458008f, 2.027344f,  -2.001953f,
    -0.819824f, -0.303955f, 0.279785f,  0.704590f,  -0.999023f, -1.158203f, 0.496826f,  0.335449f,
    1.833984f,  1.565430f,  3.314453f,  1.412109f,  -0.385742f, -2.082031f, -0.431641f, -0.634277f,
    -1.070312f, -0.020416f, -1.464844f, -0.658203f, -0.682129f, -1.320312f, 3.314453f,  1.412109f,
    -0.704102f, 1.626953f,  0.290527f,  -1.017578f, 0.681152f,  -0.107117f, 2.207031f,  0.443115f,
    -0.064697f, -0.915039f, -0.574707f, -0.947754f, -1.401367f, -0.163696f, -3.265625f, -0.301270f,
    -0.219971f, -0.269775f, -0.038788f, -1.349609f, 1.355469f,  1.356445f,  -1.401367f, -0.163696f,
    0.908691f,  0.213745f,  -0.148438f, -1.610352f, 0.138916f,  0.248901f,  -0.645996f, 1.152344f,
    -0.567383f, 0.310791f,  0.065613f,  -1.361328f, 0.915527f,  -1.282227f, -1.073242f, 0.343506f,
    1.282227f,  -0.937988f, 1.164062f,  -0.139893f, 0.275635f,  2.220703f,  0.523926f,  0.680176f,
    0.055969f,  -0.081543f, 1.324219f,  -0.149170f, -2.154297f, -0.731934f, 2.232422f,  0.005775f,
    1.078125f,  -2.488281f, 0.814941f,  -0.323730f, 0.457275f,  0.086792f,  0.069519f,  -0.147217f,
    -1.035156f, -0.640625f, 1.830078f,  0.432617f,  1.384766f,  2.029297f,  0.327148f,  -1.681641f};
// section 10.2: a TQ2_T block, d = 0.5, and the weights of its steps 0, 1, 2, 30 and 31
static const uint8_t kTq2t[34] = {0x00, 0x38, 0x0b, 0x30, 0x55, 0x7a, 0x9f, 0xc4, 0xe9, 0x0e, 0x33, 0x58, 0x7d, 0xa2,
                                  0xc7, 0xec, 0x11, 0x36, 0x5b, 0x80, 0xa5, 0xca, 0xef, 0x14, 0x39, 0x5e, 0x83, 0xa8,
                                  0xcd, 0xf2, 0x17, 0x3c, 0x61, 0x86};
struct Step { int t; float w[4]; };
static const Step kTq2tSteps[] = {{0, {0.137817f, 1.110352f, -0.016190f, 0.334961f}},
                                  {1, {0.541016f, -0.452148f, -0.084961f, -0.065308f}},
                                  {2, {0.097473f, 0.123352f, -0.097412f, -0.225952f}},
                                  {30, {0.111755f, 1.028320f, 0.513184f, -0.323975f}},
                                  {31, {-0.215820f, -0.317139f, 1.118164f, -0.260742f}}};
// section 10.3: a TQP5 block, d = -2, and the weights of its steps 0, 1, 2, 62 and 63
static const uint8_t kTqp5[42] = {0x00, 0xc0, 0x03, 0x68, 0xcd, 0x32, 0x97, 0xfc, 0x61, 0xc6, 0x2b, 0x90, 0xf5, 0x5a,
                                  0xbf, 0x24, 0x89, 0xee, 0x53, 0xb8, 0x1d, 0x82, 0xe7, 0x4c, 0xb1, 0x16, 0x7b, 0xe0,
                                  0x45, 0xaa, 0x0f, 0x74, 0xd9, 0x3e, 0xa3, 0x08, 0x6d, 0xd2, 0x37, 0x9c, 0x01, 0x66};
struct Pair { int t; float w[2]; };
static const Pair kTqp5Steps[] = {{0, {0.792969f, -2.251953f}},
                                  {1, {2.339844f, 0.539062f}},
                                  {2, {-1.109375f, 2.826172f}},
                                  {62, {-0.012222f, -2.412109f}},
                                  {63, {2.078125f, -1.284180f}}};

// sections 3.2 and 3.3's definition, a bit at a time: the 16 stream bits from (S - 1 - t) K up, wrapping
static uint32_t state_by_bits(const uint8_t* qs, int K, int t, int S) {
    uint32_t s = 0;
    for (int b = 0; b < 15; ++b) {
        const int i = ((S - 1 - t) * K + b) % (S * K);
        s |= (uint32_t) (qs[i >> 3] >> (i & 7) & 1) << b;
    }
    return s;
}

struct Meta {   // a file's metadata, as GgufFile gives it
    std::map<std::string, strata::MetaValue> kv;
    const strata::MetaValue* get(const std::string& k) const {
        const auto it = kv.find(k);
        return it == kv.end() ? nullptr : &it->second;
    }
    bool get_full(const std::string& k, strata::MetaValue& v) const {
        const auto* p = get(k);
        if (p) v = *p;
        return p != nullptr;
    }
};
static strata::MetaValue num(int64_t n) {
    strata::MetaValue v;
    v.type = strata::MetaType::I32;
    v.u = (uint64_t) n;
    return v;
}
static strata::MetaValue str(const std::string& s) {
    strata::MetaValue v;
    v.type = strata::MetaType::STRING;
    v.s = s;
    return v;
}
static strata::MetaValue arr(std::vector<strata::MetaValue> items) {
    strata::MetaValue v;
    v.type = strata::MetaType::ARRAY;
    v.count = items.size();
    v.items = std::move(items);
    return v;
}
static bool refused(const Meta& m) {
    try {
        strata::read_hadamard(m);
    } catch (const std::exception&) {
        return true;
    }
    return false;
}

int main() {
    namespace tq = strata::kernels::cpu::tq;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    // the blocks: each weight within half a step of the int8 codebook of the specification's
    float w[128];
    double worst = 0;
    g4cpu::dequant_row(151, kTqk4, 128, w);
    for (int i = 0; i < 128; ++i) worst = std::fmax(worst, std::fabs(w[i] - kTqk4Weights[i]) / tq::kScale);
    check(worst < 0.51, "TQK4's example, in steps of the int8 codebook", worst);
    worst = 0;
    g4cpu::dequant_row(144, kTq2t, 128, w);
    for (const Step& s : kTq2tSteps)
        for (int j = 0; j < 4; ++j) worst = std::fmax(worst, std::fabs(w[4 * s.t + j] - s.w[j]) / (0.5 * tq::kScale));
    check(worst < 0.51, "TQ2_T's example, in steps of the int8 codebook", worst);
    worst = 0;
    g4cpu::dequant_row(147, kTqp5, 128, w);
    for (const Pair& s : kTqp5Steps)
        for (int j = 0; j < 2; ++j) worst = std::fmax(worst, std::fabs(w[2 * s.t + j] - s.w[j]) / (2 * tq::kScale));
    check(worst < 0.51, "TQP5's example, in steps of the int8 codebook", worst);
    for (int S : {32, 64}) {
        bool same = true;
        for (int K : {4, 5, 6, 7})
            for (int it = 0; it < 200; ++it) {
                uint8_t qs[56];
                for (auto& b : qs) b = (uint8_t) rng();
                for (int t = 0; t < S; ++t) same &= tq::state(qs, K, t, S) == state_by_bits(qs, K, t, S);
            }
        check(same, S == 32 ? "the states of TQK4 .. TQK7, bit by bit" : "the states of the pair types, bit by bit");
    }
    for (int type : {151, 150, 145, 146, 144, 147, 148, 149})
        check(strata::ggml_row_bytes(type, 256) == 2 * tq::block_bytes(type), strata::ggml_type_name(type), type);

    // the rotation: against the dense definition, (-1)^popcount(r & c) / sqrt(128)
    std::vector<float> s(256), x(256);
    for (auto& v : s) v = rng() & 1 ? 1.0f : -1.0f;
    for (auto& v : x) v = nd(rng);
    std::vector<float> y = x;
    strata::hadamard128(y.data(), s.data(), 256);
    worst = 0;
    for (int r = 0; r < 256; ++r) {
        double a = 0;
        for (int c = 0; c < 128; ++c) {
            int bits = (r % 128) & c, odd = 0;
            for (; bits; bits &= bits - 1) odd ^= 1;
            const int i = r / 128 * 128 + c;
            a += (odd ? -1.0 : 1.0) * s[i] * x[i];
        }
        worst = std::fmax(worst, std::fabs(a / std::sqrt(128.0) - y[r]));
    }
    check(worst < 1e-5, "the rotation against its definition", worst);

    Meta m;
    m.kv["prism.hadamard.version"] = num(1);
    m.kv["prism.hadamard.block_size"] = num(128);
    m.kv["prism.hadamard.transform"] = str("normalized-sylvester-walsh-hadamard");
    m.kv["prism.hadamard.axis"] = str("input-last-dimension");
    m.kv["prism.hadamard.sign_mode"] = str("explicit");
    m.kv["prism.hadamard.weight_names"] = arr({str("blk.3.ffn_up_exps.weight")});
    std::vector<strata::MetaValue> sv;
    for (float v : s) sv.push_back(num((int64_t) v));
    m.kv["prism.hadamard.sign_widths"] = arr({num(128), num(128)});
    m.kv["prism.hadamard.sign_values"] = arr(sv);
    check(refused(m), "a width given twice is refused");
    m.kv["prism.hadamard.sign_widths"] = arr({num(256)});
    const strata::Hadamard had = strata::read_hadamard(m);
    check(had.rotated("blk.3.ffn_up_exps.weight") && !had.rotated("blk.3.ffn_down_exps.weight"), "the rotated tensors");
    check(had.signs_for(256) == s, "the signs");
    check(!strata::read_hadamard(Meta{}).rotated("blk.3.ffn_up_exps.weight"), "a file without a rotation");
    Meta v2 = m;
    v2.kv["prism.hadamard.version"] = num(2);
    check(refused(v2), "a version this reader doesn't know is refused");

    // the lane's row products against the dequantized rows'
    if (!g4cpu::available()) {
        std::printf("no AVX2: the row products skipped\n");
        return fails ? 1 : 0;
    }
    for (const float* signs : {(const float*) s.data(), (const float*) nullptr}) {
        std::vector<float> a = x, b = x;
        strata::hadamard128(a.data(), signs, 256);
        g4cpu::rotate(b.data(), signs, 256);
        check(std::memcmp(a.data(), b.data(), 256 * 4) == 0, signs ? "the lane's rotation" : "  without signs");
    }
    for (int type : {151, 150, 145, 146, 144, 147, 148, 149})
        for (int n : {768, 4096, 1152}) {
            const int rn = 33;
            const size_t rb = strata::ggml_row_bytes(type, n), bb = tq::block_bytes(type);
            std::vector<uint8_t> W(rb * rn);
            for (auto& b : W) b = (uint8_t) rng();
            for (size_t b = 0; b < W.size(); b += bb) W[b + 1] = (uint8_t) ((W[b + 1] & 0x83) | 0x20);   // (d: +-2^-7 or so)
            std::vector<float> xv(n), a(rn), b(rn), part(rn);
            for (auto& v : xv) v = nd(rng);
            g4cpu::Q8 q;
            g4cpu::quantize(xv.data(), n, q);
            g4cpu::rows(type, W.data(), rb, 0, rn, q, a.data());
            g4cpu::rows_scalar(type, W.data(), rb, 0, rn, q, b.data());
            double off = 0, mag = 0;
            for (int r = 0; r < rn; ++r) {
                off += std::fabs((double) a[r] - b[r]);
                mag += std::fabs((double) b[r]);
            }
            check(off / mag < 0.02, strata::ggml_type_name(type), off / mag);
            g4cpu::rows(type, W.data(), rb, 5, 16, q, part.data());
            check(std::memcmp(part.data(), a.data() + 5, 11 * 4) == 0, "  rows 5 .. 15 alone");
            // one to five activations at once, the codebook read either way: each the bits it gets alone
            std::vector<g4cpu::Q8> qs(5);
            std::vector<std::vector<float>> alone(5, std::vector<float>(rn)), many(alone);
            std::vector<const g4cpu::Q8*> qp;
            std::vector<float*> mp;
            for (int k = 0; k < 5; ++k) {
                for (auto& v : xv) v = nd(rng);
                g4cpu::quantize(xv.data(), n, qs[k]);
                g4cpu::rows(type, W.data(), rb, 0, rn, qs[k], alone[k].data());
                qp.push_back(&qs[k]);
                mp.push_back(many[k].data());
            }
            for (int how : {1, 2}) {
                g4cpu::set_book_reads(how);
                bool same = true;
                for (int nx = 1; nx <= 5; ++nx) {
                    for (auto& m : many) std::fill(m.begin(), m.end(), 0.0f);
                    g4cpu::rows_multi(type, W.data(), rb, 0, rn, qp.data(), nx, mp.data());
                    for (int k = 0; k < nx; ++k) same &= std::memcmp(many[k].data(), alone[k].data(), rn * 4) == 0;
                }
                check(same, how == 1 ? "  one to five at once, by gathers" : "  one to five at once, by loads", n);
            }
            g4cpu::set_book_reads(0);
        }
    std::printf("%d of %d checks passed\n", checks - fails, checks);
    return fails ? 1 : 0;
}
