// tests/blocks/attn_blocks_test.cu - gqa_forward and mla_forward (src/blocks/attn_blocks.cu) against a CPU reference
// written the plain way, on small synthetic layers.
//
// Each case feeds a run of positions to the GPU block in passes of different lengths (1, several, more than the
// sliding window), so the cache's continuation and its ring are exercised, and compares every pass's output rows with
// the reference, which recomputes the whole history from scratch each time: Q, K, V per position, the norms, rope,
// K / V rounded to FP16 as the cache holds them, the causal (windowed) softmax with soft-cap and sinks, the output
// projection.  MLA's reference decompresses K and V per head from the latent row (k_nope = W_kb^T c, v = W_vb c) and
// attends in the full head space; the block attends in the latent space with W_kb absorbed - the two agree only if
// the absorption is right.
//
// Weights: F32, F16 and Q8_0 (the activations then go through Q8_1, so a looser bound).  Exit 1 on any failure.
#include "strata/blocks/attn_blocks.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using strata::core::AttnKind;
using strata::core::AttnSpec;
namespace sb = strata::blocks;

#define CK(x)                                                                                    \
    do {                                                                                         \
        cudaError_t e_ = (x);                                                                    \
        if (e_ != cudaSuccess) {                                                                 \
            std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); \
            std::exit(2);                                                                        \
        }                                                                                        \
    } while (0)

namespace {

std::mt19937 rng(1234);
int failures = 0;

std::vector<float> randv(size_t n, float a) {
    std::uniform_real_distribution<float> d(-a, a);
    std::vector<float> v(n);
    for (auto& x : v) x = d(rng);
    return v;
}

float h16(float x) { return __half2float(__float2half(x)); }

std::vector<void*> allocs;
void* dev(const void* p, size_t bytes) {
    void* d = nullptr;
    CK(cudaMalloc(&d, std::max<size_t>(bytes, 4)));
    if (p) CK(cudaMemcpy(d, p, bytes, cudaMemcpyHostToDevice));
    else CK(cudaMemset(d, 0, std::max<size_t>(bytes, 4)));
    allocs.push_back(d);
    return d;
}
void free_all() {
    for (void* p : allocs) cudaFree(p);
    allocs.clear();
}

/// A weight [n_out][n_in]: on the GPU in `type` (0 F32, 1 F16, 8 Q8_0), on the host as the values the GPU sees.
struct W {
    sb::Linear l;
    std::vector<float> h;
};

W make_w(int n_out, int n_in, int type, float a) {
    W w;
    w.h = randv((size_t) n_out * n_in, a);
    w.l.n_in = n_in;
    w.l.n_out = n_out;
    w.l.type = type;
    if (type == 0) {
        w.l.w = dev(w.h.data(), w.h.size() * 4);
    } else if (type == 1) {
        std::vector<__half> b(w.h.size());
        for (size_t i = 0; i < b.size(); ++i) { b[i] = __float2half(w.h[i]); w.h[i] = __half2float(b[i]); }
        w.l.w = dev(b.data(), b.size() * 2);
    } else {   // Q8_0: {half d; int8 qs[32]}
        std::vector<uint8_t> b(w.h.size() / 32 * 34);
        for (size_t blk = 0; blk < w.h.size() / 32; ++blk) {
            float* x = &w.h[blk * 32];
            float amax = 0;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[i]));
            const __half dh = __float2half(amax / 127.0f);
            const float d = __half2float(dh);
            std::memcpy(&b[blk * 34], &dh, 2);
            for (int i = 0; i < 32; ++i) {
                const int q = d > 0 ? (int) std::lround(x[i] / d) : 0;
                b[blk * 34 + 2 + i] = (uint8_t) (int8_t) std::clamp(q, -127, 127);
                x[i] = (float) (int8_t) b[blk * 34 + 2 + i] * d;
            }
        }
        w.l.w = dev(b.data(), b.size());
    }
    return w;
}

std::vector<double> matvec(const std::vector<float>& Wt, int n_out, int n_in, const std::vector<double>& x) {
    std::vector<double> y(n_out, 0.0);
    for (int o = 0; o < n_out; ++o) {
        double s = 0;
        for (int i = 0; i < n_in; ++i) s += (double) Wt[(size_t) o * n_in + i] * x[i];
        y[o] = s;
    }
    return y;
}

void rms(double* x, int n, const float* w, double eps) {
    double s = 0;
    for (int i = 0; i < n; ++i) s += x[i] * x[i];
    const double r = 1.0 / std::sqrt(s / n + eps);
    for (int i = 0; i < n; ++i) x[i] = x[i] * r * (w ? w[i] : 1.0);
}

void rope(double* x, int n_rot, int pos, double base, const float* f, bool neox) {
    const int half = n_rot / 2;
    for (int i = 0; i < half; ++i) {
        double inv = std::pow(base, -2.0 * i / n_rot);
        if (f) inv /= f[i];
        const double th = pos * inv, c = std::cos(th), s = std::sin(th);
        const int a = neox ? i : 2 * i, b = neox ? i + half : 2 * i + 1;
        const double x0 = x[a], x1 = x[b];
        x[a] = x0 * c - x1 * s;
        x[b] = x0 * s + x1 * c;
    }
}

bool compare(const char* name, int pass, int pos0, int T, const std::vector<float>& got, const std::vector<double>& ref,
             double tol) {
    double maxref = 0, maxerr = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        maxref = std::max(maxref, std::fabs(ref[i]));
        const double e = std::fabs(got[i] - ref[i]);
        maxerr = std::isnan(got[i]) ? INFINITY : std::max(maxerr, e);
    }
    const double rel = maxerr / std::max(maxref, 1e-30);
    const bool ok = rel < tol;
    std::printf("  %-34s pass %d (positions %2d-%2d): largest error %.2e of %.2e (%.1e)  %s\n", name, pass, pos0,
                pos0 + T - 1, maxerr, maxref, rel, ok ? "ok" : "FAILED");
    if (!ok) ++failures;
    return ok;
}

// --------------------------------------------------------------------------------------------------- GQA
struct GqaCase {
    const char* name;
    int n_embd, H, Hk, D, Dv, n_rot, window;
    bool neox, q_norm, k_norm, v_norm, v_is_k, sinks, factors;
    float scale, softcap;
    int type;
    double tol;
};

void run_gqa(const GqaCase& g, const std::vector<int>& passes, cudaStream_t st) {
    AttnSpec a;
    a.kind = g.window > 0 ? AttnKind::Sliding : AttnKind::Full;
    a.n_head = g.H;
    a.n_head_kv = g.Hk;
    a.head_k = g.D;
    a.head_v = g.v_is_k ? g.D : g.Dv;
    a.window = g.window;
    a.rope.n_rot = g.n_rot;
    a.rope.base = 10000.0;
    a.rope.freq_factors = g.factors;
    a.rope.neox = g.neox;
    a.q_norm = g.q_norm;
    a.k_norm = g.k_norm;
    a.v_norm = g.v_norm;
    a.v_is_k = g.v_is_k;
    a.sinks = g.sinks;
    a.scale = g.scale;
    const int E = g.n_embd, H = g.H, Hk = g.Hk, D = g.D, Dv = a.head_v;
    const float eps = 1e-6f;
    const float ws = 1.0f / std::sqrt((float) E);
    W wq = make_w(H * D, E, g.type, ws), wk = make_w(Hk * D, E, g.type, ws);
    W wv = make_w(Hk * Dv, E, g.type, ws), wo = make_w(E, H * Dv, g.type, 1.0f / std::sqrt((float) (H * Dv)));
    std::vector<float> an = randv(E, 0.5f), qn = randv(D, 0.5f), kn = randv(D, 0.5f), sk = randv(H, 2.0f);
    for (auto& x : an) x += 1.0f;
    for (auto& x : qn) x += 1.0f;
    for (auto& x : kn) x += 1.0f;
    std::vector<float> fac(std::max(1, g.n_rot / 2));
    for (size_t i = 0; i < fac.size(); ++i) fac[i] = 1.0f + (float) (i % 5);   // (Llama 3 / Gemma 4: >= 1)
    sb::GqaWeights w;
    w.q = wq.l; w.k = wk.l; w.v = wv.l; w.o = wo.l;
    w.attn_norm = (const float*) dev(an.data(), E * 4);
    w.q_norm = (const float*) dev(qn.data(), D * 4);
    w.k_norm = (const float*) dev(kn.data(), D * 4);
    w.sinks = (const float*) dev(sk.data(), H * 4);
    w.rope_freqs = (const float*) dev(fac.data(), fac.size() * 4);
    int total = 0, maxT = 0;
    for (int t : passes) { total += t; maxT = std::max(maxT, t); }
    sb::GqaCache c;
    // a ring of window + T - 1, or (a window longer than the context, the engine's --max-context under it) no ring
    c.slots = g.window > 0 && g.window + maxT - 1 < total ? g.window + maxT - 1 : total;
    c.k = dev(nullptr, (size_t) c.slots * Hk * D * 2);
    c.v = dev(nullptr, (size_t) c.slots * Hk * Dv * 2);
    void* scratch = dev(nullptr, sb::gqa_scratch_bytes(a, E, maxT));
    float* dx = (float*) dev(nullptr, (size_t) maxT * E * 4);
    float* dout = (float*) dev(nullptr, (size_t) maxT * E * 4);
    std::vector<float> X = randv((size_t) total * E, 1.5f);
    // the reference's per-position Q, K, V
    std::vector<std::vector<double>> Q(total), K(total), V(total);
    for (int p = 0; p < total; ++p) {
        std::vector<double> h(X.begin() + (size_t) p * E, X.begin() + (size_t) (p + 1) * E);
        rms(h.data(), E, an.data(), eps);
        Q[p] = matvec(wq.h, H * D, E, h);
        K[p] = matvec(wk.h, Hk * D, E, h);
        V[p] = g.v_is_k ? K[p] : matvec(wv.h, Hk * Dv, E, h);
        for (int hh = 0; hh < H; ++hh) {
            if (g.q_norm) rms(&Q[p][hh * D], D, qn.data(), eps);
            if (g.n_rot) rope(&Q[p][hh * D], g.n_rot, p, 10000.0, g.factors ? fac.data() : nullptr, g.neox);
        }
        for (int hh = 0; hh < Hk; ++hh) {
            if (g.k_norm) rms(&K[p][hh * D], D, kn.data(), eps);
            if (g.v_norm) rms(&V[p][hh * Dv], Dv, nullptr, eps);
            if (g.n_rot) rope(&K[p][hh * D], g.n_rot, p, 10000.0, g.factors ? fac.data() : nullptr, g.neox);
        }
        for (auto& x : K[p]) x = h16((float) x);
        for (auto& x : V[p]) x = h16((float) x);
    }
    const double scale = g.scale > 0 ? g.scale : 1.0 / std::sqrt((double) D);
    int pos0 = 0;
    for (size_t pi = 0; pi < passes.size(); ++pi) {
        const int T = passes[pi];
        CK(cudaMemcpy(dx, X.data() + (size_t) pos0 * E, (size_t) T * E * 4, cudaMemcpyHostToDevice));
        if (!sb::gqa_forward(a, E, eps, g.softcap, w, c, dx, dout, T, pos0, scratch, st)) { ++failures; break; }
        CK(cudaStreamSynchronize(st));
        std::vector<float> got((size_t) T * E);
        CK(cudaMemcpy(got.data(), dout, got.size() * 4, cudaMemcpyDeviceToHost));
        std::vector<double> ref((size_t) T * E);
        for (int t = 0; t < T; ++t) {
            const int pos = pos0 + t, lo = g.window > 0 ? std::max(0, pos - g.window + 1) : 0;
            std::vector<double> att((size_t) H * Dv, 0.0);
            for (int hh = 0; hh < H; ++hh) {
                const int kh = hh / (H / Hk);
                std::vector<double> sc;
                double m = g.sinks ? sk[hh] : -INFINITY;
                for (int p = lo; p <= pos; ++p) {
                    double s = 0;
                    for (int i = 0; i < D; ++i) s += Q[pos][hh * D + i] * K[p][kh * D + i];
                    s *= scale;
                    if (g.softcap > 0) s = g.softcap * std::tanh(s / g.softcap);
                    sc.push_back(s);
                    m = std::max(m, s);
                }
                double L = g.sinks ? std::exp(sk[hh] - m) : 0.0;
                for (double& s : sc) { s = std::exp(s - m); L += s; }
                for (int p = lo; p <= pos; ++p)
                    for (int j = 0; j < Dv; ++j) att[hh * Dv + j] += sc[p - lo] / L * V[p][kh * Dv + j];
            }
            std::vector<double> o = matvec(wo.h, E, H * Dv, att);
            std::copy(o.begin(), o.end(), ref.begin() + (size_t) t * E);
        }
        compare(g.name, (int) pi, pos0, T, got, ref, g.tol);
        pos0 += T;
    }
    free_all();
}

// --------------------------------------------------------------------------------------------------- MLA
struct MlaCase {
    const char* name;
    int n_embd, H, R, rope, nope, Dv, q_rank;
    bool neox;
    int type, kb_type;
    double tol;
};

void run_mla(const MlaCase& g, const std::vector<int>& passes, cudaStream_t st) {
    AttnSpec a;
    a.kind = AttnKind::Mla;
    a.n_head = g.H;
    a.n_head_kv = g.H;
    a.head_k = g.nope + g.rope;
    a.head_v = g.Dv;
    a.head_rope = g.rope;
    a.kv_lora_rank = g.R;
    a.q_lora_rank = g.q_rank;
    a.rope.n_rot = g.rope;
    a.rope.base = 10000.0;
    a.rope.neox = g.neox;
    const int E = g.n_embd, H = g.H, R = g.R, Dk = a.head_k, Dv = g.Dv, nope = g.nope, rp = g.rope;
    const float eps = 1e-6f;
    sb::MlaWeights w;
    W wqa, wqb, wq;
    if (g.q_rank > 0) {
        wqa = make_w(g.q_rank, E, g.type, 1.0f / std::sqrt((float) E));
        wqb = make_w(H * Dk, g.q_rank, g.type, 1.0f / std::sqrt((float) g.q_rank));
        w.q_a = wqa.l;
        w.q_b = wqb.l;
    } else {
        wq = make_w(H * Dk, E, g.type, 1.0f / std::sqrt((float) E));
        w.q = wq.l;
    }
    W wkva = make_w(R + rp, E, g.type, 1.0f / std::sqrt((float) E));
    W wo = make_w(E, H * Dv, g.type, 1.0f / std::sqrt((float) (H * Dv)));
    w.kv_a = wkva.l;
    w.o = wo.l;
    std::vector<float> an = randv(E, 0.5f), qan = randv(std::max(1, g.q_rank), 0.5f), kvn = randv(R, 0.5f);
    for (auto& x : an) x += 1.0f;
    for (auto& x : qan) x += 1.0f;
    for (auto& x : kvn) x += 1.0f;
    w.attn_norm = (const float*) dev(an.data(), E * 4);
    w.q_a_norm = (const float*) dev(qan.data(), qan.size() * 4);
    w.kv_a_norm = (const float*) dev(kvn.data(), R * 4);
    // W_kb [H][R][nope], W_vb [H][Dv][R]
    std::vector<float> kb = randv((size_t) H * R * nope, 1.0f / std::sqrt((float) R));
    std::vector<float> vb = randv((size_t) H * Dv * R, 1.0f / std::sqrt((float) R));
    if (g.kb_type == 1) {
        std::vector<__half> kh(kb.size()), vh(vb.size());
        for (size_t i = 0; i < kb.size(); ++i) { kh[i] = __float2half(kb[i]); kb[i] = __half2float(kh[i]); }
        for (size_t i = 0; i < vb.size(); ++i) { vh[i] = __float2half(vb[i]); vb[i] = __half2float(vh[i]); }
        w.k_b = dev(kh.data(), kh.size() * 2);
        w.v_b = dev(vh.data(), vh.size() * 2);
    } else if (g.kb_type == 8) {   // a GGUF's Q8_0, packed: the reference has the values its blocks hold
        const auto packed = [](std::vector<float>& v) {
            std::vector<uint8_t> file(v.size() / 32 * 34), out(sb::head_q8_bytes(v.size()));
            for (size_t b = 0; b < v.size() / 32; ++b) {
                float top = 0.0f;
                for (int i = 0; i < 32; ++i) top = std::max(top, std::fabs(v[32 * b + i]));
                const __half d = __float2half(top / 127.0f);
                std::memcpy(&file[34 * b], &d, 2);
                for (int i = 0; i < 32; ++i) {
                    const int8_t q = (int8_t) std::lround(std::clamp(v[32 * b + i] / __half2float(d), -127.0f, 127.0f));
                    file[34 * b + 2 + i] = (uint8_t) q;
                    v[32 * b + i] = q * __half2float(d);
                }
            }
            sb::head_q8_pack(file.data(), v.size(), out.data());
            return dev(out.data(), out.size());
        };
        w.k_b = packed(kb);
        w.v_b = packed(vb);
    } else {
        w.k_b = dev(kb.data(), kb.size() * 4);
        w.v_b = dev(vb.data(), vb.size() * 4);
    }
    w.kb_type = w.vb_type = g.kb_type;
    int total = 0, maxT = 0;
    for (int t : passes) { total += t; maxT = std::max(maxT, t); }
    sb::MlaCache c;
    c.slots = total;
    c.latent = dev(nullptr, (size_t) total * R * 2);
    c.k_rope = dev(nullptr, (size_t) total * rp * 2);
    void* scratch = dev(nullptr, sb::mla_scratch_bytes(a, E, maxT));
    float* dx = (float*) dev(nullptr, (size_t) maxT * E * 4);
    float* dout = (float*) dev(nullptr, (size_t) maxT * E * 4);
    std::vector<float> X = randv((size_t) total * E, 1.5f);
    // the reference: per position the full query, and K / V decompressed per head
    std::vector<std::vector<double>> Q(total), K(total), V(total);
    for (int p = 0; p < total; ++p) {
        std::vector<double> h(X.begin() + (size_t) p * E, X.begin() + (size_t) (p + 1) * E);
        rms(h.data(), E, an.data(), eps);
        if (g.q_rank > 0) {
            std::vector<double> qa = matvec(wqa.h, g.q_rank, E, h);
            rms(qa.data(), g.q_rank, qan.data(), eps);
            Q[p] = matvec(wqb.h, H * Dk, g.q_rank, qa);
        } else {
            Q[p] = matvec(wq.h, H * Dk, E, h);
        }
        for (int hh = 0; hh < H; ++hh) rope(&Q[p][hh * Dk + nope], rp, p, 10000.0, nullptr, g.neox);
        std::vector<double> kva = matvec(wkva.h, R + rp, E, h);
        rms(kva.data(), R, kvn.data(), eps);
        rope(&kva[R], rp, p, 10000.0, nullptr, g.neox);
        for (auto& x : kva) x = h16((float) x);   // (the cache's FP16)
        K[p].assign((size_t) H * Dk, 0.0);
        V[p].assign((size_t) H * Dv, 0.0);
        for (int hh = 0; hh < H; ++hh) {
            for (int i = 0; i < nope; ++i) {
                double s = 0;
                for (int r = 0; r < R; ++r) s += (double) kb[((size_t) hh * R + r) * nope + i] * kva[r];
                K[p][hh * Dk + i] = s;
            }
            for (int i = 0; i < rp; ++i) K[p][hh * Dk + nope + i] = kva[R + i];
            for (int j = 0; j < Dv; ++j) {
                double s = 0;
                for (int r = 0; r < R; ++r) s += (double) vb[((size_t) hh * Dv + j) * R + r] * kva[r];
                V[p][hh * Dv + j] = s;
            }
        }
    }
    const double scale = 1.0 / std::sqrt((double) Dk);
    int pos0 = 0;
    for (size_t pi = 0; pi < passes.size(); ++pi) {
        const int T = passes[pi];
        CK(cudaMemcpy(dx, X.data() + (size_t) pos0 * E, (size_t) T * E * 4, cudaMemcpyHostToDevice));
        if (!sb::mla_forward(a, E, eps, w, c, dx, dout, T, pos0, scratch, st)) { ++failures; break; }
        CK(cudaStreamSynchronize(st));
        std::vector<float> got((size_t) T * E);
        CK(cudaMemcpy(got.data(), dout, got.size() * 4, cudaMemcpyDeviceToHost));
        std::vector<double> ref((size_t) T * E);
        for (int t = 0; t < T; ++t) {
            const int pos = pos0 + t;
            std::vector<double> att((size_t) H * Dv, 0.0);
            for (int hh = 0; hh < H; ++hh) {
                std::vector<double> sc;
                double m = -INFINITY;
                for (int p = 0; p <= pos; ++p) {
                    double s = 0;
                    for (int i = 0; i < Dk; ++i) s += Q[pos][hh * Dk + i] * K[p][hh * Dk + i];
                    sc.push_back(s * scale);
                    m = std::max(m, sc.back());
                }
                double L = 0;
                for (double& s : sc) { s = std::exp(s - m); L += s; }
                for (int p = 0; p <= pos; ++p)
                    for (int j = 0; j < Dv; ++j) att[hh * Dv + j] += sc[p] / L * V[p][hh * Dv + j];
            }
            std::vector<double> o = matvec(wo.h, E, H * Dv, att);
            std::copy(o.begin(), o.end(), ref.begin() + (size_t) t * E);
        }
        compare(g.name, (int) pi, pos0, T, got, ref, g.tol);
        pos0 += T;
    }
    free_all();
}

}  // namespace

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("attn_blocks_test: no CUDA device, skipped\n");
        return 77;
    }
    cudaStream_t st;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    // passes: one token, a few, one past the window, more than 8 (the quantized projection's column chunks)
    const std::vector<int> passes = {5, 1, 1, 7, 3, 12, 1, 2, 9, 1};
    std::printf("GQA (window 8 where sliding):\n");
    //            name                                 E    H  Hk  D   Dv rot win neox qn  kn  vn  v=k sink fac scale cap type tol
    run_gqa({"Gemma 4 sliding, F16",                  128, 4, 2,  64, 64, 64, 8, true, true, true, true, false, false, false, 1.0f, 0.0f, 1, 2e-3}, passes, st);
    run_gqa({"Gemma 4 full (V = K, factors), F32",    128, 4, 1, 128, 128, 128, 0, true, true, true, true, true, false, true, 1.0f, 0.0f, 0, 2e-3}, passes, st);
    run_gqa({"Qwen3 / Llama (partial, interleaved)",  256, 8, 2,  32, 32, 16, 0, false, true, true, false, false, false, false, 0.0f, 0.0f, 0, 2e-3}, passes, st);
    run_gqa({"gpt-oss-like (sinks, sliding), F16",    128, 4, 4,  64, 64, 64, 8, true, false, false, false, false, true, false, 0.0f, 0.0f, 1, 2e-3}, passes, st);
    run_gqa({"sliding, window 64 over 42 (no ring)", 128, 4, 2,  64, 64, 64, 64, true, true, true, true, false, false, false, 1.0f, 0.0f, 1, 2e-3}, passes, st);
    run_gqa({"MHA with a soft-cap of 5",              128, 2, 2,  64, 64, 64, 0, true, false, false, false, false, false, false, 0.0f, 5.0f, 0, 2e-3}, passes, st);
    run_gqa({"GQA, Q8_0 weights (Q8_1 inputs)",       256, 8, 2,  64, 64, 64, 8, true, true, true, false, false, false, false, 0.0f, 0.0f, 8, 4e-2}, passes, st);
    std::printf("MLA:\n");
    //            name                                 E    H   R  rope nope Dv qrank neox type kb tol
    run_mla({"DeepSeek-like (q rank, interleaved)",   128, 4, 64, 16, 32, 32, 48, false, 0, 0, 2e-3}, passes, st);
    run_mla({"one q projection, F16 W_kb / W_vb",     128, 4, 128, 32, 64, 64, 0, true, 1, 1, 2e-3}, passes, st);
    run_mla({"DeepSeek shape (512 + 64), Q8_0",       256, 2, 512, 64, 128, 128, 96, false, 8, 1, 4e-2}, passes, st);
    run_mla({"DeepSeek shape, W_kb / W_vb in Q8_0",   256, 2, 512, 64, 128, 128, 96, false, 1, 8, 2e-3}, passes, st);
    run_mla({"GLM-4.7-Flash shape, the same",         256, 2, 512, 64, 192, 256, 96, true, 1, 8, 2e-3}, passes, st);
    std::printf(failures ? "attn_blocks_test: %d FAILED\n" : "attn_blocks_test: all passed\n", failures);
    return failures ? 1 : 0;
}
