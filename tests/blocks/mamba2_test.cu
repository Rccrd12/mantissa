// tests/blocks/mamba2_test.cu - mamba2_forward (src/blocks/mamba2.cu) against a CPU reference written the plain way, on
// small synthetic layers.
//
// Each case feeds a context to the GPU block in passes of different lengths, some of which first take back the last
// tokens of the pass before (as a drafter's refused guesses do) and replace them with others.  The reference
// recomputes the whole context from scratch for every pass: the norm, the projection, the causal convolution, the
// state a value at a time, the gate, the norm in groups and the output projection.  So a state stored a token off, or
// a history row not moved, shows from the next pass on.
//
// Weights: F32, F16 and Q8_0 (the activations then go through Q8_1, so a looser bound).  Exit 1 on any failure.
#include "strata/blocks/mamba2.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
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

std::mt19937 rng(4321);
int failures = 0;

std::vector<float> randv(size_t n, float lo, float hi) {
    std::uniform_real_distribution<float> d(lo, hi);
    std::vector<float> v(n);
    for (auto& x : v) x = d(rng);
    return v;
}

std::vector<void*> allocs;
void* dev(const void* p, size_t bytes) {
    void* d = nullptr;
    CK(cudaMalloc(&d, bytes));
    if (p) CK(cudaMemcpy(d, p, bytes, cudaMemcpyHostToDevice));
    else CK(cudaMemset(d, 0, bytes));
    allocs.push_back(d);
    return d;
}
const float* dev(const std::vector<float>& v) { return (const float*) dev(v.data(), v.size() * 4); }
void free_all() {
    for (void* p : allocs) cudaFree(p);
    allocs.clear();
}

/// A projection [n_out][n_in]: on the GPU in `type` (0 F32, 1 F16, 8 Q8_0), on the host as the values the GPU sees.
struct Proj {
    sb::Linear l;
    std::vector<float> h;
};

Proj make_proj(int n_out, int n_in, int type) {
    Proj w;
    const float a = 1.0f / std::sqrt((float) n_in);
    w.h = randv((size_t) n_out * n_in, -a, a);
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
        for (size_t k = 0; k < w.h.size() / 32; ++k) {
            float* x = &w.h[k * 32];
            float amax = 0;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[i]));
            const __half dh = __float2half(amax / 127.0f);
            const float d = __half2float(dh);
            std::memcpy(&b[k * 34], &dh, 2);
            for (int i = 0; i < 32; ++i) {
                const int q = std::clamp((int) std::lround(x[i] / d), -127, 127);
                b[k * 34 + 2 + i] = (uint8_t) (int8_t) q;
                x[i] = (float) q * d;
            }
        }
        w.l.w = dev(b.data(), b.size());
    }
    return w;
}

std::vector<double> matvec(const Proj& w, const std::vector<double>& x) {
    std::vector<double> y((size_t) w.l.n_out, 0.0);
    for (int o = 0; o < w.l.n_out; ++o)
        for (int i = 0; i < w.l.n_in; ++i) y[o] += (double) w.h[(size_t) o * w.l.n_in + i] * x[i];
    return y;
}

void rms(double* x, int n, const float* w, double eps) {
    double s = 0;
    for (int i = 0; i < n; ++i) s += x[i] * x[i];
    const double r = 1.0 / std::sqrt(s / n + eps);
    for (int i = 0; i < n; ++i) x[i] *= r * w[i];
}

double silu(double v) { return v / (1.0 + std::exp(-v)); }

struct Case {
    const char* name;
    int n_embd, heads, head, state, groups, conv, type;
    bool on_device;              // the count of replayed tokens read on the device, as in a CUDA graph's pass
    double tol;
};

/// A pass: the context's last `back` tokens taken back, then T new ones.
struct Pass { int back, T; };

/// The layer's host weights and its output for a whole context, from scratch.
struct Reference {
    Proj in, out;
    std::vector<float> attn_norm, conv, conv_b, dt_b, a, d, norm;

    std::vector<std::vector<double>> run(const Case& g, float eps, const std::vector<std::vector<float>>& xs) const {
        const int inner = g.heads * g.head, gs = g.groups * g.state, mixed = inner + 2 * gs;
        std::vector<std::vector<double>> proj, ys;
        std::vector<double> st((size_t) inner * g.state, 0.0);
        for (size_t t = 0; t < xs.size(); ++t) {
            std::vector<double> h(xs[t].begin(), xs[t].end());
            rms(h.data(), g.n_embd, attn_norm.data(), eps);
            proj.push_back(matvec(in, h));          // z | x | B | C | dt
            std::vector<double> m((size_t) mixed), y((size_t) inner);
            for (int c = 0; c < mixed; ++c) {
                double v = conv_b[c];
                for (int k = 0; k < g.conv; ++k) {
                    const long p = (long) t - (g.conv - 1) + k;
                    if (p >= 0) v += (double) conv[(size_t) c * g.conv + k] * proj[(size_t) p][inner + c];
                }
                m[c] = silu(v);
            }
            for (int hh = 0; hh < g.heads; ++hh) {
                const double dt = std::log1p(std::exp(proj[t][inner + mixed + hh] + dt_b[hh]));
                const int grp = hh / (g.heads / g.groups);
                for (int j = hh * g.head; j < (hh + 1) * g.head; ++j) {
                    double sum = 0;
                    for (int i = 0; i < g.state; ++i) {
                        double& s = st[(size_t) j * g.state + i];
                        s = s * std::exp(dt * a[hh]) + m[inner + grp * g.state + i] * m[j] * dt;
                        sum += s * m[inner + gs + grp * g.state + i];
                    }
                    y[j] = (sum + d[hh] * m[j]) * silu(proj[t][j]);
                }
            }
            const int n = inner / g.groups;
            for (int k = 0; k < g.groups; ++k) rms(&y[(size_t) k * n], n, &norm[(size_t) k * n], eps);
            ys.push_back(matvec(out, y));
        }
        return ys;
    }
};

void run_case(const Case& g, const std::vector<Pass>& passes, cudaStream_t st) {
    AttnSpec a;
    a.kind = AttnKind::Mamba2;
    a.n_head = g.heads;
    a.d_inner = g.heads * g.head;
    a.d_state = g.state;
    a.d_conv = g.conv;
    a.n_group = g.groups;
    const int E = g.n_embd, mixed = a.d_inner + 2 * g.groups * g.state;
    const float eps = 1e-5f;
    Reference r;
    r.in = make_proj(a.d_inner + mixed + g.heads, E, g.type);
    r.out = make_proj(E, a.d_inner, g.type);
    r.attn_norm = randv(E, 0.5f, 1.5f);
    r.conv = randv((size_t) mixed * g.conv, -1.0f, 1.0f);
    r.conv_b = randv(mixed, -0.2f, 0.2f);
    r.dt_b = randv(g.heads, -4.0f, 1.0f);           // (steps from 0.02 to 1.3)
    r.a = randv(g.heads, -2.0f, -0.05f);            // (states that last from one token to hundreds)
    r.d = randv(g.heads, -1.0f, 1.0f);
    r.norm = randv(a.d_inner, 0.5f, 1.5f);
    sb::Mamba2Weights w;
    w.in = r.in.l;
    w.out = r.out.l;
    w.attn_norm = dev(r.attn_norm);
    w.conv = dev(r.conv);
    w.conv_b = dev(r.conv_b);
    w.dt_b = dev(r.dt_b);
    w.a = dev(r.a);
    w.d = dev(r.d);
    w.norm = dev(r.norm);
    int most = 0;
    for (const Pass& p : passes) most = std::max(most, p.T);
    sb::Mamba2State state;
    state.ssm = (float*) dev(nullptr, sb::mamba2_ssm_bytes(a));
    state.hist = (float*) dev(nullptr, sb::mamba2_hist_bytes(a));
    void* scratch = dev(nullptr, sb::mamba2_scratch_bytes(a, E, most));
    float* dx = (float*) dev(nullptr, (size_t) most * E * 4);
    float* dout = (float*) dev(nullptr, (size_t) most * E * 4);
    int* d_replay = (int*) dev(nullptr, 4);

    std::vector<std::vector<float>> xs;             // the context's rows
    int kept = 0;                                   // the tokens the state has not taken yet
    for (size_t pi = 0; pi < passes.size(); ++pi) {
        const Pass& p = passes[pi];
        const int replay = kept - p.back;
        xs.resize(xs.size() - (size_t) p.back);
        const size_t pos0 = xs.size();
        std::vector<float> flat;
        for (int t = 0; t < p.T; ++t) {
            xs.push_back(randv(E, -1.5f, 1.5f));
            flat.insert(flat.end(), xs.back().begin(), xs.back().end());
        }
        CK(cudaMemcpy(dx, flat.data(), flat.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_replay, &replay, 4, cudaMemcpyHostToDevice));
        if (!sb::mamba2_forward(a, E, eps, w, state, dx, dout, p.T, g.on_device ? 0 : replay, scratch, st,
                                g.on_device ? d_replay : nullptr)) {
            ++failures;
            break;
        }
        CK(cudaStreamSynchronize(st));
        kept = sb::mamba2_kept(replay, p.T);
        std::vector<float> got(flat.size());
        CK(cudaMemcpy(got.data(), dout, got.size() * 4, cudaMemcpyDeviceToHost));
        const auto ref = r.run(g, eps, xs);
        double largest = 0, err = 0;
        for (int t = 0; t < p.T; ++t)
            for (int i = 0; i < E; ++i) {
                const double want = ref[pos0 + (size_t) t][i], v = got[(size_t) t * E + i];
                largest = std::max(largest, std::fabs(want));
                err = std::isfinite(v) ? std::max(err, std::fabs(v - want)) : INFINITY;
            }
        const bool ok = err < g.tol * largest;
        std::printf("  %-34s pass %zu (%d back, positions %2zu-%2zu): largest error %.2e of %.2e  %s\n", g.name, pi, p.back,
                    pos0, xs.size() - 1, err, largest, ok ? "ok" : "FAILED");
        if (!ok) ++failures;
    }
    free_all();
}

}  // namespace

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("mamba2_test: no CUDA device, skipped\n");
        return 77;
    }
    cudaStream_t st;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    // a prompt, single tokens, then guesses refused one, some and all at a time, the most the history keeps among them,
    // and passes shorter than the convolution and longer than the history
    const std::vector<Pass> passes = {{0, 5},  {0, 1},  {1, 1}, {0, 9}, {3, 1},  {0, 2}, {2, 20},
                                      {16, 3}, {0, 1}, {4, 2}, {0, 1}, {0, 17}, {4, 1}, {13, 1}};
    //         name                             E   heads head state groups conv type device tol
    run_case({"Nemotron 3's shape, F32",         96, 8, 64, 128, 8, 4, 0, false, 1e-3}, passes, st);
    run_case({"two heads a group, F16",         128, 8, 16,  64, 4, 4, 1, false, 2e-3}, passes, st);
    run_case({"a head of 12, conv of 2",         64, 4, 12,  32, 1, 2, 0, false, 1e-3}, passes, st);
    run_case({"the replay read on the device",   64, 4, 32,  32, 2, 4, 0, true, 1e-3}, passes, st);
    run_case({"Q8_0 weights (Q8_1 inputs)",     256, 8, 32,  64, 8, 4, 8, false, 6e-2}, passes, st);
    std::printf(failures ? "mamba2_test: %d FAILED\n" : "mamba2_test: all passed\n", failures);
    return failures ? 1 : 0;
}
