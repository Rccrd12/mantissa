// misure/cache_sim.cpp - which experts the card should hold: MANTISSA_EXPERT_TRACE's file (generate.cpp's ExpertTrace) replayed with
// other rules than the engine's (expert_tier.hpp), the misses each would have had and the best any rule could do.
//   cache_sim <trace> [copies a round=48] [us a missed expert=40] [us a copy=6] [breve]
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <map>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

struct Window { std::vector<int32_t> tokens, ids; int T = 0, kept = 1; };   // ids: [layer][T][k]
struct Answer { std::vector<uint8_t> res; std::vector<float> seed; std::vector<Window> w; };
int NL = 0, NE = 0, K = 0, N = 0;

bool load(const char* path, std::vector<Answer>& out) {
    std::FILE* f = std::fopen(path, "rb");
    if (f == nullptr) return false;
    int32_t tag;
    const auto i32 = [&](int32_t& v) { return std::fread(&v, 4, 1, f) == 1; };
    while (i32(tag)) {
        int32_t a = 0, b = 0;
        if (tag == 1) {
            int32_t k;
            if (!i32(a) || !i32(b) || !i32(k)) break;
            NL = a; NE = b; K = k; N = a * b;
            Answer x;
            x.res.resize((size_t) N);
            x.seed.resize((size_t) N);
            if (std::fread(x.res.data(), 1, (size_t) N, f) != (size_t) N || std::fread(x.seed.data(), 4, (size_t) N, f) != (size_t) N) break;
            out.push_back(std::move(x));
        } else if (tag == 2) {
            if (!i32(a) || a < 1 || a > 64) break;
            Window w;
            w.T = a;
            w.tokens.resize((size_t) a);
            if (std::fread(w.tokens.data(), 4, (size_t) a, f) != (size_t) a) break;
            if (out.empty()) continue;
            w.ids.assign((size_t) (NL * a * K), -1);
            out.back().w.push_back(std::move(w));
        } else if (tag == 3) {
            if (!i32(a) || !i32(b) || b < 1 || b > 64) break;
            std::vector<int32_t> ids((size_t) (b * (K ? K : 8)));
            if (std::fread(ids.data(), 4, ids.size(), f) != ids.size()) break;
            // (a prompt's windows come before their answer, or with no record 2 of their own: left out)
            if (!out.empty() && !out.back().w.empty() && out.back().w.back().T == b && a >= 0 && a < NL)
                std::copy(ids.begin(), ids.end(), out.back().w.back().ids.begin() + a * b * K);
        } else if (tag == 4) {
            if (!i32(a)) break;
            if (!out.empty() && !out.back().w.empty()) out.back().w.back().kept = a;
        } else { std::fprintf(stderr, "record %d?\n", tag); break; }
    }
    std::fclose(f);
    for (Answer& a : out)   // (a window cut short)
        while (!a.w.empty() && a.w.back().ids.back() < 0) a.w.pop_back();
    out.erase(std::remove_if(out.begin(), out.end(), [](const Answer& a) { return a.w.size() < 64; }), out.end());   // (the warm-up too)
    return !out.empty();
}

/// the window's experts, each once with its rows: (index, rows)
void experts(const Window& w, std::vector<std::pair<int32_t, int32_t>>& out, std::vector<int32_t>& mark, bool accepted = false) {
    out.clear();
    const int rows = accepted ? std::min(w.T, w.kept) : w.T;
    for (int l = 0; l < NL; ++l) {
        const size_t from = out.size();
        for (int i = 0; i < rows * K; ++i) {
            const int32_t e = l * NE + w.ids[(size_t) (l * w.T * K + i)];
            if (mark[(size_t) e] == 0) out.push_back({e, 0});
            ++mark[(size_t) e];
        }
        for (size_t j = from; j < out.size(); ++j) { out[j].second = mark[(size_t) out[j].first]; mark[(size_t) out[j].first] = 0; }
    }
}

struct Rule {
    std::string name;
    float fade = 0.97f, min_count = 2.0f, min_gain = 1.5f;
    float slow = 0.0f, share = 0.0f;   // a second, slower count and its weight
    int cap = 99;                      // a window's rows of an expert count this much at most
    float seed = 1.0f;                 // the prompt's counts
    bool accepted = false;             // only the tokens kept
    float even = 0.0f;                 // a layer's counts times (its misses lately / the mean layer's) to this power
    int most = 48, first = 96;
};
struct Result { double miss = 0, copies = 0, windows = 0, wait = 0; };   // wait: us the card stands still for the processor (layer_wait)

/// What a layer with `miss` experts for the processor and `hit` for the card makes the card wait, us: the two work side by side, so the
/// first missing expert is nearly hidden and the ones after it are not.  Measured alone on the laptop on 27 December (Gyro): 1 | 2 | 3 experts
/// 46 | 85 | 126 us with 8 workers, the card's 8 | 13 | 24 in 44 | 65 | 105 us with the weights held; 15 us for the bell and the answer's way back.
double layer_wait(int miss, int hit) {
    if (miss == 0) return 0;
    return std::max(0.0, 15 + 46 + 39.5 * (miss - 1) - (hit > 0 ? 15 + 3.8 * hit : 0));
}

void swaps(const std::vector<float>& s, std::vector<uint8_t>& res, float min_count, float min_gain, int most, Result& r) {
    static thread_local std::vector<std::pair<float, int32_t>> in, out;
    in.clear();
    out.clear();
    for (int i = 0; i < N; ++i) {
        if (res[(size_t) i]) out.emplace_back(s[(size_t) i], i);
        else if (s[(size_t) i] >= min_count) in.emplace_back(s[(size_t) i], i);
    }
    const size_t n = std::min({in.size(), out.size(), (size_t) most});
    std::partial_sort(in.begin(), in.begin() + (ptrdiff_t) n, in.end(), [](const auto& a, const auto& b) { return a.first != b.first ? a.first > b.first : a.second < b.second; });
    std::partial_sort(out.begin(), out.begin() + (ptrdiff_t) n, out.end());
    for (size_t k = 0; k < n && in[k].first >= out[k].first + min_gain; ++k) {
        res[(size_t) in[k].second] = 1;
        res[(size_t) out[k].second] = 0;
        r.copies += 1;
    }
}

Result run(const Answer& a, const Rule& u) {
    Result r;
    std::vector<uint8_t> res = a.res;
    std::vector<float> fast((size_t) N), slow((size_t) N), s((size_t) N);
    for (int i = 0; i < N; ++i) fast[(size_t) i] = slow[(size_t) i] = a.seed[(size_t) i] * u.seed;
    std::vector<int32_t> mark((size_t) N);
    std::vector<std::pair<int32_t, int32_t>> ex;
    std::vector<int> lm((size_t) NL), lh((size_t) NL);
    std::vector<float> late((size_t) NL, 0.5f);
    const float w2 = u.share > 0 ? u.share * (1 - u.slow) / (1 - u.fade) : 0;
    if (w2 > 0) for (float& c : slow) c *= (1 - u.fade) / (1 - u.slow);
    for (size_t w = 0; w < a.w.size(); ++w) {
        experts(a.w[w], ex, mark);
        std::fill(lm.begin(), lm.end(), 0);
        std::fill(lh.begin(), lh.end(), 0);
        for (const auto& [e, rows] : ex) {
            r.miss += !res[(size_t) e];
            ++(res[(size_t) e] ? lh : lm)[(size_t) (e / NE)];
        }
        for (int l = 0; l < NL; ++l) { r.wait += layer_wait(lm[(size_t) l], lh[(size_t) l]); late[(size_t) l] = 0.95f * late[(size_t) l] + 0.05f * (float) lm[(size_t) l]; }
        r.windows += 1;
        if (u.accepted) experts(a.w[w], ex, mark, true);
        for (const auto& [e, rows] : ex) {
            const float c = (float) std::min(rows, u.cap);
            fast[(size_t) e] += c;
            if (w2 > 0) slow[(size_t) e] += c;
        }
        if (w2 > 0) for (int i = 0; i < N; ++i) s[(size_t) i] = fast[(size_t) i] + w2 * slow[(size_t) i];
        if (u.even > 0) {
            float mean = 0;
            for (const float v : late) mean += v / (float) NL;
            for (int i = 0; i < N; ++i) s[(size_t) i] = (w2 > 0 ? s : fast)[(size_t) i] * std::pow((0.1f + late[(size_t) (i / NE)]) / (0.1f + mean), u.even);
        }
        swaps(w2 > 0 || u.even > 0 ? s : fast, res, u.min_count, u.min_gain, (int) w < 10 ? u.first : u.most, r);
        const float f = std::pow(u.fade, (float) a.w[w].kept);
        for (float& c : fast) c *= f;
        if (w2 > 0) { const float g = std::pow(u.slow, (float) a.w[w].kept); for (float& c : slow) c *= g; }
    }
    return r;
}

/// The next window each expert is used in, from each window: the best a rule that only copies experts it has seen can do (Belady), with `most` copies a round.
Result belady(const Answer& a, int most) {
    Result r;
    std::vector<uint8_t> res = a.res;
    std::vector<std::vector<int32_t>> uses((size_t) N);
    std::vector<int32_t> mark((size_t) N);
    std::vector<std::vector<std::pair<int32_t, int32_t>>> ex(a.w.size());
    for (size_t w = 0; w < a.w.size(); ++w) {
        experts(a.w[w], ex[w], mark);
        for (const auto& [e, rows] : ex[w]) uses[(size_t) e].push_back((int32_t) w);
    }
    std::vector<size_t> at((size_t) N);
    std::vector<uint8_t> seen((size_t) N);
    for (int i = 0; i < N; ++i) seen[(size_t) i] = a.seed[(size_t) i] > 0;
    std::vector<float> s((size_t) N);
    for (size_t w = 0; w < a.w.size(); ++w) {
        std::vector<int> lm((size_t) NL), lh((size_t) NL);
        for (const auto& [e, rows] : ex[w]) { r.miss += !res[(size_t) e]; ++(res[(size_t) e] ? lh : lm)[(size_t) (e / NE)]; seen[(size_t) e] = 1; }
        for (int l = 0; l < NL; ++l) r.wait += layer_wait(lm[(size_t) l], lh[(size_t) l]);
        r.windows += 1;
        for (int i = 0; i < N; ++i) {
            auto& u = uses[(size_t) i];
            while (at[(size_t) i] < u.size() && u[at[(size_t) i]] <= (int32_t) w) ++at[(size_t) i];
            const float next = at[(size_t) i] < u.size() ? 1.0f / (float) (u[at[(size_t) i]] - (int32_t) w) : 0.0f;
            s[(size_t) i] = res[(size_t) i] || seen[(size_t) i] ? next : -1.0f;
        }
        swaps(s, res, 1e-9f, 1e-9f, most, r);
    }
    return r;
}

/// A rule learned from the other answers: the chance an expert is used in the next `ahead` windows, from its counts at six speeds,
/// the prompt's and how often the other answers used it.  What counts alone can give at best, more or less.
struct Learned {
    static constexpr int F = 9;
    static constexpr float kFades[6] = {0.6f, 0.85f, 0.94f, 0.975f, 0.99f, 0.997f};
    double b[F] = {-3};
    struct Replay {
        const Answer& a;
        std::vector<float> c[6], prior;
        std::vector<int32_t> mark;
        std::vector<std::pair<int32_t, int32_t>> ex;
        Replay(const Answer& x, const std::vector<float>& p) : a(x), prior(p), mark((size_t) N) { for (auto& v : c) v.assign((size_t) N, 0.0f); }
        void see(size_t w) {
            experts(a.w[w], ex, mark);
            for (int f = 0; f < 6; ++f) {
                const float g = std::pow(kFades[f], (float) a.w[w].kept);
                for (float& v : c[f]) v *= g;
                for (const auto& [e, rows] : ex) c[f][(size_t) e] += (float) rows;
            }
        }
        void features(int i, float* x) const {
            x[0] = 1;
            for (int f = 0; f < 6; ++f) x[f + 1] = std::log1p(c[f][(size_t) i]);
            x[7] = std::log1p(a.seed[(size_t) i]);
            x[8] = prior[(size_t) i];
        }
    };
    float p(const float* x) const { double z = 0; for (int f = 0; f < F; ++f) z += b[f] * x[f]; return (float) (1 / (1 + std::exp(-z))); }
    static std::vector<float> prior(const std::vector<Answer>& all, size_t without) {
        std::vector<float> r((size_t) N);
        std::vector<int32_t> mark((size_t) N);
        std::vector<std::pair<int32_t, int32_t>> ex;
        double n = 0;
        for (size_t a = 0; a < all.size(); ++a)
            if (a != without) for (const Window& w : all[a].w) { experts(w, ex, mark); for (const auto& [e, rows] : ex) r[(size_t) e] += 1; n += 1; }
        for (float& v : r) v = std::log((v + 0.5f) / (float) (n + 1));
        return r;
    }
    void learn(const std::vector<Answer>& all, size_t without, int ahead) {
        double g2[F] = {};
        for (int pass = 0; pass < 2; ++pass)
            for (size_t k = 0; k < all.size(); ++k) {
                if (k == without) continue;
                const Answer& a = all[k];
                Replay r(a, prior(all, k));
                std::vector<int32_t> next((size_t) N, 0), mark((size_t) N);
                std::vector<std::vector<int32_t>> uses((size_t) N);
                std::vector<std::pair<int32_t, int32_t>> ex;
                for (size_t w = 0; w < a.w.size(); ++w) { experts(a.w[w], ex, mark); for (const auto& [e, rows] : ex) uses[(size_t) e].push_back((int32_t) w); }
                for (size_t w = 0; w + (size_t) ahead < a.w.size(); ++w) {
                    r.see(w);
                    for (int i = (int) (w * 7 % 5); i < N; i += 5) {   // (a fifth of them a window)
                        auto& u = uses[(size_t) i];
                        while (next[(size_t) i] < (int) u.size() && u[(size_t) next[(size_t) i]] <= (int32_t) w) ++next[(size_t) i];
                        const bool y = next[(size_t) i] < (int) u.size() && u[(size_t) next[(size_t) i]] <= (int32_t) w + ahead;
                        float x[F];
                        r.features(i, x);
                        const double d = p(x) - (y ? 1.0 : 0.0);
                        for (int f = 0; f < F; ++f) { const double g = d * x[f]; g2[f] += g * g; b[f] -= 0.3 * g / std::sqrt(g2[f] + 1e-6); }
                    }
                }
            }
    }
    Result test(const std::vector<Answer>& all, size_t k, float gain, int most) const {
        Result r;
        const Answer& a = all[k];
        Replay x(a, prior(all, k));
        std::vector<uint8_t> res = a.res;
        std::vector<float> s((size_t) N);
        for (size_t w = 0; w < a.w.size(); ++w) {
            x.see(w);
            for (const auto& [e, rows] : x.ex) r.miss += !res[(size_t) e];
            r.windows += 1;
            float v[F];
            for (int i = 0; i < N; ++i) { x.features(i, v); s[(size_t) i] = p(v); }
            swaps(s, res, 0.0f, gain, w < 10 ? 2 * most : most, r);
        }
        return r;
    }
};

/// Which misses the rule of today has: how long since the expert was last used in this answer, how much it counted.
void where(const std::vector<Answer>& all, const Rule& u) {
    const int edge[] = {1, 2, 4, 8, 16, 32, 64, 128, 256, 1 << 30};
    std::vector<double> by(12), uses(12);
    double total = 0, one = 0;
    for (const Answer& a : all) {
        std::vector<uint8_t> res = a.res;
        std::vector<float> c = a.seed;
        std::vector<int32_t> last((size_t) N, -1), mark((size_t) N);
        std::vector<std::pair<int32_t, int32_t>> ex;
        Result r;
        for (size_t w = 0; w < a.w.size(); ++w) {
            experts(a.w[w], ex, mark);
            for (const auto& [e, rows] : ex) {
                int b = 10;   // never in this answer: 10 among the prompt's, 11 not
                if (last[(size_t) e] >= 0) { b = 0; while ((int) w - last[(size_t) e] > edge[b]) ++b; }
                else if (a.seed[(size_t) e] <= 0) b = 11;
                uses[(size_t) b] += 1;
                if (!res[(size_t) e]) { by[(size_t) b] += 1; total += 1; one += rows == 1; }
                last[(size_t) e] = (int32_t) w;
                c[(size_t) e] += (float) rows;
            }
            swaps(c, res, u.min_count, u.min_gain, (int) w < 10 ? u.first : u.most, r);
            const float f = std::pow(u.fade, (float) a.w[w].kept);
            for (float& x : c) x *= f;
        }
    }
    std::printf("\nThe misses of today's rule, by the windows since the expert was last used in the answer (share of them; chance a use is a miss):\n");
    const char* name[] = {"1", "2", "3-4", "5-8", "9-16", "17-32", "33-64", "65-128", "129-256", "more", "prompt only", "never"};
    for (int b = 0; b < 12; ++b) std::printf("  %-12s %5.1f%%  %5.1f%%\n", name[b], 100 * by[(size_t) b] / std::max(total, 1.0), 100 * by[(size_t) b] / std::max(uses[(size_t) b], 1.0));
    std::printf("  one row only: %.0f%%\n", 100 * one / std::max(total, 1.0));
}

/// The experts a token picked the last time it was read, a window's tokens being known before it starts: how many of the misses they
/// say, and how many copies a miss that takes.  `across`: remembered from the answers before too.
void by_token(const std::vector<Answer>& all, const Rule& u, bool across, bool pair) {
    std::unordered_map<int64_t, std::vector<int32_t>> mem;
    double miss = 0, said = 0, asked = 0, windows = 0, known = 0, tokens = 0;
    double early[5] = {}, early_said[5] = {};
    for (const Answer& a : all) {
        if (!across) mem.clear();
        std::vector<uint8_t> res = a.res, want((size_t) N);
        std::vector<float> c = a.seed;
        std::vector<int32_t> mark((size_t) N);
        std::vector<std::pair<int32_t, int32_t>> ex;
        Result r;
        int32_t before = -1;
        for (size_t w = 0; w < a.w.size(); ++w) {
            const Window& x = a.w[w];
            std::fill(want.begin(), want.end(), 0);
            int32_t prev = before;
            const auto key = [&](int t) { const int64_t k = pair ? ((int64_t) prev + 1) << 32 | (uint32_t) x.tokens[(size_t) t] : x.tokens[(size_t) t]; prev = x.tokens[(size_t) t]; return k; };
            for (int t = 0; t < x.T; ++t) {
                const auto it = mem.find(key(t));
                tokens += 1;
                if (it == mem.end()) continue;
                known += 1;
                for (const int32_t e : it->second) if (!res[(size_t) e] && !want[(size_t) e]) { want[(size_t) e] = 1; asked += 1; }
            }
            experts(x, ex, mark);
            for (const auto& [e, rows] : ex) {
                if (!res[(size_t) e]) {
                    const int q = e / NE * 5 / NL;
                    miss += 1; said += want[(size_t) e];
                    early[q] += 1; early_said[q] += want[(size_t) e];
                }
                c[(size_t) e] += (float) rows;
            }
            windows += 1;
            prev = before;
            for (int t = 0; t < x.T; ++t) {
                std::vector<int32_t>& m = mem[key(t)];
                m.clear();
                for (int l = 0; l < NL; ++l)
                    for (int i = 0; i < K; ++i) m.push_back(l * NE + x.ids[(size_t) ((l * x.T + t) * K + i)]);
            }
            before = x.tokens[(size_t) std::min(x.kept, x.T) - 1];
            swaps(c, res, u.min_count, u.min_gain, (int) w < 10 ? u.first : u.most, r);
            const float f = std::pow(u.fade, (float) x.kept);
            for (float& y : c) y *= f;
        }
    }
    std::printf("  %-34s %5.1f%% of the tokens known, %5.1f%% of the misses said, %5.1f copies a window for %5.1f misses less (of %.1f); by fifth of the layers:",
                (std::string(pair ? "last time after the same token" : "last time of the token") + (across ? ", any answer" : "")).c_str(),
                100 * known / std::max(tokens, 1.0), 100 * said / std::max(miss, 1.0), asked / windows, said / windows, miss / windows);
    for (int q = 0; q < 5; ++q) std::printf(" %.0f%%", 100 * early_said[q] / std::max(early[q], 1.0));
    std::printf("\n");
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<Answer> all;
    if (argc < 2 || !load(argv[1], all)) { std::fprintf(stderr, "cache_sim <trace> [copies a round] [us a miss] [us a copy]\n"); return 1; }
    const int most = argc > 2 ? std::atoi(argv[2]) : 48;
    const double us_miss = argc > 3 ? std::atof(argv[3]) : 40, us_copy = argc > 4 ? std::atof(argv[4]) : 6;
    int slots = 0;
    for (const uint8_t r : all[0].res) slots += r;
    std::printf("%zu answers, %d layers of %d experts, %d a token, %d on the card; %d copies a round, %.0f us a miss, %.0f a copy\n", all.size(), NL, NE, K, slots, most, us_miss, us_copy);

    std::vector<Rule> rules;
    const auto add = [&](Rule r, const char* fmt, auto... v) { char b[96]; std::snprintf(b, sizeof b, fmt, v...); r.name = b; r.most = most; r.first = 2 * most; rules.push_back(r); };
    add(Rule{}, "today%s", "");
    { Rule r; r.first = 0; r.most = 0; r.name = "no copies"; rules.push_back(r); }
    for (const float f : {0.90f, 0.95f, 0.97f, 0.98f, 0.985f, 0.99f, 0.995f})
        for (const float g : {0.25f, 0.5f, 1.0f, 1.5f, 2.5f}) { Rule r; r.fade = f; r.min_gain = g; r.min_count = std::min(2.0f, g + 0.5f); add(r, "fade %.3f gain %.2f", f, g); }
    for (const int cap : {1, 2})
        for (const float f : {0.95f, 0.97f, 0.98f, 0.99f, 0.995f})
            for (const float g : {0.25f, 0.5f, 1.0f}) { Rule r; r.cap = cap; r.fade = f; r.min_gain = g; r.min_count = g + 0.25f; add(r, "cap %d fade %.3f gain %.2f", cap, f, g); }
    for (const float f : {0.90f, 0.95f, 0.97f})
        for (const float s : {0.99f, 0.995f, 0.998f})
            for (const float w : {0.25f, 0.5f, 1.0f, 2.0f, 4.0f})
                for (const int cap : {1, 99})
                    for (const float g : {0.5f, 1.0f}) { Rule r; r.fade = f; r.slow = s; r.share = w; r.cap = cap; r.min_gain = g; r.min_count = g + 0.25f; add(r, "%.2f + %.2f x %.3f cap %d gain %.1f", f, w, s, cap, g); }
    for (const float s : {0.0f, 0.3f, 3.0f}) { Rule r; r.seed = s; add(r, "today, prompt x %.1f", s); }
    for (const float f : {0.98f, 0.99f, 0.995f})
        for (const float g : {0.25f, 0.5f, 1.0f})
            for (const float e : {0.1f, 0.25f, 0.5f, 1.0f}) { Rule r; r.fade = f; r.min_gain = g; r.min_count = g + 0.25f; r.even = e; add(r, "even %.2f fade %.3f gain %.2f", e, f, g); }
    { Rule r; r.accepted = true; add(r, "today, only tokens kept%s", ""); }

    std::vector<std::vector<Result>> out(rules.size() + 2, std::vector<Result>(all.size()));
    std::atomic<size_t> next{0};
    std::vector<std::thread> th;
    for (unsigned t = 0; t < std::max(1u, std::thread::hardware_concurrency() / 2); ++t)
        th.emplace_back([&] {
            for (size_t j; (j = next.fetch_add(1)) < out.size() * all.size();) {
                const size_t u = j / all.size(), a = j % all.size();
                out[u][a] = u < rules.size() ? run(all[a], rules[u]) : belady(all[a], u == rules.size() ? most : 1 << 20);
            }
        });
    for (std::thread& t : th) t.join();

    // (the mean over the answers of the time a window waits: misses and copies)
    const auto cost = [&](const std::vector<Result>& r) { double c = 0; for (const Result& x : r) c += (x.miss * us_miss + x.copies * us_copy) / x.windows / 1000; return c / (double) r.size(); };
    const auto line = [&](const std::string& name, const std::vector<Result>& r) {
        std::printf("%-44s %6.2f ms |", name.c_str(), cost(r));
        for (const Result& x : r) std::printf(" %5.1f+%-4.1f", x.miss / x.windows, x.copies / x.windows);
        if (r[0].wait > 0) {
            std::printf(" | waits, ms:");
            for (const Result& x : r) std::printf(" %5.2f", x.wait / x.windows / 1000);
        }
        std::printf("\n");
    };
    std::printf("\nMisses + copies a window, by answer (windows:");
    for (const Answer& a : all) std::printf(" %zu", a.w.size());
    std::printf(")\n");
    line("the best possible, copies as today", out[rules.size()]);
    line("the best possible, any copies", out[rules.size() + 1]);
    line(rules[0].name, out[0]);
    line(rules[1].name, out[1]);
    std::vector<size_t> order;
    for (size_t u = 2; u < rules.size(); ++u) order.push_back(u);
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return cost(out[a]) < cost(out[b]); });
    for (size_t i = 0; i < order.size() && i < 25; ++i) line(rules[order[i]].name, out[order[i]]);
    std::printf("... by the waits (the copies beside the drafter, free):\n");
    const auto waits = [&](size_t u) { double c = 0; for (const Result& x : out[u]) c += x.wait / x.windows / 1000; return c; };
    std::vector<size_t> by_wait = order;
    std::sort(by_wait.begin(), by_wait.end(), [&](size_t a, size_t b) { return waits(a) < waits(b); });
    for (size_t i = 0; i < by_wait.size() && i < 20; ++i) line(rules[by_wait[i]].name, out[by_wait[i]]);
    std::printf("...\n");
    for (const size_t u : order) if (rules[u].name.rfind("today", 0) == 0 || rules[u].name.rfind("fade 0.97", 0) == 0) line(rules[u].name, out[u]);

    const bool brief = argc > 5;   // (any fifth word: without the learned rules)
    if (all.size() > 1 && !brief) {
        const int aheads[] = {1, 8, 32};
        const float gains[] = {0.005f, 0.01f, 0.02f, 0.05f, 0.1f};
        std::vector<Learned> model(3 * all.size());
        std::vector<std::vector<Result>> got(15, std::vector<Result>(all.size()));
        std::atomic<size_t> job{0};
        std::vector<std::thread> tt;
        for (unsigned t = 0; t < std::max(1u, std::thread::hardware_concurrency() / 2); ++t)
            tt.emplace_back([&] {
                for (size_t j; (j = job.fetch_add(1)) < model.size();) {
                    const size_t h = j / all.size(), a = j % all.size();
                    model[j].learn(all, a, aheads[h]);
                    for (size_t g = 0; g < 5; ++g) got[h * 5 + g][a] = model[j].test(all, a, gains[g], most);
                }
            });
        for (std::thread& t : tt) t.join();
        std::printf("\nLearned from the other answers:\n");
        for (size_t h = 0; h < 3; ++h) {
            for (size_t g = 0; g < 5; ++g) { char b[64]; std::snprintf(b, sizeof b, "next %d windows, gain %.3f", aheads[h], gains[g]); line(b, got[h * 5 + g]); }
            std::printf("  weights (the first answer's):");
            for (const double v : model[h * all.size()].b) std::printf(" %.2f", v);
            std::printf("   (1, counts fading by 0.6 0.85 0.94 0.975 0.99 0.997, the prompt's, the other answers')\n");
        }
    }

    // the same rules with more or fewer experts on the card: the slots an answer starts with, the highest of its first counts added or the lowest taken away
    std::printf("\nOther sizes of the cache (experts on the card at each answer's start:");
    for (const Answer& a : all) { int n = 0; for (const uint8_t r : a.res) n += r; std::printf(" %d", n); }
    std::printf(")\n");
    Rule better;
    better.fade = 0.99f; better.min_count = 0.75f; better.min_gain = 0.5f; better.most = most; better.first = 2 * most;
    for (const int more : {-1000, -750, -500, -250, 0, 100, 250, 500, 750, 1000, 1500, 2000}) {
        std::vector<Result> now(all.size()), next1(all.size()), best(all.size());
        for (size_t k = 0; k < all.size(); ++k) {
            Answer a = all[k];
            std::vector<std::pair<float, int32_t>> by;
            for (int i = 0; i < N; ++i) if ((a.res[(size_t) i] != 0) == (more < 0)) by.emplace_back(more < 0 ? a.seed[(size_t) i] : -a.seed[(size_t) i], i);
            std::sort(by.begin(), by.end());
            for (size_t i = 0; i < by.size() && i < (size_t) std::abs(more); ++i) a.res[(size_t) by[i].second] = more > 0;
            now[k] = run(a, rules[0]);
            next1[k] = run(a, better);
            best[k] = belady(a, most);
        }
        char b[64];
        std::snprintf(b, sizeof b, "%+d experts, today", more); line(b, now);
        std::snprintf(b, sizeof b, "%+d experts, fade 0.990 gain 0.50", more); line(b, next1);
        std::snprintf(b, sizeof b, "%+d experts, the best possible", more); line(b, best);
    }

    where(all, rules[0]);
    if (brief) return 0;
    std::printf("\nExperts asked before the window, from its tokens:\n");
    by_token(all, rules[0], false, false);
    by_token(all, rules[0], true, false);
    by_token(all, rules[0], false, true);
    by_token(all, rules[0], true, true);
    return 0;
}
