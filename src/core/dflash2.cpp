// src/core/dflash2.cpp - see include/strata/core/dflash2.hpp.
#include "strata/core/dflash2.hpp"

#include "strata/core/native_head.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/dflash2.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>

namespace strata::core {
namespace {

constexpr int GGML_Q8_0 = 8;
constexpr int GGML_Q4_0 = 2;
constexpr int kRows = 8;   // the engine's MMVQ takes 8 rows a call

// ---- a small JSON reader: enough for config.json and a safetensors header
struct J {
    enum T { Null, Bool, Num, Str, Arr, Obj } t = Null;
    bool b = false;
    double n = 0;
    std::string s;
    std::vector<J> a;
    std::vector<std::pair<std::string, J>> o;
    const J* get(const std::string& k) const {
        for (const auto& kv : o)
            if (kv.first == k) return &kv.second;
        return nullptr;
    }
};

struct JParse {
    const char* p;
    const char* e;
    bool ok = true;
    void ws() { while (p < e && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) ++p; }
    bool lit(const char* w) {
        const size_t n = std::strlen(w);
        if ((size_t) (e - p) >= n && std::memcmp(p, w, n) == 0) { p += n; return true; }
        return false;
    }
    std::string str() {
        std::string out;
        if (p >= e || *p != '"') { ok = false; return out; }
        ++p;
        while (p < e && *p != '"') {
            if (*p == '\\' && p + 1 < e) {
                ++p;
                switch (*p) {
                    case 'n': out += '\n'; break;
                    case 't': out += '\t'; break;
                    case 'u': out += '?'; p += std::min<ptrdiff_t>(4, e - p - 1); break;
                    default: out += *p;
                }
                ++p;
            } else {
                out += *p++;
            }
        }
        if (p >= e) { ok = false; return out; }
        ++p;
        return out;
    }
    J val(int depth = 0) {
        J v;
        ws();
        if (p >= e || depth > 64) { ok = false; return v; }
        if (*p == '{') {
            v.t = J::Obj;
            ++p;
            ws();
            if (p < e && *p == '}') { ++p; return v; }
            while (ok) {
                ws();
                std::string k = str();
                ws();
                if (p >= e || *p != ':') { ok = false; return v; }
                ++p;
                J x = val(depth + 1);
                v.o.emplace_back(std::move(k), std::move(x));
                ws();
                if (p < e && *p == ',') { ++p; continue; }
                if (p < e && *p == '}') { ++p; return v; }
                ok = false;
            }
            return v;
        }
        if (*p == '[') {
            v.t = J::Arr;
            ++p;
            ws();
            if (p < e && *p == ']') { ++p; return v; }
            while (ok) {
                v.a.push_back(val(depth + 1));
                ws();
                if (p < e && *p == ',') { ++p; continue; }
                if (p < e && *p == ']') { ++p; return v; }
                ok = false;
            }
            return v;
        }
        if (*p == '"') { v.t = J::Str; v.s = str(); return v; }
        if (lit("true")) { v.t = J::Bool; v.b = true; return v; }
        if (lit("false")) { v.t = J::Bool; return v; }
        if (lit("null")) return v;
        char* end = nullptr;
        v.n = std::strtod(p, &end);
        if (end == p) { ok = false; return v; }
        v.t = J::Num;
        p = end;
        return v;
    }
};

bool parse_json(const std::string& text, J& out) {
    JParse jp{text.data(), text.data() + text.size()};
    out = jp.val();
    return jp.ok;
}

bool read_text(const std::string& path, std::string& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    std::ostringstream ss;
    ss << f.rdbuf();
    out = ss.str();
    return true;
}

float bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// ggml's Q8_0: per 32 values an fp16 scale (amax / 127) and 32 int8 codes, 34 bytes
void quantize_q8_0(const uint16_t* bf, int64_t n, uint8_t* out) {
    for (int64_t b = 0; b < n / 32; ++b) {
        float v[32], amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            v[i] = bf16_to_f32(bf[b * 32 + i]);
            amax = std::max(amax, std::fabs(v[i]));
        }
        const float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
        uint8_t* blk = out + b * 34;
        const uint16_t dh = strata::kernels::f16_from_f32(d);
        std::memcpy(blk, &dh, 2);
        for (int i = 0; i < 32; ++i) blk[2 + i] = (uint8_t) (int8_t) std::lround(v[i] * id);
    }
}

// ggml's Q4_0 (quantize_row_q4_0_ref): per 32 values an fp16 scale d = max / -8, max the value of largest magnitude
// with its sign, and 16 bytes of 4-bit codes x / d + 8, value j in the low nibble of byte j and value j + 16 in the high
void quantize_q4_0(const uint16_t* bf, int64_t n, uint8_t* out) {
    for (int64_t b = 0; b < n / 32; ++b) {
        float v[32], amax = 0.0f, mx = 0.0f;
        for (int i = 0; i < 32; ++i) {
            v[i] = bf16_to_f32(bf[b * 32 + i]);
            if (std::fabs(v[i]) > amax) { amax = std::fabs(v[i]); mx = v[i]; }
        }
        const float d = mx / -8.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
        uint8_t* blk = out + b * 18;
        const uint16_t dh = strata::kernels::f16_from_f32(d);
        std::memcpy(blk, &dh, 2);
        for (int j = 0; j < 16; ++j) {
            const int q0 = std::min(15, (int) (v[j] * id + 8.5f));
            const int q1 = std::min(15, (int) (v[j + 16] * id + 8.5f));
            blk[2 + j] = (uint8_t) (q0 | (q1 << 4));
        }
    }
}

struct Tensor { std::vector<int64_t> shape; uint64_t off = 0, bytes = 0; };

}  // namespace

Dflash2Drafter::~Dflash2Drafter() {
    for (void* p : allocs_) cudaFree(p);
    if (host_codebooks_) cudaFreeHost(host_codebooks_);
    if (h_tok_) cudaFreeHost(h_tok_);
    if (h_ids_) cudaFreeHost(h_ids_);
    if (h_conf_) cudaFreeHost(h_conf_);
    for (int32_t* p : {h_ctx_, h_cols_, h_pos_})
        if (p) cudaFreeHost(p);
    if (graph_) cudaGraphExecDestroy(graph_);
    if (done_) cudaEventDestroy(done_);
}

void* Dflash2Drafter::dev(size_t bytes, bool& ok) {
    void* p = nullptr;
    if (!ok || cudaMalloc(&p, std::max<size_t>(bytes, 256)) != cudaSuccess) {
        ok = false;
        (void) cudaGetLastError();
        return nullptr;
    }
    allocs_.push_back(p);
    held_ += std::max<size_t>(bytes, 256);
    return p;
}

int Dflash2Drafter::tap_slot_for_input_of(int64_t l) const {
    if (!loaded_ || tap_output_) return -1;
    for (size_t k = 0; k < c_.targets.size(); ++k)
        if (c_.targets[k] + 1 == l) return (int) k;
    return -1;
}

bool Dflash2Drafter::load(const std::string& dir, const ModelGeometry& g, const NativeHead* head,
                          const std::string& draft_vocab, std::string& err) {
    // ---- config.json
    std::string text;
    J cfg;
    if (!read_text(dir + "/config.json", text) || !parse_json(text, cfg) || cfg.t != J::Obj) {
        err = "dflash2: cannot read " + dir + "/config.json";
        return false;
    }
    const J* dc = cfg.get("dflash_config");
    auto num = [&](const J* obj, const char* k, double dflt, bool need) -> double {
        const J* v = obj ? obj->get(k) : nullptr;
        if (v == nullptr || v->t != J::Num) {
            if (need) err = std::string("dflash2: config.json has no ") + k;
            return dflt;
        }
        return v->n;
    };
    c_.layers = (int) num(&cfg, "num_hidden_layers", 0, true);
    c_.hidden = (int) num(&cfg, "hidden_size", 0, true);
    c_.ff = (int) num(&cfg, "intermediate_size", 0, true);
    c_.n_head = (int) num(&cfg, "num_attention_heads", 0, true);
    c_.n_kv = (int) num(&cfg, "num_key_value_heads", 0, true);
    c_.head_dim = (int) num(&cfg, "head_dim", 128, false);
    c_.window = (int) num(&cfg, "sliding_window", 0, true);
    c_.vocab = (int64_t) num(&cfg, "vocab_size", 0, true);
    c_.eps = (float) num(&cfg, "rms_norm_eps", 1e-6, false);
    {
        double th = num(&cfg, "rope_theta", 0, false);
        if (th == 0) th = num(cfg.get("rope_parameters"), "rope_theta", 0, false);
        if (th == 0) th = num(cfg.get("rope_scaling"), "rope_theta", 0, false);
        c_.theta = (float) th;
    }
    if (const J* ic = cfg.get("is_causal")) c_.causal = ic->t == J::Bool && ic->b;
    c_.block = (int) num(dc, "block_size", num(&cfg, "block_size", 0, false), false);
    c_.mask_id = (int) num(dc, "mask_token_id", 0, true);
    c_.conv_group = (int) num(dc, "conv_group_size", 0, true);
    c_.rank = (int) num(dc, "selector_rank", 0, true);
    c_.top_k = (int) num(dc, "selector_top_k", 0, true);
    const int conv_k = (int) num(dc, "conv_kernel_size", 2, false);
    if (const J* t = dc ? dc->get("target_layer_ids") : nullptr; t && t->t == J::Arr)
        for (const J& x : t->a) c_.targets.push_back((int) x.n);
    if (!err.empty()) return false;
    n_embd_ = g.n_embd;
    if (c_.hidden != g.n_embd || c_.vocab != g.n_vocab || c_.head_dim != 128 || c_.block < 2 || c_.block > kRows ||
        c_.n_kv < 1 || c_.n_head % c_.n_kv != 0 || c_.conv_group < 1 || g.n_embd % c_.conv_group != 0 || conv_k != 2 ||
        c_.top_k < 1 || c_.top_k > 32 || c_.rank < 32 || c_.rank % 32 != 0 || c_.rank > 1024 || c_.window < 1 ||
        c_.targets.empty() || c_.theta <= 0.0f || c_.ff % 32 != 0) {
        err = "dflash2: a drafter shape the engine does not run (hidden " + std::to_string(c_.hidden) + ", vocab " +
              std::to_string(c_.vocab) + ", block " + std::to_string(c_.block) + ", head_dim " +
              std::to_string(c_.head_dim) + ", top_k " + std::to_string(c_.top_k) + ", rank " + std::to_string(c_.rank) +
              ")";
        return false;
    }
    for (int t : c_.targets)
        if (t < 0 || t + 1 >= g.n_layers) { err = "dflash2: a target layer outside the model"; return false; }
    // Which tensor of a target layer the checkpoint was trained on: RadixArk's Qwen4-35B-A3B drafter reads the next
    // layer's block input (after its hyper-connection mix and norm, as SGLang taps it); incoai's Qwen3.8-Flash-Next
    // drafter, and Strata's packs of it, the layer's completed output, the mean of the hc streams (Strata's
    // tap_plan.hpp, MIT).  Feeding one the other's tensor still drafts, only worse.
    if (tap_style_ < 0) {
        const bool radixark = c_.hidden == 2048 && c_.targets == std::vector<int>{19, 23, 27, 31, 35};
        tap_output_ = !radixark;
    } else {
        tap_output_ = tap_style_ == 1;
    }

    // ---- model.safetensors
    const std::string st = dir + "/model.safetensors";
    std::FILE* f = std::fopen(st.c_str(), "rb");
    if (f == nullptr) { err = "dflash2: cannot open " + st; return false; }
    std::unique_ptr<std::FILE, int (*)(std::FILE*)> fclose_on_exit(f, &std::fclose);
    uint64_t hlen = 0;
    if (std::fread(&hlen, 8, 1, f) != 1 || hlen == 0 || hlen > (64u << 20)) { err = "dflash2: bad safetensors header"; return false; }
    std::string htext((size_t) hlen, '\0');
    J hdr;
    if (std::fread(htext.data(), 1, (size_t) hlen, f) != hlen || !parse_json(htext, hdr) || hdr.t != J::Obj) {
        err = "dflash2: bad safetensors header";
        return false;
    }
    std::map<std::string, Tensor> tens;
    for (const auto& [name, t] : hdr.o) {
        if (name == "__metadata__") continue;
        const J* dt = t.get("dtype");
        const J* sh = t.get("shape");
        const J* off = t.get("data_offsets");
        if (!dt || dt->s != "BF16" || !sh || !off || off->a.size() != 2) {
            err = "dflash2: tensor " + name + " is not BF16";
            return false;
        }
        Tensor x;
        for (const J& d : sh->a) x.shape.push_back((int64_t) d.n);
        x.off = 8 + hlen + (uint64_t) off->a[0].n;
        x.bytes = (uint64_t) off->a[1].n - (uint64_t) off->a[0].n;
        tens[name] = x;
    }
    auto read = [&](const std::string& name, int64_t elems, std::vector<uint16_t>& out) -> bool {
        auto it = tens.find(name);
        if (it == tens.end() || it->second.bytes != (uint64_t) elems * 2) {
            err = "dflash2: tensor " + name + " is missing or has the wrong size";
            return false;
        }
        out.resize((size_t) elems);
#if defined(_WIN32)
        if (_fseeki64(f, (long long) it->second.off, SEEK_SET) != 0 ||
#else
        if (fseeko(f, (off_t) it->second.off, SEEK_SET) != 0 ||
#endif
            std::fread(out.data(), 2, (size_t) elems, f) != (size_t) elems) {
            err = "dflash2: cannot read tensor " + name;
            return false;
        }
        return true;
    };
    bool ok = true;
    std::vector<uint16_t> buf;
    std::vector<uint8_t> q8;
    auto mat = [&](const std::string& name, int64_t rows, int64_t K, bool as_bf16 = false) -> Mat {
        Mat m;
        if (!err.empty() || !read(name, rows * K, buf)) return m;
        if (as_bf16 || bf16_) {   // the checkpoint's BF16 as stored
            if (K % 2 != 0) { err = "dflash2: " + name + " has an odd row length"; return m; }
            void* d = dev((size_t) (rows * K * 2), ok);
            if (!ok || cudaMemcpy(d, buf.data(), (size_t) (rows * K * 2), cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "dflash2: the weights do not fit on the device";
                return m;
            }
            m.bf = (const uint16_t*) d;
            m.rows = rows;
            m.K = K;
            return m;
        }
        if (K % 32 != 0) { err = "dflash2: " + name + " is not a whole number of Q8_0 blocks"; return m; }
        q8.resize((size_t) (rows * K / 32 * (q4_ ? 18 : 34)));
        if (q4_) quantize_q4_0(buf.data(), rows * K, q8.data());
        else quantize_q8_0(buf.data(), rows * K, q8.data());
        m.q4 = q4_;
        void* d = dev(q8.size(), ok);
        if (!ok || cudaMemcpy(d, q8.data(), q8.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "dflash2: the weights do not fit on the device";
            return m;
        }
        m.w = (const uint8_t*) d;
        m.rows = rows;
        m.K = K;
        return m;
    };
    auto f32 = [&](const std::string& name, int64_t elems) -> float* {
        if (!err.empty() || !read(name, elems, buf)) return nullptr;
        std::vector<float> v((size_t) elems);
        for (int64_t i = 0; i < elems; ++i) v[(size_t) i] = bf16_to_f32(buf[(size_t) i]);
        float* d = (float*) dev((size_t) elems * 4, ok);
        if (!ok || cudaMemcpy(d, v.data(), (size_t) elems * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "dflash2: out of device memory";
            return nullptr;
        }
        return d;
    };
    const int64_t N = n_embd_, AQ = (int64_t) c_.n_head * c_.head_dim, KV = (int64_t) c_.n_kv * c_.head_dim;
    const int64_t NT = (int64_t) c_.targets.size(), groups = N / c_.conv_group;
    fc_ = mat("fc.weight", N, N * NT);
    hidden_norm_ = f32("hidden_norm.weight", N);
    norm_ = f32("norm.weight", N);
    sel_h_ = mat("candidate_selector.hidden_projection.weight", c_.rank, N, true);   // BF16 either way
    L_.resize((size_t) c_.layers);
    for (int l = 0; l < c_.layers && err.empty(); ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        Layer& D = L_[(size_t) l];
        D.q = mat(p + "self_attn.q_proj.weight", AQ, N);
        D.k = mat(p + "self_attn.k_proj.weight", KV, N);
        D.v = mat(p + "self_attn.v_proj.weight", KV, N);
        D.o = mat(p + "self_attn.o_proj.weight", N, AQ);
        D.gate = mat(p + "mlp.gate_proj.weight", c_.ff, N);
        D.up = mat(p + "mlp.up_proj.weight", c_.ff, N);
        D.down = mat(p + "mlp.down_proj.weight", N, c_.ff);
        D.conv_a = mat(p + "attention_conv.kernel_projection.weight", 4 * groups, N);
        D.conv_f = mat(p + "mlp_conv.kernel_projection.weight", 4 * groups, N);
        D.attn_norm = f32(p + "input_layernorm.weight", N);
        D.post_norm = f32(p + "post_attention_layernorm.weight", N);
        D.q_norm = f32(p + "self_attn.q_norm.weight", c_.head_dim);
        D.k_norm = f32(p + "self_attn.k_norm.weight", c_.head_dim);
        D.base_a = f32(p + "attention_conv.base_kernel", 4 * N);
        D.base_f = f32(p + "mlp_conv.base_kernel", 4 * N);
    }
    if (!err.empty()) return false;
    // the selector's codebooks: [vocab][rank] bf16 each, in mapped host memory (a draft reads a few rows of them)
    {
        const int64_t cb = c_.vocab * c_.rank;
        if (cudaHostAlloc(&host_codebooks_, (size_t) cb * 4, cudaHostAllocMapped) != cudaSuccess) {
            host_codebooks_ = nullptr;
            err = "dflash2: no pinned memory for the selector's codebooks";
            return false;
        }
        uint16_t* hc = (uint16_t*) host_codebooks_;
        if (!read("candidate_selector.predecessor_codebook", cb, buf)) return false;
        std::memcpy(hc, buf.data(), (size_t) cb * 2);
        if (!read("candidate_selector.successor_codebook", cb, buf)) return false;
        std::memcpy(hc + cb, buf.data(), (size_t) cb * 2);
        void* d = nullptr;
        if (cudaHostGetDevicePointer(&d, host_codebooks_, 0) != cudaSuccess) {
            err = "dflash2: the selector's codebooks cannot be mapped";
            return false;
        }
        pred_ = (const uint16_t*) d;
        succ_ = pred_ + cb;
    }
    buf.clear();
    buf.shrink_to_fit();
    q8.clear();
    q8.shrink_to_fit();

    // ---- the head
    if (head == nullptr || !head->loaded() || !strata::kernels::native_mmvq_supported(head->type())) {
        err = "dflash2: the target's head is not in a form the drafter reads (the native head is needed)";
        return false;
    }
    if (native_embed() == nullptr) { err = "dflash2: the target's embedding is not the native table"; return false; }
    head_ = head;
    n_cols_ = c_.vocab;
    if (!draft_vocab.empty()) {
        std::ifstream vf(draft_vocab, std::ios::binary);
        std::vector<int32_t> ids;
        if (vf) {
            vf.seekg(0, std::ios::end);
            const std::streamoff sz = vf.tellg();
            vf.seekg(0);
            if (sz >= 4 && sz % 4 == 0) {
                ids.resize((size_t) (sz / 4));
                vf.read((char*) ids.data(), sz);
                if (!vf) ids.clear();
            }
        }
        bool good = !ids.empty();
        for (int32_t t : ids) good = good && t >= 0 && t < c_.vocab;
        if (good) {
            // the list's rows, then kCtxRows context rows (the conversation's tokens the list lacks; unused until noted)
            const int64_t rb = (int64_t) head->row_bytes();
            n_base_ = (int64_t) ids.size();
            n_cols_ = n_base_ + kCtxRows;
            dvocab_ = (int32_t*) dev((size_t) n_cols_ * 4, ok);
            dhead_ = (uint8_t*) dev((size_t) (n_cols_ * rb), ok);
            cols_dev_ = (int32_t*) dev(4, ok);
            if (!ok || cudaHostAlloc((void**) &h_ctx_, kCtxRows * 4, cudaHostAllocDefault) != cudaSuccess ||
                cudaHostAlloc((void**) &h_cols_, 4, cudaHostAllocDefault) != cudaSuccess) {
                err = "dflash2: the draft head does not fit";
                return false;
            }
            cudaMemcpy(dvocab_, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice);
            cudaMemset(dvocab_ + n_base_, 0, kCtxRows * 4);
            cudaMemset(dhead_ + n_base_ * rb, 0, (size_t) (kCtxRows * rb));
            strata::kernels::gather_rows((const uint8_t*) head->weights(), rb, dvocab_, n_base_, dhead_, nullptr);
            *h_cols_ = (int32_t) n_base_;
            cudaMemcpy(cols_dev_, h_cols_, 4, cudaMemcpyHostToDevice);
            listed_.assign((size_t) c_.vocab, 0);
            for (int32_t t : ids) listed_[(size_t) t] = 1;
            ctx_tok_.assign(kCtxRows, -1);
            cudaDeviceSynchronize();
            std::fprintf(stderr, "mantissa dflash2: draft head over %lld listed tokens and %d context rows (%.1f MiB)\n",
                         (long long) n_base_, kCtxRows, (double) (n_cols_ * rb) / 1048576.0);
        } else {
            std::fprintf(stderr, "mantissa dflash2: %s unreadable: the draft head scores the whole vocabulary\n",
                         draft_vocab.c_str());
        }
    }

    // ---- rings and scratch
    cap_ = c_.window + 64;
    for (int l = 0; l < c_.layers; ++l) {
        ring_k_.push_back((uint16_t*) dev((size_t) (cap_ * KV * 2), ok));
        ring_v_.push_back((uint16_t*) dev((size_t) (cap_ * KV * 2), ok));
    }
    const int64_t widest = std::max<int64_t>({N * NT, AQ, (int64_t) c_.ff, N});
    taps_ = (float*) dev((size_t) kTapRows * NT * N * 4, ok);
    ctx_ = (float*) dev((size_t) kRows * N * 4, ok);
    ctxn_ = (float*) dev((size_t) kRows * N * 4, ok);
    kb_ = (float*) dev((size_t) kRows * KV * 4, ok);
    vb_ = (float*) dev((size_t) kRows * KV * 4, ok);
    xq_ = (uint8_t*) dev(strata::kernels::native_q8_1_bytes((int) widest, kRows), ok);
    x_ = (float*) dev((size_t) kRows * N * 4, ok);
    xn_ = (float*) dev((size_t) kRows * N * 4, ok);
    bh_ = (float*) dev((size_t) kRows * N * 4, ok);
    tmp_ = (float*) dev((size_t) kRows * N * 4, ok);
    dyn_ = (float*) dev((size_t) kRows * 4 * groups * 4, ok);
    q_ = (float*) dev((size_t) kRows * AQ * 4, ok);
    qo_ = (float*) dev((size_t) kRows * AQ * 4, ok);
    ao_ = (float*) dev((size_t) kRows * AQ * 4, ok);
    g_ = (float*) dev((size_t) kRows * c_.ff * 4, ok);
    u_ = (float*) dev((size_t) kRows * c_.ff * 4, ok);
    h_ = (float*) dev((size_t) kRows * c_.ff * 4, ok);
    selh_ = (float*) dev((size_t) kRows * c_.rank * 4, ok);
    att_ = (float*) dev((size_t) strata::kernels::dflash2::window_attn_scratch_floats(kRows, c_.n_head, c_.window) * 4, ok);
    logits_ = (float*) dev((size_t) kRows * n_cols_ * 4, ok);
    cand_ids_ = (int32_t*) dev((size_t) kRows * c_.top_k * 4, ok);
    cand_lp_ = (float*) dev((size_t) kRows * c_.top_k * 4, ok);
    tok_ = (int32_t*) dev(64 * 4, ok);
    pos_ = (int32_t*) dev(8, ok);   // the block's position, then the ring's first valid one
    ids_ = (int32_t*) dev(64 * 4, ok);
    conf_ = (float*) dev(64 * 4, ok);
    if (!ok || cudaHostAlloc((void**) &h_tok_, 64 * 4, cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**) &h_ids_, 64 * 4, cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**) &h_conf_, 64 * 4, cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**) &h_pos_, 8, cudaHostAllocDefault) != cudaSuccess) {
        err = "dflash2: out of device memory for its rings and scratch";
        return false;
    }
    cell_pos_.assign((size_t) cap_, -1);
    cell_tok_.assign((size_t) cap_, -1);
    h_pos_[0] = h_pos_[1] = 0;
    for (uint16_t* r : ring_k_) cudaMemset(r, 0, (size_t) (cap_ * KV * 2));
    for (uint16_t* r : ring_v_) cudaMemset(r, 0, (size_t) (cap_ * KV * 2));
    cudaMemset(taps_, 0, (size_t) kTapRows * NT * N * 4);
    // the block's input tokens: the anchor (set per draft), then the mask token
    std::vector<int32_t> tk((size_t) c_.block, c_.mask_id);
    std::copy(tk.begin(), tk.end(), h_tok_);
    cudaMemcpy(tok_, tk.data(), tk.size() * 4, cudaMemcpyHostToDevice);
    if (cudaDeviceSynchronize() != cudaSuccess) { err = "dflash2: load failed on the device"; return false; }
    std::string tl;
    for (int t : c_.targets) tl += (tl.empty() ? "" : ",") + std::to_string(t);
    std::fprintf(stderr,
                 "mantissa dflash2: %d layers, block %d, window %d, target layers %s (%s), %s attention, %.1f MiB on "
                 "the device (%s), selector codebooks %.0f MiB in pinned RAM\n",
                 c_.layers, c_.block, c_.window, tl.c_str(), tap_output_ ? "their output" : "the next layer's block input",
                 c_.causal ? "causal" : "bidirectional",
                 (double) held_ / 1048576.0, bf16_ ? "BF16" : q4_ ? "Q4_0" : "Q8_0", (double) c_.vocab * c_.rank * 4 / 1048576.0);
    if (const char* v = std::getenv("MANTISSA_DFLASH2_GRAPH")) graph_off_ = std::atoi(v) == 0;
    loaded_ = true;
    return true;
}

void Dflash2Drafter::note_one(int32_t t, cudaStream_t s) {
    if (dhead_ == nullptr || t < 0 || t >= c_.vocab || listed_[(size_t) t]) return;
    int slot;
    if (ctx_used_ < kCtxRows) {
        slot = ctx_used_++;
    } else {
        slot = ctx_next_;
        ctx_next_ = (ctx_next_ + 1) % kCtxRows;
        if (ctx_tok_[(size_t) slot] >= 0) listed_[(size_t) ctx_tok_[(size_t) slot]] = 0;
    }
    ctx_tok_[(size_t) slot] = t;
    listed_[(size_t) t] = 1;
    h_ctx_[slot] = t;
    const int64_t rb = (int64_t) head_->row_bytes(), row = n_base_ + slot;
    cudaMemcpyAsync(dvocab_ + row, h_ctx_ + slot, 4, cudaMemcpyHostToDevice, s);
    strata::kernels::gather_rows((const uint8_t*) head_->weights(), rb, dvocab_ + row, 1, dhead_ + row * rb, s);
}

void Dflash2Drafter::note(const int32_t* ids, int64_t n, cudaStream_t s) {
    if (dhead_ == nullptr || !loaded_) return;
    const int before = ctx_used_;
    for (int64_t i = 0; i < n; ++i) note_one(ids[i], s);
    if (ctx_used_ != before) {
        *h_cols_ = (int32_t) (n_base_ + ctx_used_);
        cudaMemcpyAsync(cols_dev_, h_cols_, 4, cudaMemcpyHostToDevice, s);
    }
}

void Dflash2Drafter::gemm(const Mat& m, const float* x, float* y, int T, cudaStream_t s) const {
    for (int r0 = 0; r0 < T; r0 += kRows) {
        const int n = std::min(kRows, T - r0);
        if (m.bf != nullptr) {
            strata::kernels::bf16_gemv_fp32_mmvf_multi(x + (size_t) r0 * m.K, m.K, m.bf, y + (size_t) r0 * m.rows, m.rows,
                                                       m.K, m.rows, n, s);
            continue;
        }
        strata::kernels::native_quantize_q8_1(x + (size_t) r0 * m.K, xq_, (int) m.K, n, s);
        strata::kernels::native_mmvq(m.q4 ? GGML_Q4_0 : GGML_Q8_0, m.w, xq_, y + (size_t) r0 * m.rows, (int) m.K, (int) m.rows, n, s);
    }
}

void Dflash2Drafter::restart(int64_t keep, const int32_t* toks) {
    if (!loaded_) return;
    // rows still waiting (the last request's catch-up failed) belong to a turn the ring no longer follows, and a
    // prompt's chunk rows may land over them: dropped, as drafts only ever lose context by it
    pend_n_ = 0;
    pend_tok_.clear();
    int64_t q = keep;
    while (q > 0 && keep - q < c_.window) {
        const size_t c = (size_t) ((q - 1) % cap_);
        if (cell_pos_[c] != q - 1 || toks == nullptr || cell_tok_[c] != toks[q - 1]) break;
        --q;
    }
    h_pos_[1] = (int32_t) q;
    for (int64_t c = 0; c < cap_; ++c)   // (cells past `keep` belong to a turn that is not this one's)
        if (cell_pos_[(size_t) c] >= keep) cell_pos_[(size_t) c] = -1;
}

bool Dflash2Drafter::defer(int n, int64_t pos, const int32_t* toks, cudaStream_t s, std::string& err) {
    if (n <= 0) return true;
    if (!loaded_ || n > kPendRow) { err = "dflash2: a deferred commit outside the drafter's rows"; return false; }
    // (not following on from the waiting rows, or no room left: those go in first)
    if (pend_n_ > 0 && (pend_pos_ + pend_n_ != pos || kPendRow + pend_n_ + n > kTapRows) && !catch_up(s, err))
        return false;
    if (pend_n_ == 0) {
        pend_pos_ = pos;
        pend_tok_.clear();
    }
    const int64_t K = tap_ld();
    if (cudaMemcpyAsync(taps_ + (size_t) (kPendRow + pend_n_) * K, taps_, (size_t) n * K * sizeof(float),
                        cudaMemcpyDeviceToDevice, s) != cudaSuccess) {
        err = "dflash2: a deferred commit's copy failed";
        return false;
    }
    for (int i = 0; i < n; ++i) pend_tok_.push_back(toks != nullptr ? toks[i] : -1);
    pend_n_ += n;
    return true;
}

bool Dflash2Drafter::catch_up(cudaStream_t s, std::string& err, int* done) {
    if (done) *done = 0;
    if (pend_n_ == 0) return true;
    // (rows past the window: a draft attends the last `window` positions only)
    const int skip = std::max(0, pend_n_ - c_.window), n = pend_n_ - skip;
    pend_n_ = 0;
    if (done) *done = n;
    return commit(kPendRow + skip, n, pend_pos_ + skip, pend_tok_.data() + skip, s, err);
}

void Dflash2Drafter::book(int n, int64_t pos, const int32_t* toks) {
    for (int i = 0; i < n; ++i) {
        const size_t c = (size_t) ((pos + i) % cap_);
        cell_pos_[c] = pos + i;
        cell_tok_[c] = toks != nullptr ? toks[i] : -1;
    }
}

void Dflash2Drafter::enqueue_commit(int row0, int n, int64_t pos, const int32_t* pos_dev, cudaStream_t s) {
    namespace k = strata::kernels;
    const int64_t N = n_embd_, K = tap_ld();
    for (int r0 = 0; r0 < n; r0 += kRows) {
        const int m = std::min(kRows, n - r0);
        gemm(fc_, taps_ + (size_t) (row0 + r0) * K, ctx_, m, s);
        k::native_qsa_rms_norm_weighted(ctx_, hidden_norm_, ctxn_, (int) N, m, c_.eps, s);
        for (int l = 0; l < c_.layers; ++l) {
            const Layer& D = L_[(size_t) l];
            gemm(D.k, ctxn_, kb_, m, s);
            gemm(D.v, ctxn_, vb_, m, s);
            k::dflash2::qk_prepare(nullptr, kb_, vb_, nullptr, D.k_norm, c_.eps, c_.theta, pos + r0, m, c_.n_head,
                                   c_.n_kv, nullptr, ring_k_[(size_t) l], ring_v_[(size_t) l], cap_, s, pos_dev);
        }
    }
}

bool Dflash2Drafter::commit(int row0, int n, int64_t pos, const int32_t* toks, cudaStream_t s, std::string& err) {
    if (n <= 0) return true;
    if (!loaded_ || row0 < 0 || row0 + n > kTapRows) { err = "dflash2: a commit outside the drafter's rows"; return false; }
    book(n, pos, toks);
    try {
        enqueue_commit(row0, n, pos, nullptr, s);
    } catch (const std::exception& e) {
        err = std::string("dflash2 commit: ") + e.what();
        return false;
    }
    if (cudaGetLastError() != cudaSuccess) { err = "dflash2: commit failed on the device"; return false; }
    return true;
}

bool Dflash2Drafter::record_commit(int n, const int32_t* pos_dev, cudaStream_t s, std::string& err) {
    if (n <= 0) return true;
    if (!loaded_ || n > kTapRows || pos_dev == nullptr) { err = "dflash2: a window commit outside the drafter's rows"; return false; }
    try {
        enqueue_commit(0, n, 0, pos_dev, s);
    } catch (const std::exception& e) {
        err = std::string("dflash2 window commit: ") + e.what();
        return false;
    }
    return true;
}

void Dflash2Drafter::forward(cudaStream_t s) {
    namespace k = strata::kernels;
    const int B = c_.block, D1 = B - 1;
    const int64_t N = n_embd_, groups = N / c_.conv_group;
    cudaMemcpyAsync(tok_, h_tok_, 4, cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(pos_, h_pos_, 8, cudaMemcpyHostToDevice, s);
    native_embed()->gather_dev(tok_, B, x_, s);
    mark(0, s);
    for (int l = 0; l < c_.layers; ++l) {
        const Layer& D = L_[(size_t) l];
        // attention, between the convolution's two halves
        k::native_qsa_rms_norm_weighted(x_, D.attn_norm, xn_, (int) N, B, c_.eps, s);
        gemm(D.conv_a, xn_, dyn_, B, s);
        k::dflash2::dyn_conv2(xn_, dyn_, 4 * groups, D.base_a, bh_, B, N, c_.conv_group, s);
        mark(1, s);
        gemm(D.q, bh_, q_, B, s);
        gemm(D.k, bh_, kb_, B, s);
        gemm(D.v, bh_, vb_, B, s);
        mark(2, s);
        k::dflash2::qk_prepare(q_, kb_, vb_, D.q_norm, D.k_norm, c_.eps, c_.theta, 0, B, c_.n_head, c_.n_kv, qo_,
                               ring_k_[(size_t) l], ring_v_[(size_t) l], cap_, s, pos_);
        mark(3, s);
        k::dflash2::window_attn(qo_, ring_k_[(size_t) l], ring_v_[(size_t) l], 0, B, c_.n_head, c_.n_kv, c_.window, cap_,
                                c_.causal, ao_, att_, s, pos_);
        mark(4, s);
        gemm(D.o, ao_, tmp_, B, s);
        k::dflash2::dyn_conv2(tmp_, dyn_ + 2 * groups, 4 * groups, D.base_a + 2 * N, bh_, B, N, c_.conv_group, s);
        k::add_inplace(x_, bh_, (int64_t) B * N, s);
        mark(5, s);
        // the MLP, likewise
        k::native_qsa_rms_norm_weighted(x_, D.post_norm, xn_, (int) N, B, c_.eps, s);
        gemm(D.conv_f, xn_, dyn_, B, s);
        k::dflash2::dyn_conv2(xn_, dyn_, 4 * groups, D.base_f, bh_, B, N, c_.conv_group, s);
        mark(6, s);
        gemm(D.gate, bh_, g_, B, s);
        gemm(D.up, bh_, u_, B, s);
        mark(7, s);
        k::dflash2::swiglu(g_, u_, h_, (int64_t) B * c_.ff, s);
        gemm(D.down, h_, tmp_, B, s);
        mark(8, s);
        k::dflash2::dyn_conv2(tmp_, dyn_ + 2 * groups, 4 * groups, D.base_f + 2 * N, bh_, B, N, c_.conv_group, s);
        k::add_inplace(x_, bh_, (int64_t) B * N, s);
        mark(9, s);
    }
    // rows 1 .. B - 1: the head's candidates, the selector's projection, one path through them
    k::native_qsa_rms_norm_weighted(x_ + N, norm_, xn_, (int) N, D1, c_.eps, s);
    k::native_quantize_q8_1(xn_, xq_, (int) N, D1, s);
    if (dhead_ != nullptr)
        k::native_mmvq(head_->type(), dhead_, xq_, logits_, (int) N, (int) n_cols_, D1, s);
    else
        k::native_mmvq(head_->type(), head_->weights(), xq_, logits_, (int) N, (int) n_cols_, D1, s);
    mark(10, s);
    k::dflash2::topk_logprobs(logits_, D1, (int) n_cols_, dvocab_, c_.top_k, cand_ids_, cand_lp_, s, cols_dev_);
    mark(11, s);
    gemm(sel_h_, xn_, selh_, D1, s);
    mark(12, s);
    k::dflash2::candidate_path(cand_ids_, cand_lp_, c_.top_k, selh_, pred_, succ_, c_.rank, tok_, D1, ids_, conf_, s);
    cudaMemcpyAsync(h_ids_, ids_, (size_t) D1 * 4, cudaMemcpyDeviceToHost, s);
    cudaMemcpyAsync(h_conf_, conf_, (size_t) D1 * 4, cudaMemcpyDeviceToHost, s);
    mark(13, s);
}

void Dflash2Drafter::mark(int stage, cudaStream_t s) {
    if (prof_ev_.empty() || prof_stage_.size() >= prof_ev_.size()) return;
    cudaEventRecord(prof_ev_[prof_stage_.size()], s);
    prof_stage_.push_back(stage);
}

void Dflash2Drafter::profile_stages(cudaStream_t s) {
    static const char* const kName[14] = {"start (embedding)", "attn norm + conv", "q k v", "qk prep (rope, cache)",
                                          "window attention", "o + conv + add", "mlp norm + conv", "gate + up",
                                          "swiglu + down", "conv + add", "head (norm, quantize, mmvq)", "top-k",
                                          "selector projection", "candidate path + copies"};
    constexpr int kRuns = 32;
    prof_ev_.resize(16 + 9 * (size_t) c_.layers);
    for (cudaEvent_t& e : prof_ev_) cudaEventCreate(&e);
    double ms[14] = {};
    double total = 0;
    for (int r = 0; r < kRuns; ++r) {
        prof_stage_.clear();
        mark(0, s);   // (the copies of tok and pos and the embedding land in stage 0)
        forward(s);
        cudaStreamSynchronize(s);
        for (size_t i = 1; i < prof_stage_.size(); ++i) {
            float t = 0.0f;
            cudaEventElapsedTime(&t, prof_ev_[i - 1], prof_ev_[i]);
            ms[prof_stage_[i]] += t;
            total += t;
        }
    }
    std::fprintf(stderr, "mantissa dflash2: block stages (eager, mean of %d, %d layers summed): %.3f ms in all\n", kRuns,
                 c_.layers, total / kRuns);
    for (int k = 0; k < 14; ++k)
        if (ms[k] > 0) std::fprintf(stderr, "  %-28s %.3f ms\n", kName[k], ms[k] / kRuns);
    for (cudaEvent_t& e : prof_ev_) cudaEventDestroy(e);
    prof_ev_.clear();
    prof_stage_.clear();
}

bool Dflash2Drafter::draft(int32_t anchor, int64_t pos, cudaStream_t s, std::string& err) {
    if (!loaded_) { err = "dflash2: not loaded"; return false; }
    const auto t0 = std::chrono::steady_clock::now();
    note_one(anchor, s);   // (the anchor's head row, when the list lacks it)
    if (dhead_ != nullptr && *h_cols_ != (int32_t) (n_base_ + ctx_used_)) {
        *h_cols_ = (int32_t) (n_base_ + ctx_used_);
        cudaMemcpyAsync(cols_dev_, h_cols_, 4, cudaMemcpyHostToDevice, s);
    }
    h_tok_[0] = anchor;
    h_pos_[0] = (int32_t) pos;
    for (int t = 0; t < c_.block; ++t) cell_pos_[(size_t) ((pos + t) % cap_)] = -1;   // (the block's own cells)
    if (!profiled_ && pos >= 64) {   // MANTISSA_DFLASH2_PROF=2: the stages once, with a context behind the block
        profiled_ = true;
        static const bool on = [] { const char* v = std::getenv("MANTISSA_DFLASH2_PROF"); return v != nullptr && std::atoi(v) >= 2; }();
        if (on) profile_stages(s);
    }
    try {
        if (graph_ == nullptr && !graph_off_) {   // captured once: the block reads its anchor and position on the device
            cudaGraph_t g = nullptr;
            bool ok = cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal) == cudaSuccess;
            if (ok) forward(s);
            ok = cudaStreamEndCapture(s, &g) == cudaSuccess && ok && g != nullptr &&
                 cudaGraphInstantiate(&graph_, g, 0) == cudaSuccess;
            if (g != nullptr) cudaGraphDestroy(g);
            if (!ok) {
                (void) cudaGetLastError();
                graph_ = nullptr;
                graph_off_ = true;
                std::fprintf(stderr, "mantissa dflash2: the draft could not be captured as a graph; drafting without one\n");
            }
        }
        if (graph_ != nullptr) {
            if (cudaGraphLaunch(graph_, s) != cudaSuccess) { err = "dflash2: the draft graph did not launch"; return false; }
        } else {
            forward(s);
        }
    } catch (const std::exception& e) {
        err = std::string("dflash2 draft: ") + e.what();
        return false;
    }
    if (done_ == nullptr && cudaEventCreateWithFlags(&done_, cudaEventDisableTiming) != cudaSuccess) done_ = nullptr;
    if (done_ != nullptr && cudaEventRecord(done_, s) != cudaSuccess) {
        cudaEventDestroy(done_);
        done_ = nullptr;
    }
    if (cudaGetLastError() != cudaSuccess) { err = "dflash2: draft failed on the device"; return false; }
    ms_draft += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    ++rounds;
    return true;
}

int Dflash2Drafter::take(cudaStream_t s, int32_t* ids, float* conf, int max_n) {
    // the block's own event: what was queued behind it (the verifier's commit) need not finish first
    if (done_ != nullptr) cudaEventSynchronize(done_);
    else cudaStreamSynchronize(s);
    const int n = std::min(drafts(), max_n);
    std::copy(h_ids_, h_ids_ + n, ids);
    std::copy(h_conf_, h_conf_ + n, conf);
    return n;
}

}  // namespace strata::core
