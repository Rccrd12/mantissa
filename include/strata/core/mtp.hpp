// include/strata/core/mtp.hpp - plan v0.3 P6: the MTP draft layer on the GPU.
//
// The model ships one multi-token-prediction layer (vLLM 0.30.0 `qwen4_exp` MTP; transcribed and validated in
// `tools/mtp_probe.py`, where it accepts 0.89 / 0.86 / 0.85 of greedy drafts at steps 1-3).  Cell i of its
// sequence pairs the main model's final multi-stream residual at position i with the token at position i+1, at
// rope position i (vLLM's convention); its output predicts the token at position i+2, and its own residual feeds
// the next draft step.
//
//   e = fc_embedding(rms(embed(tok)) * (1+w))           h = fc_hidden per stream(rms_10240(R) * (1+w))
//   R = h + e  ->  attention hyper-connection  ->  QSA attention (own K/V)  ->  MLP hyper-connection  ->
//   MoE (512 experts, top-10, shared expert)  ->  R += y * 2 sigmoid(inject / hc)  ->  final mixer  ->  head
//
// Runtime choices, each a trade of exactness for simplicity that only affects DRAFT quality, never the output
// (the verify window decides every emitted token):
//   * the large projections run as Q8_0 through the multi-column MMVQ (`tools/mtp_from_gguf.py` quantizes them);
//   * the attention is DENSE over every cell the layer has seen - identical to the model's sparse selection
//     below 2,051 cells - so speculative cells (draft steps, rejected window rows) never touch indexer state and
//     are simply overwritten when their positions are processed again;
//   * all 512 routed experts live in VRAM (708 MB) and run through the grouped hit kernels.
#pragma once

#include "strata/core/expert_cache.hpp"
#include "strata/core/layer.hpp"
#include "strata/core/session.hpp"
#include "strata/kernels/sampler.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace strata::core {

class NativeHead;

class MtpDrafter {
public:
    MtpDrafter() = default;
    ~MtpDrafter();
    MtpDrafter(const MtpDrafter&) = delete;
    MtpDrafter& operator=(const MtpDrafter&) = delete;

    /// Loads `rt_dir` (from tools/mtp_from_gguf.py) and allocates the layer's K/V and buffers for up to `max_t` rows.
    /// Call before the VRAM expert tier is sized: this takes ~0.9 GB.
    bool load(const std::string& rt_dir, const ModelGeometry& g, SessionState& ss, int max_t, std::string& err);
    /// The prompt's length: prefill() skips the cells the attention window can never reach again.
    void set_prompt_len(int64_t n) { prompt_len_ = n; }
    /// At most this many drafts per round (below max_t - 1): a window longer than the MTP's comes from elsewhere.
    void set_max_drafts(int k) { max_drafts_ = k; }
    uint64_t vram_bytes() const { return vram_; }
    /// The on-demand vision encoder (serve VLEND / VRECLAIM): with `set_lendable(true)` before `load`, the 512
    /// routed experts live in a LendableArena, so while a picture is read (nothing drafts then) their memory can go
    /// to the encoder too - after the expert cache's - and come back at the same addresses, read again from
    /// experts.bin.  Not lendable without the virtual memory API: `lendable_bytes()` is 0.
    void set_lendable(bool on) { want_lend_ = on; }
    uint64_t lendable_bytes() const { return experts_arena_.lendable_bytes(0); }
    /// Gives back whole pieces from the experts' end until at least `bytes` are out; `given` = the bytes given.
    bool lend_experts(uint64_t bytes, uint64_t& given, std::string& err);
    /// Maps the lent pieces again and reads their experts back from experts.bin (false while the memory is not
    /// free yet, or a read failed: `err`).  True when nothing is lent.
    bool reclaim_experts(std::string& err);
    bool experts_lent() const { return experts_arena_.lent(); }
    /// The draft layer's K/V state (read-only: --serve's MANTISSA_STATE_HASH check hashes it)
    const QsaState& kv_state() const { return st_; }
    /// KV streaming: refill the ring of the drafter's window from its host copy for a sequence that continues at
    /// `upto` (a conversation-cache resume). No-op unless the drafter's K/V is a ring.
    void kv_restore(int64_t upto);
    /// Before bind(): the draft head's rows and ids another drafter already holds for the same list (DFlash 2's
    /// base_head(), --draft-switch).  bind() reads them in place of its own copy when the list in rt/draft_vocab.bin
    /// has `n` tokens; they must outlive this drafter.
    void share_head(const uint8_t* rows, const int32_t* ids, int64_t n) { sh_head_ = rows; sh_ids_ = ids; sh_n_ = n; }
    /// The main model's embedding and head, and the verify window's final residuals (T rows, hc*n_embd each).
    bool bind(const WeightTable& wt, const NativeHead* head, const float* window_R, std::string& err);
    /// Whether it scores with rows of its own, not the main head's.
    bool own_head() const { return dhead_ != nullptr; }

    /// Prompt cells [cell0, cell0 + n): residual rows `R_rows` (device, hc*n_embd each) and `next_tokens` (host,
    /// the token at position cell+1).  Runs in batches of up to max_t rows.
    bool prefill(const float* R_rows, const int32_t* next_tokens, int64_t n, int64_t cell0, std::string& err);

    /// One round: catch-up over T cells from `p` (rows = the window's final residuals, `tokens` = the window's
    /// argmaxes: row t pairs R_{p+t} with the token at p+t+1), then the draft chain from row `a` (the last
    /// accepted row) for T-1 drafts at cells p+a+1 ...  `drafts` gets T-1 tokens.
    /// `more(probs, n)`, asked after n drafts: is another one worth making?  (none given: always, up to T-1)
    using More = std::function<bool(const float* probs, int n)>;
    bool draft(int T, const int32_t* tokens, int64_t p, int a, int32_t* drafts, std::string& err,
               float* probs = nullptr, const More& more = {});

    /// `draft` in two halves: the round graph queued, then its outputs collected (the host waits here, and runs any
    /// chain steps).  The host can do its own work in between while the GPU drafts, and during the waits themselves:
    /// `beside` does a piece of it (some 0.1 ms, so that a guess that is ready waits little for its next one) and
    /// returns whether there was one left.
    using Beside = std::function<bool()>;
    bool draft_launch(int T, const int32_t* tokens, int64_t p, int a, std::string& err);
    bool draft_collect(int32_t* drafts, std::string& err, float* probs = nullptr, const More& more = {},
                       const Beside& beside = {});

    /// The first round: one cell (`cell`) from `R_row` (device) and `token` -> T-1 drafts.
    bool draft_first(int T, const float* R_row, int32_t token, int64_t cell, int32_t* drafts, std::string& err,
                     float* probs = nullptr, const More& more = {});

    /// A sampled request's drafts: from here each is drawn from the draft layer's own chances through `sp`'s chain (null:
    /// the likeliest word), and drawn()[j] holds the list draft j came from, for the verifier (Verifier::set_drawn).  The
    /// chance in `probs` stays the likeliest word's: what is checked must not depend on the draw.
    bool set_draw(const strata::kernels::SamplerParams* sp, std::string& err);
    const strata::kernels::SpecList* drawn() const { return draw_ ? lists_ : nullptr; }

    double ms_draft = 0, ms_prefill = 0;
    int64_t rounds = 0;

    /// E-9: the prompt path computes this layer's prompt K/V in batches (Prefill::draft_kv): its tensors, its K/V
    /// state, the first cell a round can still read, its device, and a wait for its own stream.
    const float* tensor_f32(const char* name) const { return f32(name); }
    const uint16_t* tensor_bf16(const char* name) const { return bf16(name); }
    const void* tensor_q8(const char* name) const { return q8(name); }
    QsaState& kv_state_rw() { return st_; }
    int64_t first_needed() const { return (window_ > 0 && prompt_len_ > 0) ? prompt_len_ - window_ - 64 : 0; }
    int device() const { return device_; }
    bool idle(std::string& err) {
        if (cs_ && cudaStreamSynchronize(cs_) != cudaSuccess) { err = "mtp: its stream failed"; return false; }
        return true;
    }

private:
    bool record_forward(int T, int step_row0, cudaStream_t cs, std::string& err);
    bool capture_prefill_dev(int T, std::string& err);   ///< without the mapped staging (inputs copied on device)
    bool capture_round(int T, std::string& err);
    bool capture_step(int j, std::string& err);
    void draw(int j, int64_t pos);   ///< draft j (the word after position pos) drawn in place of the graph's
    cudaGraphExec_t step_exec_[9] = {};
    const float* f32(const char* name) const;
    const uint16_t* bf16(const char* name) const;
    const void* q8(const char* name) const;

    const ModelGeometry* g_ = nullptr;
    SessionState* ss_ = nullptr;
    const WeightTable* wt_ = nullptr;
    const NativeHead* head_ = nullptr;
    const float* window_R_ = nullptr;
    int max_t_ = 0;
    int device_ = -1;   ///< the device `load` ran on: the public calls switch to it (layer split)
    int max_drafts_ = 1 << 30;
    bool draw_ = false;
    strata::kernels::SamplerParams draw_sp_;
    strata::kernels::SpecList* lists_ = nullptr;
    int64_t n_vocab_ = 0;
    uint64_t vram_ = 0;
    cudaStream_t cs_ = nullptr;
    cudaGraphExec_t prefill_dev_exec_[9] = {};
    int32_t* pf_dev_ = nullptr;   ///< E-4: a prompt's rows' token / step / position records, uploaded at once
    int64_t pf_cap_ = 0;          ///< its capacity in ints
    cudaGraphExec_t round_exec_[9] = {};
    // draft_launch -> draft_collect
    int pend_T_ = 0, pend_a_ = 0;
    int64_t pend_p_ = 0;
    bool pend_ = false;
    std::chrono::steady_clock::time_point pend_t0_{};

    struct Tensor { std::string name, kind; int64_t rows = 0, cols = 0; uint64_t off = 0, bytes = 0; };
    std::vector<Tensor> tensors_;
    uint8_t* dense_ = nullptr;
    uint8_t* experts_ = nullptr;
    uint64_t experts_bytes_ = 0;
    bool want_lend_ = false;
    LendableArena experts_arena_;   ///< `experts_` when lendable (not ok: one cudaMalloc)
    void* state_arena_ = nullptr;
    QsaState st_;
    void* arena_ = nullptr;

    // mapped staging: tokens, step records (2*max_t rows), positions per head (2*max_t rows), the selected row,
    // the drafts out
    int32_t *h_tok_ = nullptr, *m_tok_ = nullptr, *h_step_ = nullptr, *m_step_ = nullptr;
    int32_t *h_pos_ = nullptr, *m_pos_ = nullptr, *h_row_ = nullptr, *m_row_ = nullptr;
    int32_t *h_out_ = nullptr, *m_out_ = nullptr;
    float *h_prob_ = nullptr, *m_prob_ = nullptr;   // each draft's probability under the draft layer
    // the draft head: the main head's rows for a token subset (rt/draft_vocab.bin), or the whole head
    uint8_t* dhead_ = nullptr;
    int32_t* dvocab_ = nullptr;
    int64_t n_dvocab_ = 0;
    void* dcounts_ = nullptr;    ///< not null: dhead_ is laid out for two passes (kernels/head2.hpp)
    bool dhead_owned_ = true;    // false: share_head()'s rows, not freed here
    const uint8_t* sh_head_ = nullptr;
    const int32_t* sh_ids_ = nullptr;
    int64_t sh_n_ = 0;
    std::string rt_dir_;
    static constexpr int64_t kWindow = 32768;   // the cells the draft layer's attention reaches back over
    int64_t window_ = 0;        // kWindow on a longer context, 0 = every cell
    int64_t prompt_len_ = 0;
    float* probs_ = nullptr;
    // device
    int32_t *tok_ = nullptr, *step_ = nullptr, *pos_ = nullptr, *row_ = nullptr, *ident_ = nullptr;
    float *Rin_ = nullptr, *R_ = nullptr, *emb_ = nullptr, *en_ = nullptr, *e2_ = nullptr, *hn_ = nullptr, *h2_ = nullptr;
    float *mixed_ = nullptr, *inj_ = nullptr, *inj2_ = nullptr, *lo_ = nullptr, *rs_ = nullptr, *bo_ = nullptr;
    float* xn_ = nullptr;
    uint8_t* xq_ = nullptr;
    float *qfull_ = nullptr, *qcur_ = nullptr, *kcur_ = nullptr, *vcur_ = nullptr, *attn_ = nullptr, *attn32_ = nullptr;
    float* attn_scratch_ = nullptr;
    float *logits_ = nullptr, *w_ = nullptr, *shared_ = nullptr, *parts_ = nullptr, *y_ = nullptr, *sample_ = nullptr;
    int32_t *ids_ = nullptr, *hit_slot_ = nullptr, *hit_dst_ = nullptr, *hit_count_ = nullptr, *out_ids_ = nullptr;
    uint8_t* hit_xq_ = nullptr;
    unsigned long long* grp_ptr_ = nullptr;
    int32_t *grp_start_ = nullptr, *grp_counts_ = nullptr;
    float* hit_xs_ = nullptr;
    void* hit_scratch_ = nullptr;
    float* sh_scratch_ = nullptr;
    uint16_t* x_bf16_ = nullptr;
    float* head_logits_ = nullptr;
    float* dummy_inj_ = nullptr;
    int64_t cap_ = 0, attn_scratch_floats_ = 0;
};

}  // namespace strata::core
