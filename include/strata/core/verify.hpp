// include/strata/core/verify.hpp - plan v0.3 P6: the speculative VERIFY window.
//
// T tokens at consecutive positions p0 .. p0+T-1 - the last accepted token and T-1 drafts - go through all 48
// layers in ONE captured graph, and the head's argmax is produced for every one of them.  Token t's argmax is
// what plain greedy decode would produce after token t, BIT FOR BIT: every kernel here is either the single-token
// kernel applied per token, or a multi-token kernel whose per-token arithmetic is the single-token kernel's
// (multi-column MMVQ in exact mode, the T-token GDN kernels, the per-token hit activation, the multi-token CPU
// expert rows).  So a draft is accepted exactly when greedy decode would have produced it.
//
// What the window costs is the dense weights read ONCE for T tokens and the union of the T tokens' missed
// experts on the CPU (measured on decode traces: 1.75x one token's misses for T=2, 2.4x for 3, 3.05x for 4).
//
// STATE.  The window appends K/V and indexer keys for all T positions and leaves the GDN state untouched.
// `commit(n_keep)` then makes the first `n_keep` tokens permanent: the GDN conv history and recurrent state are
// advanced by replaying those tokens from inputs the window stored, the indexer's key tail is restored from a
// snapshot and the accepted keys re-appended (a rejected key can land in a slot the current block still needs),
// and the PLE history is set to its snapshot after token n_keep-1.  K/V cells past the accepted prefix are simply
// overwritten when those positions are processed again, before any query can read them.
//
// Requires the default native decode configuration (native projections, fused GR, fused GDN, fast attention and
// selection, native indexer) and a profile-filled VRAM expert tier with its residency table on the device.
#pragma once

#include <cstdio>

#include "strata/core/expert_source.hpp"
#include "strata/core/layer.hpp"
#include "strata/core/session.hpp"
#include "strata/kernels/sampler.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

namespace strata::core {

class NativeHead;

/// The CPU pool for a window: x_f (n_tok, n_embd), ids (n_tok, k) -> out (n_tok * k, n_embd), hit rows zeroed.
using PoolMultiFn = void (*)(void* user, const float* x_f, const int32_t* ids, int64_t n_tok, int64_t k, float* out,
                             int64_t layer);
/// The expert source's read-ahead: the experts the next layer's router is expected to pick (ids, n of them), so the
/// ones on the drive can be read while this layer runs.  Called with run()'s `user`.
using PrefetchFn = void (*)(void* user, int64_t layer, const int32_t* ids, int64_t n);
/// The DFlash 2 drafter's commit of a window's tap rows, recorded into the window's graph (Verifier::set_dflash2_commit):
/// rows [0, n) at positions *pos_dev onwards, queued on `s`.
using TapCommitFn = bool (*)(void* ctx, int n, const int32_t* pos_dev, cudaStream_t s, std::string& err);

struct VerifyHits {
    const int32_t* d_res = nullptr;      ///< device [n_layers * n_expert] slot or -1
    const uint8_t* cache_base = nullptr; ///< slot 0 of the VRAM expert arena
    const uint64_t* slot_off = nullptr;   ///< E-6: host per-slot offsets when slots differ in size (null: slot * blob)
    int64_t n_slots = 0;                  ///< E-6: how many (for the device copy)
    int64_t blob = 0;
};

class Verifier {
public:
    Verifier() = default;
    ~Verifier();
    Verifier(const Verifier&) = delete;
    Verifier& operator=(const Verifier&) = delete;

    /// The watchdog's view of the window in flight (issue #31): the layer, the GPU's sequence, the flags.
    void diag(std::FILE* f) const;

    /// `max_t` <= kVerifyMaxT.  `head` may be null (the canonical head is then run per token).
    bool init(const WeightTable& wt, const ModelGeometry& g, SessionState& ss, const VerifyHits& hits,
              const NativeHead* head, int max_t, std::string& err);

    /// One window: `tokens[0..T)` at positions pos0.., the pool served per layer; `out[t]` = argmax after token t.
    /// The PLE rows are gathered here from `ss.ple_prev` and the tokens.  Captures the T-token graph on first use.
    bool run(int T, const int32_t* tokens, int64_t pos0, PoolMultiFn pool, void* user, int32_t* out, std::string& err);
    /// The sampling the verify window's head applies (temperature / top_p / top_k / seed).  Set per
    /// request; greedy by default.  The sampling itself runs OUTSIDE the captured graph - its
    /// parameters would otherwise be baked forever - so this can change between requests freely.
    void set_sampling(const strata::kernels::SamplerParams& sp) {
        sampling_ = sp;   // row t of a window at pos0 draws Philox(seed, pos0 + t): see run()
        sampling_.logit_bias = bias_on_ ? bias_ : nullptr;   // (the bias is set_bias's)
        if (next_) next_->set_sampling(sp);
    }
    /// A request's logit_bias for the head's picks: n_vocab floats from the host (-inf bans a token), or nullptr for
    /// none (zeros: every pick as without it).  The recorded greedy pick reads this buffer - its pointer is in the
    /// captured graph, its contents are the request's - so a greedy request with a bias costs no sampling again after
    /// the replay; a sampled or penalized one gets it in run()'s sampling.  Between windows only.
    bool set_bias(const float* host, std::string& err);

    /// The penalty histories for `sampling_.penalty_last_n`: ONE ROW PER WINDOW ROW, T rows of `history_len`
    /// int32 slots at that stride (`strata::kernels::penalty_rows` builds them), most recent token LAST, unused
    /// front slots -1 (the kernel reads only the tail window).  Row t follows the window's drafts 1..t - staging
    /// row 0 alone (before 0.1.19) left the drafted rows with unwritten histories.  Null disables the penalties
    /// entirely - the neutral run's sampling call is byte-for-byte what it was.  The engine re-uploads the rows
    /// before every window; the buffer must hold kVerifyMaxT rows and stay alive across the request.
    void set_history(const int32_t* history, int history_len) {
        hist_d_ = history;
        hist_len_ = history_len;
        if (next_) next_->set_history(history, history_len);
    }
    /// Off: `run` skips the request's head sampling and `out` is the recorded greedy pick.  For windows whose
    /// picks are discarded - a prompt read through windows commits every token - so they cost no sampler launch
    /// or sync and never read a history staged for another position.
    void set_head_sampling(bool on) { head_sampling_ = on; if (next_) next_->set_head_sampling(on); }

    /// LAYER SPLIT (multi-GPU): this verifier runs layers [layer_begin, layer_end) of every window.  A stage that
    /// does not start at layer 0 takes its residual from `handoff_in` instead of embedding the tokens; a stage that
    /// does not end at the last layer writes its residual to `handoff_out` and has no head.  The hand-off holds,
    /// per token, the residual R (hc x n_embd), the last layer's pending write bo (n_embd) and inject (hc): the next
    /// stage folds that write into its first read exactly as the unsplit window does, so the split is bit-exact.
    /// Both pointers must be device-visible (mapped pinned memory, portable when the stages are on two devices).
    /// Set before `init`.  Default: the whole model, no hand-off.
    void set_stage(int64_t layer_begin, int64_t layer_end, const float* handoff_in, float* handoff_out) {
        lb_ = layer_begin; le_ = layer_end; hand_in_ = handoff_in; hand_out_ = handoff_out;
    }
    /// The next stage: `run` and `commit` continue into it (its pool calls get `next_user`); sampling settings
    /// and `final_R` are the last stage's.
    void set_next(Verifier* next, void* next_user) { next_ = next; next_user_ = next_user; }
    /// The DFlash 2 drafter's taps (--dflash2): window row t's block input of layer targets[k] + 1 (the
    /// hyper-connection read's mixed row), or with `output` layer targets[k]'s completed output (the mean of the hc
    /// streams), lands at taps + t * ld + k * n_embd.  Set before the first `run` (the windows' graphs carry the
    /// copies); the stages of a layer split each copy their own layers.
    void set_dflash2_taps(float* taps, int64_t ld, const std::vector<int>& targets, bool output = false) {
        df_taps_ = taps; df_ld_ = ld; df_targets_ = targets; df_output_ = output;
        if (next_) next_->set_dflash2_taps(taps, ld, targets, output);
    }
    /// The drafter's commit of every window row inside the window's graph (MANTISSA_DFLASH2_EARLY=1, after Basalt's early
    /// commit): on a stream forked once the last tap is copied, so it runs beside the last layers (their waits for the
    /// CPU's experts) and the head, and joined before the window ends.  After such a window `taps_committed()` is true
    /// and the engine books the rows it keeps (Dflash2Drafter::book) instead of committing them.  One stage, one token
    /// group; set after set_dflash2_taps, before the first `run`.
    void set_dflash2_commit(TapCommitFn fn, void* ctx);
    bool taps_committed() const { return tapc_last_; }
    /// Read-ahead (MANTISSA_EXPERT_PREFETCH=1, off by default): each window layer also scores its rows with the next
    /// layer's router, and before the CPU's experts of layer l the host hands that guess for l + 1 to `fn`.  Set before
    /// the first `run` (the windows' graphs carry the scoring); one stage only.
    void set_prefetch(PrefetchFn fn) { prefetch_ = fn; }
    /// The PCIe share read ahead (MANTISSA_PCIE_AHEAD): each window layer also scores its rows with the next layer's
    /// router, and before the pool of layer l the host hands that guess for l + 1 to `fn` (run()'s `user`); the pool
    /// lists which of them to copy (GpuPlanSink::ahead_list), and the copy kernel stages them on the side stream after
    /// layer l's own share, so they land while layer l finishes and layer l + 1's attention runs instead of after layer
    /// l + 1's router.  Needs the copy kernel on its side stream, one stage, no token-group split and no device plan;
    /// false (and nothing changes) otherwise.  Set after `init`, before the first `run`.
    bool set_pcie_ahead(PrefetchFn fn, std::string& err);
    static constexpr int kAheadBlobs = 8;   ///< staging slots a layer's copies ahead take (two layers' worth are kept)
    cudaStream_t stream() const { return cs_; }
    /// floats per token in a hand-off buffer
    static int64_t handoff_floats(const ModelGeometry& g) { return (int64_t) g.hc * g.n_embd + g.n_embd + g.hc; }

    /// Keep the first `n_keep` (1..T) tokens of the last window; advances `ss.ple_prev` by them.
    bool commit(int n_keep, std::string& err, bool defer = false);
    /// `defer`: the commit graph is launched but not waited for (one host sync less a round).  The next `run`
    /// waits for it; so does `finish_commit`.  `commit_event` is recorded after it, for a stream that must follow
    /// it (the MTP drafter's round).  MANTISSA_COMMIT_DEFER=0 turns deferring off (an A/B arm).
    bool finish_commit(std::string& err);
    cudaEvent_t commit_event() const { return commit_pending_ ? commit_ev_ : nullptr; }
    static bool defer_enabled();

    /// Token t's residual after the last layer, (hc, n_embd) on the device, valid until the next `run`.
    const float* final_R(int t) const;
    const float* final_R_all() const { return next_ ? next_->final_R_all() : R_; }
    /// Window graphs captured so far, by this stage and the next ones: a window whose run captured one took the
    /// capture's time too (the draft policy does not take it as the size's cost).
    long long captures() const { return captures_ + (next_ ? next_->captures() : 0); }
    /// The last window's head logits, rows [0, rows) (n_vocab floats each, raw: before any sampling), copied to
    /// `host`; valid until the next `run` (--dump-logits, issue #658).
    bool read_head_logits(int rows, float* host, std::string& err);

    /// The GPU plan the pool writes each layer (VRAM hits + the PCIe share of the misses); give it to the
    /// dispatch (`ExpertDispatch::plan`) before the first `run`.
    GpuPlanSink* plan_sink() { return &sink_; }
    /// Plan v0.3 P6: split the window into two token groups and pipeline the CPU experts of one with the GPU work
    /// of the other (default on).  Set before the first `run`.
    void set_split(bool on) { split_ = on; }
    /// Plan v0.3 P6: how the PCIe share of the misses reaches the GPU: 0 = DMA into staging (the copy engine works
    /// beside the CPU; best when the CPU is compute-bound, the i-quants), 1 = the grouped kernel reads the mapped
    /// arena directly, 2 = a copy kernel stages it inside the graph (no API calls on the pool's thread; best when
    /// the CPU is RAM-bound, Q2_0).  Set before the first `run`.
    void set_pcie_mode(int mode) { sink_.pcie_mode = mode; }
    /// the pool never plans a PCIe share (--pcie-frac 0, the DFlash 2 default): the window leaves out that path - the
    /// wait for flag B and the PCIe group's launches, ~1 ms a window on an 8 GB laptop for an empty group. A change
    /// drops the captured windows, which are captured again at their next use (a request's own pcie_frac).
    /// MANTISSA_PCIE_GROUP_ALWAYS=1 keeps the path in every window, as before.
    void set_no_pcie(bool on);
    /// The host's residency table (n_layers x n_expert: a VRAM slot, or < 0), which the engine keeps current.  A window
    /// that starts with every expert in it resident runs the all-resident graph: the plan built on the device, no
    /// doorbell, no host work between the layers (Strata's and Basalt's zero-doorbell window).  The same experts on
    /// the GPU as the doorbell window, so the same tokens.  A table with a hole (a smaller card, slots lent to the
    /// prompt or the picture encoder, a swap in flight) keeps the doorbell window.  One GPU, the whole model only
    /// (a layer split keeps the doorbell window).  MANTISSA_VERIFY_ALL_RESIDENT=0: never.  Null (the default): never.
    void set_residency(const int32_t* host_res) { host_res_ = host_res; }
    /// Windows run by the all-resident graph so far (the rest of `windows` rang the host).
    int64_t windows_ar = 0;

    double ms_wait = 0, ms_pool = 0, ms_host = 0, ms_commit = 0;
    /// The host's wait for the n-gram table's rows after the launch (MANTISSA_PLE_OVERLAP, on by default: the window
    /// starts while they are read, and layer 1 waits for them); before it, their wait was part of `ms_host`.
    double ms_ple = 0;
    int64_t windows = 0;
    /// MANTISSA_VERIFY_PROFILE=1 - GPU stage times of the windows since the last call (ms per
    /// window), as one line; empty when off.
    std::string profile_report();

private:
    bool capture(int T, bool ar, std::string& err);
    bool all_resident_now();   ///< set_residency's table has every expert of the window's layers in VRAM
    strata::kernels::SamplerParams sampling_ = [] {
        strata::kernels::SamplerParams s;
        s.greedy = true;
        s.temperature = 0.0f;
        return s;
    }();   ///< greedy by default; per-request via set_sampling
    const int32_t* hist_d_ = nullptr;   ///< penalty-history row (set_history); null = no penalties apply
    int hist_len_ = 0;
    bool head_sampling_ = true;          ///< set_head_sampling
    int device_ = -1;                    ///< the device `init` ran on: run/commit switch to it (layer split)
    bool no_pcie_ = false;                ///< set_no_pcie: the windows are captured without the PCIe share's path
    bool device_plan_ = false;            ///< E-6: resident-only layers planned on the device (MANTISSA_VERIFY_DEVICE_PLAN)
    uint32_t* skip_ = nullptr;            ///< E-6: per group, the ring whose plan the device built (0: the host's)
    unsigned long long* slot_off_d_ = nullptr;   ///< E-6: the slot offsets on the device
    int64_t lb_ = 0, le_ = -1;           ///< set_stage: the layers this verifier runs (-1: to the last)
    const float* hand_in_ = nullptr;
    float* hand_out_ = nullptr;
    Verifier* next_ = nullptr;
    long long captures_ = 0;   ///< capture() calls that captured a window graph
    float* df_taps_ = nullptr;          ///< set_dflash2_taps
    int64_t df_ld_ = 0;
    std::vector<int> df_targets_;
    bool df_output_ = false;
    void* next_user_ = nullptr;
    bool ple_stage() const { return lb_ <= 1 && 1 < le_; }   ///< holds layer 1, where the PLE block runs
    bool capture_commit(std::string& err);
    bool record_window(int T, cudaStream_t cs, bool ar, std::string& err);
    static constexpr int kProfPer = 32;              // stamps per layer
    bool prof_on_ = false;
    unsigned long long* prof_ = nullptr;              // device: n_layers * kProfPer + 4 stamps
    std::vector<unsigned long long> prof_h_;
    double prof_sum_[2][kProfPer] = {};   // [GDN / QSA layers][stage]
    int64_t prof_windows_ = 0;

    const WeightTable* wt_ = nullptr;
    const ModelGeometry* g_ = nullptr;
    SessionState* ss_ = nullptr;
    VerifyHits hits_;
    const NativeHead* head_ = nullptr;
    int max_t_ = 0;
    int last_t_ = 0;
    int64_t last_pos0_ = 0;
    int64_t next_pos_ = -1;   ///< where a window that continues the last committed one starts (-1: none yet)
    int32_t last_tokens_[8] = {};
    int64_t n_vocab_ = 0;
    cudaStream_t cs_ = nullptr;
    cudaGraphExec_t exec_[9] = {};
    cudaGraphExec_t exec_ar_[9] = {};    ///< the all-resident windows (set_residency)
    const int32_t* host_res_ = nullptr;  ///< set_residency
    bool ar_said_ = false;               ///< the first all-resident window's line is printed
    bool ar_broken_ = false;             ///< a window found the device table behind the host's: doorbell from then on
    uint32_t* h_plan_err_ = nullptr; uint32_t* m_plan_err_ = nullptr;   ///< resident_plan's flag (mapped)
    cudaGraphExec_t commit_exec_ = nullptr;
    cudaEvent_t commit_ev_ = nullptr;   ///< recorded after a deferred commit
    cudaStream_t commit_cs_ = nullptr;  ///< MANTISSA_COMMIT_SIDE: the deferred commit's own stream
    /// The copy kernel's PCIe share on a stream of its own, beside the layer's VRAM groups (MANTISSA_PCIE_SIDE=0: after
    /// them on the window's stream); fork / join per group, and the copy's block count (1 a multiprocessor).
    cudaStream_t side_ = nullptr;
    cudaEvent_t ev_fork_[2] = {}, ev_join_[2] = {};
    int side_blocks_ = 0;
    bool commit_pending_ = false;

    // mapped staging (host pointer, device alias)
    int32_t* h_tok_ = nullptr;   int32_t* m_tok_ = nullptr;     // T
    int32_t* h_step_ = nullptr;  int32_t* m_step_ = nullptr;    // T * kStepCount
    int32_t* h_pos_ = nullptr;   int32_t* m_pos_ = nullptr;     // T * n_head
    int32_t* h_commit_ = nullptr; int32_t* m_commit_ = nullptr; // [n_keep, n_keep-1, pos_0 .. pos_{T-1}]
    float* h_ple_ = nullptr;     float* m_ple_ = nullptr;       // T * n_embd
    uint32_t* h_pleflag_ = nullptr; uint32_t* m_pleflag_ = nullptr;   // 1: the rows are in h_ple_ (MANTISSA_PLE_OVERLAP)
    int32_t* h_out_ = nullptr;   int32_t* m_out_ = nullptr;     // T argmax ids
    float* h_x_ = nullptr;       float* m_x_ = nullptr;         // doorbell payload: T * n_embd
    int32_t* h_ids_ = nullptr;   int32_t* m_ids_ = nullptr;     // T * k
    int32_t* h_pred_ = nullptr;  int32_t* m_pred_ = nullptr;    // T * k: the next layer's expected experts
    PrefetchFn prefetch_ = nullptr;
    TapCommitFn tapc_fn_ = nullptr;       ///< set_dflash2_commit
    void* tapc_ctx_ = nullptr;
    cudaStream_t tap_cs_ = nullptr;
    cudaEvent_t ev_tap_fork_ = nullptr, ev_tap_join_ = nullptr;
    bool tapc_graph_[2][9] = {};          ///< [all-resident][T]: the window's graph commits the drafter's rows
    bool tapc_last_ = false;
    PrefetchFn ahead_ = nullptr;          ///< set_pcie_ahead
    bool ahead_graph_[9] = {};            ///< the doorbell window of T rows was captured with the copies ahead
    int32_t* h_ahead_ = nullptr;  int32_t* m_ahead_ = nullptr;   // 2 lists of kAheadWords (GpuPlanSink::ahead_list)
    int32_t* ahead_dev_ = nullptr;        ///< their device copies (the copy kernel reads its pointers many times)
    uint8_t* ahead_stage_ = nullptr;      ///< 2 x kAheadBlobs staging slots
    static constexpr int kAheadWords = 2 + 2 * kAheadBlobs;
    std::vector<uint8_t> pred_layer_;   ///< per layer: its window scores the next layer's router (set while recording)
    int32_t* pred_ids_ = nullptr;
    float *pred_w_ = nullptr, *pred_logits_ = nullptr;
    float* h_w_ = nullptr;       float* m_w_ = nullptr;         // T * k
    uint32_t* h_seq_ = nullptr;  uint32_t* m_seq_ = nullptr;
    uint32_t* h_flag_ = nullptr; uint32_t* m_flag_ = nullptr;
    uint32_t* h_flagA_ = nullptr; uint32_t* m_flagA_ = nullptr;  // the GPU plan is in place
    uint32_t* h_flagB_ = nullptr; uint32_t* m_flagB_ = nullptr;  // the PCIe share's DMA copies have landed
    cudaStream_t copy_ = nullptr;                                 // the copy engine's stream (DMA of missed experts)
    struct FlagSet { uint32_t* flag; uint32_t value; };
    FlagSet flag_sets_[2 * 64 * 2] = {};                          // host-function arguments, one per (layer, group)
    static void fetch_dma(void* ctx, const uint8_t* const* src, int n, size_t bytes);
    static bool dma_batch(Verifier* v, uint8_t* stage, const uint8_t* const* src, int n, size_t bytes);
    static void raise_flag(uint32_t* flag, uint32_t value);
    int32_t* h_plan_ = nullptr;  int32_t* m_plan_ = nullptr;     // counts | start | dst | tok | ptr (as int32 pairs)
    int64_t plan_i32_ = 0;                                        // int32 words in the plan block
    GpuPlanSink sink_;
    uint32_t cur_layer_ = 0;
    static void publish_plan(void* ctx);
    void set_plan_slot(int grp);
    bool split_ = false;   // opt-in (--spec-split): exact but slower, see the overlap study
    int groups_[9] = {};
    float* h_ymiss_ = nullptr;   float* m_ymiss_ = nullptr;     // T * k * n_embd

    // device
    void* arena_ = nullptr;
    int32_t *tok_ = nullptr, *step_ = nullptr, *pos_ = nullptr, *commit_ = nullptr;
    float *ple_ = nullptr, *emb_ = nullptr, *R_ = nullptr, *mixed_ = nullptr, *bo_ = nullptr;
    float *inj_ = nullptr, *inj2_ = nullptr, *lo_ = nullptr, *rs_ = nullptr, *xn_ = nullptr;
    uint8_t* xq_ = nullptr;                                   // T columns of q8_1
    float *qkv_L_ = nullptr, *h_L_ = nullptr, *gate_L_ = nullptr, *beta_L_ = nullptr;   // per GDN layer
    float *z_ = nullptr, *y_ = nullptr, *y_dummy_ = nullptr;
    float *qfull_ = nullptr, *qcur_ = nullptr, *kcur_ = nullptr, *vcur_ = nullptr, *idx_raw_L_ = nullptr;
    float *qidx_ = nullptr, *scores_ = nullptr, *attn_ = nullptr, *attn32_ = nullptr, *attn_scratch_ = nullptr;
    float* tail_snap_ = nullptr;                              // per QSA layer
    int32_t* sel_ = nullptr;
    float *logits_ = nullptr, *w_ = nullptr, *shared_ = nullptr, *parts_ = nullptr, *hit_out_ = nullptr;
    int32_t *ids_ = nullptr, *hit_slot_ = nullptr, *hit_dst_ = nullptr, *hit_count_ = nullptr;
    int32_t* plan_ = nullptr;                                     // device copy of the plan block
    uint8_t* staging_ = nullptr;                                  // VRAM slots for the PCIe share of the misses
    static constexpr int64_t kStagingBlobs = 16;
    uint8_t* hit_xq_ = nullptr;
    uint8_t* nat_xq_ = nullptr;   // plan v0.3 P6: q8_1 activations for a native pack's grouped experts
    float* hit_xs_ = nullptr;
    void* hit_scratch_ = nullptr;
    float *head_mixed_ = nullptr, *head_inj_ = nullptr, *head_logits_ = nullptr;
    bool lf_on_ = false;      ///< MANTISSA_LANGFIX: the head's logits get the language correction (kernels/langfix.hpp)
    float* lf_p_ = nullptr;   ///< its per-row probe scratch, in the arena (null when off)
    float* bias_ = nullptr;              ///< n_vocab: set_bias's (zeros when off), read by the recorded greedy pick
    bool bias_on_ = false;
    uint16_t* sh_bf16_ = nullptr;
    float *sh_gate_ = nullptr, *sh_up_ = nullptr, *sh_g_ = nullptr;
    float* hist_snap_ = nullptr;                              // T * NG_HIST * NG_HC_DIM
    int64_t cap_ = 0, max_blocks_ = 0, attn_scratch_floats_ = 0;
};

}  // namespace strata::core
