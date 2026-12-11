// include/strata/core/dflash2.hpp - the DFlash 2 block drafter for Qwen4-35B-A3B (--dflash2 DIR), ported from Basalt's
// qwen4exp drafter (github.com/jesdga95/basalt, MIT: src/models/qwen4exp/decode/dflash2.cpp).
//
// DIR holds RadixArk/Qwen4-35B-A3B-Dflash2 as published: model.safetensors (BF16) and config.json.  Its context is the
// target: for each of its target layers l (19, 23, 27, 31, 35), layer l + 1's block input (the hyper-connection read's
// mixed rows), per position; for incoai/Qwen3.8-Flash-Next-DFlash2, layer l's completed output (the mean of the hc
// streams, as Strata taps it), per position.  The verifier and the prompt path copy those rows into taps(); commit() projects them
// (fc over the taps side by side, hidden_norm) and keys / values them into each drafter layer's ring of `window`
// positions.  A draft is one block of `block` rows at positions pos .. pos + block - 1: the target's embedding of the
// anchor, then of the mask token, through the drafter's sliding-window layers (each wraps its attention and its SwiGLU
// MLP in a two-tap grouped dynamic convolution along the block's rows).  Rows 1 .. block - 1, normed, are scored by the
// target's head over the draft vocabulary (the MTP's draft_vocab.bin, else the whole head); the selector picks one path
// through each row's best candidates, each draft with its chance (conf), for the cost-aware window.
//
// Differences from Basalt's: the projections are rounded to Q8_0 at load and run on the engine's MMVQ (a block is 8 rows
// at most; prompt commits go 8 rows at a time), the selector's codebooks stay in mapped host memory (their rows are read
// a few at a time), and one ring set (one conversation).  The target verifies every draft, so none of this changes what
// is generated.
#pragma once

#include "strata/core/layout.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

namespace strata::core {

class NativeHead;

struct Dflash2Config {
    int layers = 0, block = 0, mask_id = 0, window = 0, n_head = 0, n_kv = 0, head_dim = 0, ff = 0, conv_group = 0;
    int rank = 0, top_k = 0, hidden = 0;
    int64_t vocab = 0;
    bool causal = false;
    float theta = 0.0f, eps = 1e-6f;
    std::vector<int> targets;   ///< the target layers it taps (each through the next layer's block input), in fc's order
};

class Dflash2Drafter {
public:
    Dflash2Drafter() = default;
    ~Dflash2Drafter();
    Dflash2Drafter(const Dflash2Drafter&) = delete;
    Dflash2Drafter& operator=(const Dflash2Drafter&) = delete;

    /// The projections' format on the device: rounded to Q8_0 (false, the default) or the checkpoint's BF16 with fp32
    /// activations (true: about twice the memory, no rounding of weights or activations).  Set before load.  The
    /// selector's projection is BF16 either way.
    void set_bf16(bool on) { bf16_ = on; }
    /// The projections rounded to Q4_0 instead (about half of Q8_0's memory: on an 8 GB card the difference is expert
    /// cache slots, as Strata ships its Qwen3.8 drafter).  Set before load; ignored with set_bf16.
    void set_q4(bool on) { q4_ = on; }

    /// Which tensor of each target layer feeds the drafter: -1 (the default) as the checkpoint was trained, 0 the next
    /// layer's block input, 1 the layer's completed output.  Set before load.
    void set_tap(int style) { tap_style_ = style; }
    /// true: the taps are the target layers' completed outputs (the mean of the hc streams), false: the next layers'
    /// block inputs.  Known once loaded.
    bool tap_output() const { return tap_output_; }
    /// Reads DIR's config.json and model.safetensors to the current device and binds the target's head
    /// (`draft_vocab`: a file of int32 token ids the head scores, empty or missing for the whole head).
    bool load(const std::string& dir, const ModelGeometry& g, const NativeHead* head, const std::string& draft_vocab,
              std::string& err);
    bool on() const { return loaded_; }
    const Dflash2Config& config() const { return c_; }
    /// The head's rows for the draft vocabulary's listed tokens (its first base_rows() rows: never rewritten - the
    /// context rows follow them) and their ids, on the device; null without a draft vocabulary.  --draft-switch: the
    /// MTP drafter scores the same list with the same head, and reads these instead of a copy (MtpDrafter::share_head).
    const uint8_t* base_head() const { return dhead_; }
    const int32_t* base_ids() const { return dvocab_; }
    int64_t base_rows() const { return n_base_; }
    int drafts() const { return c_.block - 1; }

    /// The taps: [kTapRows][targets][n_embd] fp32 on the device; row r's tap of target slot k at taps() + r * tap_ld()
    /// + k * n_embd.  The verifier's window rows and the prompt path's chunk rows land here.
    static constexpr int kTapRows = 2048;
    float* taps() const { return taps_; }
    int64_t tap_ld() const { return (int64_t) c_.targets.size() * n_embd_; }
    /// The tap slot whose rows layer l's block input gives (target l - 1), or -1 (always with output taps).
    int tap_slot_for_input_of(int64_t l) const;

    /// Context: tap rows [row0, row0 + n) are positions pos .. pos + n - 1, holding `toks` (host, may be null).
    bool commit(int row0, int n, int64_t pos, const int32_t* toks, cudaStream_t s, std::string& err);
    /// commit()'s device work for tap rows [0, n) at positions *pos_dev .. *pos_dev + n - 1 (device memory), queued on
    /// `s` - inside the verify window's graph, beside its last layers and its head (Verifier::set_dflash2_commit, as
    /// Basalt's early commit).  Rows the window then rejects hold positions the next block overwrites before it reads
    /// them (its own rows); book() records the rows kept.  The same kernels as commit(), so the same keys and values.
    bool record_commit(int n, const int32_t* pos_dev, cudaStream_t s, std::string& err);
    /// commit()'s host side alone: positions pos .. pos + n - 1 hold `toks` (their keys and values are in the ring).
    void book(int n, int64_t pos, const int32_t* toks);
    /// --draft-switch, the MTP drafting the next round: tap rows [0, n) - positions pos .. pos + n - 1, holding `toks` -
    /// wait in rows of their own (from kPendRow) instead of being committed, since the block drafter drafts nothing
    /// from them until it is chosen; catch_up() commits them 8 at a time before it drafts again.  Rows that follow
    /// on from the waiting ones only (a gap commits those first).  Stream-ordered on `s`, as commit().
    bool defer(int n, int64_t pos, const int32_t* toks, cudaStream_t s, std::string& err);
    /// The waiting rows committed (those older than its window dropped: no draft would attend them), 0 left waiting;
    /// how many it committed in `done` (may be null).
    bool catch_up(cudaStream_t s, std::string& err, int* done = nullptr);
    int waiting() const { return pend_n_; }
    static constexpr int kPendRow = 64;   // (the verifier's window rows come first; a prompt chunk is never waiting)
    /// A conversation goes on from position `keep` (a server request: its first `keep` tokens, `toks`, are the
    /// session's already): the ring's positions before it stay in use back to the last one whose cell holds another
    /// position or another token; the drafts attend nothing older.
    void restart(int64_t keep, const int32_t* toks);
    /// A block from `anchor` at `pos`: its drafts land in pinned memory, read by take() once `s` has run.
    bool draft(int32_t anchor, int64_t pos, cudaStream_t s, std::string& err);
    /// The last draft's tokens and chances (block - 1 of them, at most max_n); syncs `s`.
    int take(cudaStream_t s, int32_t* ids, float* conf, int max_n);
    /// With a draft vocabulary: tokens of the conversation the list lacks join the head's context rows (kCtxRows of
    /// them, the oldest replaced first), so a draft can propose them; each draft's anchor joins too.  Call on `s`'s
    /// thread between drafts.
    void note(const int32_t* ids, int64_t n, cudaStream_t s);
    static constexpr int kCtxRows = 1024;

    uint64_t vram_bytes() const { return held_; }
    double ms_draft = 0;   ///< host time queuing drafts
    int64_t rounds = 0;

private:
    struct Mat {   // [rows][K]: Q8_0 (or, q4, Q4_0) blocks in w, or BF16 in bf
        const uint8_t* w = nullptr;
        const uint16_t* bf = nullptr;
        int64_t rows = 0, K = 0;
        bool q4 = false;
    };
    struct Layer {
        Mat q, k, v, o, gate, up, down, conv_a, conv_f;
        float *attn_norm = nullptr, *post_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr, *base_a = nullptr,
              *base_f = nullptr;
    };
    void* dev(size_t bytes, bool& ok);
    void forward(cudaStream_t s);   // the block, from tok_[0] and pos_[0] on the device (captured once as a graph)
    /// MANTISSA_DFLASH2_PROF=2: the block run eagerly 32 times with events between its stages, the mean of each
    /// stage printed once (the first draft that has a context).
    void profile_stages(cudaStream_t s);
    void mark(int stage, cudaStream_t s);   // (an event at stage boundary `stage` while profiling)
    std::vector<cudaEvent_t> prof_ev_;
    std::vector<int> prof_stage_;
    bool profiled_ = false;
    void note_one(int32_t t, cudaStream_t s);
    /// commit()'s kernels: tap rows [row0, row0 + n) at positions pos (+ *pos_dev when given) onwards
    void enqueue_commit(int row0, int n, int64_t pos, const int32_t* pos_dev, cudaStream_t s);
    /// y[T][m.rows] = x[T][m.K] m^T, 8 rows at a time (a Q8_0 m: x quantized to q8_1 in xq_ first; a BF16 m: x as is).
    void gemm(const Mat& m, const float* x, float* y, int T, cudaStream_t s) const;

    Dflash2Config c_;
    int64_t n_embd_ = 0;
    bool loaded_ = false;
    bool bf16_ = false;
    bool q4_ = false;
    int tap_style_ = -1;
    bool tap_output_ = false;
    std::vector<void*> allocs_;
    uint64_t held_ = 0;
    void* host_codebooks_ = nullptr;   // mapped: pred then succ, bf16 [vocab][rank] each
    const uint16_t *pred_ = nullptr, *succ_ = nullptr;
    Mat fc_, sel_h_;
    float *hidden_norm_ = nullptr, *norm_ = nullptr;
    std::vector<Layer> L_;
    std::vector<uint16_t*> ring_k_, ring_v_;   // [layer]: fp16 [cap][n_kv][head_dim]
    int64_t cap_ = 0;
    // the head
    const NativeHead* head_ = nullptr;
    uint8_t* dhead_ = nullptr;   // the head's rows for the draft vocabulary (null: the whole head)
    int32_t* dvocab_ = nullptr;
    int64_t n_cols_ = 0, n_base_ = 0;   // the head's rows: the list's n_base_, then the context rows
    std::vector<uint8_t> listed_;       // per token: a row of the draft head has it
    std::vector<int32_t> ctx_tok_;      // the context rows' tokens (-1: unused)
    int ctx_used_ = 0, ctx_next_ = 0;
    int32_t *h_ctx_ = nullptr, *cols_dev_ = nullptr, *h_cols_ = nullptr, *pos_ = nullptr, *h_pos_ = nullptr;
    int64_t pend_pos_ = 0;              // defer(): the first waiting row's position, how many wait, their tokens
    int pend_n_ = 0;
    std::vector<int32_t> pend_tok_;
    std::vector<int64_t> cell_pos_;     // per ring cell: the position it holds (-1: none) and its token
    std::vector<int32_t> cell_tok_;
    cudaGraphExec_t graph_ = nullptr;
    cudaEvent_t done_ = nullptr;   // recorded after each block: take() waits for it, not for what follows on the stream
    bool graph_off_ = false;
    // scratch
    float* taps_ = nullptr;
    float *ctx_ = nullptr, *ctxn_ = nullptr;   // commit: [8][n_embd]
    float *kb_ = nullptr, *vb_ = nullptr;      // [8][n_kv * head_dim]
    uint8_t* xq_ = nullptr;                     // q8_1 rows: 8 x the widest input
    float *x_ = nullptr, *xn_ = nullptr, *bh_ = nullptr, *tmp_ = nullptr, *dyn_ = nullptr;
    float *q_ = nullptr, *qo_ = nullptr, *ao_ = nullptr, *g_ = nullptr, *u_ = nullptr, *h_ = nullptr, *selh_ = nullptr;
    float* logits_ = nullptr;
    float* att_ = nullptr;   // window_attn's partials
    int32_t* cand_ids_ = nullptr;
    float* cand_lp_ = nullptr;
    int32_t *tok_ = nullptr, *ids_ = nullptr;
    float* conf_ = nullptr;
    int32_t *h_tok_ = nullptr, *h_ids_ = nullptr;   // pinned
    float* h_conf_ = nullptr;
};

}  // namespace strata::core
