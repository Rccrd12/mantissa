// include/strata/kernels/dflash2.hpp - the kernels of the DFlash 2 block drafter (src/core/dflash2.cpp) that the engine
// had no form of: its heads' norm and rotary, its sliding-window attention over its own ring, the two-tap grouped
// dynamic convolution, SwiGLU, the head's top candidates and the candidate selector's path.  After Basalt's qwen4exp
// drafter (github.com/jesdga95/basalt, MIT: src/kernels/cuda/dense_ops.cu, gqa_attn.cu, logprobs.cu), written plainly:
// the drafter's rows are few (a block of 8) and its outputs are only proposals the model verifies.
#pragma once

#include <cstdint>

namespace strata::kernels::dflash2 {

/// Rows t = 0 .. T-1 at positions pos0 + t.  q [T][nh][hd] (null: keys and values only), k and v [T][nkv][hd] fp32.
/// Each q and k head is RMS-normed (q_norm / k_norm [hd]) and rotated NeoX-style over the whole head (pairs i and
/// i + hd/2, inverse frequency theta^(-2i/hd)); q goes to q_out [T][nh][hd], k and v to the fp16 rings
/// kc / vc [cap][nkv][hd] at cell (pos0 + t) % cap.  hd = 128.  `pos_dev` (device, may be null): pos0 is added to
/// *pos_dev, read when the kernel runs (a captured graph's position).
void qk_prepare(const float* q, const float* k, const float* v, const float* q_norm, const float* k_norm, float eps,
                float theta, int64_t pos0, int T, int nh, int nkv, float* q_out, uint16_t* kc, uint16_t* vc, int64_t cap,
                void* stream, const int32_t* pos_dev = nullptr);

/// Row t (position pos0 + t) of q [T][nh][hd] attends the ring's positions [max(0, pos0 + t - window + 1), hi_t),
/// hi_t = pos0 + t + 1 when causal, else pos0 + T; GQA (head h reads kv head h / (nh / nkv)), scale 1/sqrt(hd).
/// out [T][nh][hd].  At most window + T positions a row; hd = 128.  `pos_dev`: as qk_prepare's, and pos_dev[1] is the
/// first position the ring holds for this conversation (no row attends below it).
/// `scratch`: window_attn_scratch_floats(T, nh, window) floats on the device (the window is split in runs of 256 keys).
void window_attn(const float* q, const uint16_t* kc, const uint16_t* vc, int64_t pos0, int T, int nh, int nkv,
                 int64_t window, int64_t cap, bool causal, float* out, float* scratch, void* stream,
                 const int32_t* pos_dev = nullptr);
int64_t window_attn_scratch_floats(int T, int nh, int64_t window);

/// out[t][c] = (base[c] + dyn[t][c / group]) * x[t][c] + (t > 0 ? (base[H + c] + dyn[t][groups + c / group]) * x[t-1][c] : 0)
/// x, out [T][H]; base [2][H]; dyn rows ld_dyn floats apart.
void dyn_conv2(const float* x, const float* dyn, int64_t ld_dyn, const float* base, float* out, int64_t T, int64_t H,
               int group, void* stream);

/// The drafter's "output" tap: out[r][d] = the mean over the hc streams c of R[r][c][d] + bo[r][d] * 2 sigmoid(inj[r][c] / hc),
/// the layer's completed output with its pending FFN write (bo null: R as it is).  R rows R_ld floats apart, [hc][n_embd]
/// each; bo, inj and out rows bo_ld, inj_ld and out_ld apart.
void tap_mean(const float* R, int64_t R_ld, const float* bo, int64_t bo_ld, const float* inj, int64_t inj_ld, float* out,
              int64_t out_ld, int rows, int64_t n_embd, int hc, void* stream);

/// h = silu(g) * u, n values.
void swiglu(const float* g, const float* u, float* h, int64_t n, void* stream);

/// Each of `rows` rows of logits [rows][cols]: its `top` best columns (ties to the lower column) as token ids (map[col],
/// or col without a map) in ids [rows][top] and their log probabilities over the row's columns in lp [rows][top].
/// top <= 32.  `cols_dev` (device, may be null): only the first min(cols, *cols_dev) columns count (read when it runs).
void topk_logprobs(const float* logits, int rows, int cols, const int32_t* map, int top, int32_t* ids, float* lp,
                   void* stream, const int32_t* cols_dev = nullptr);

/// The candidate selector's path (DFlash 2): for positions 0 .. n-1 in turn, candidate k of row p scores
/// lp[p][k] + sum_r pred[prev][r] * h[p][r] * succ[id][r], prev the pick before it (*anchor first); the best is picked.
/// pred, succ: bf16 [vocab][rank] (may be mapped host memory); h fp32 [n][rank].  ids[n], conf[n] = the best score's
/// softmax share among the candidates.  rank a multiple of 32, at most 1024; top <= 32.
void candidate_path(const int32_t* cand_ids, const float* cand_lp, int top, const float* h, const uint16_t* pred,
                    const uint16_t* succ, int rank, const int32_t* anchor, int n, int32_t* ids, float* conf, void* stream);

}  // namespace strata::kernels::dflash2
