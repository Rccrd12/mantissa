// include/strata/prefill/fused_experts.hpp - the prompt's routed experts on Strata's fused int8 kernels
// (third_party/strata_fused: Strata's moe_fused.cu and moe_fused_iq.cu, MIT, Niko1221 and the Strata contributors).
//
// What they do instead of MMQ (moe_mmq.hpp) for a layer of a native (GGUF) pack whose gate/up and down formats they
// cover (gate/up IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, Q4_K, Q5_K; downs of the same i-quants, IQ4_NL, Q2_0
// and the K-quants; never IQ1_M or a layer whose gate and up differ):
//   - the activations are rounded to int8 once per token (not once per routed row);
//   - the (token, k) pairs are grouped by expert on the GPU, so the host never waits for the routing;
//   - one launch reads a batch of experts where they already are (a cache slot or a ring slot: no gather), decodes
//     the i-quant blocks to int8 in shared memory and multiplies on the int8 tensor cores (mma.sync), SwiGLU and H's
//     int8 rounding in the gate/up epilogue, then down into the per-row outputs moe_combine reads.
// Compiled for one expert shape, n_embd 2048 and n_ff 512 (Qwen4-35B-A3B; Strata's q4_lite build, whose i-quant
// downs - IQ2_XXS..IQ3_S at n_ff 512 - this needs); any other shape keeps MMQ.  CUDA, compute capability 8.0 or newer.
// MANTISSA_PF_FUSED=0 keeps MMQ for every layer (the A/B).
#pragma once

#include <cstddef>
#include <cstdint>

namespace mfused {

constexpr int kEmbd = 2048, kFF = 512;   ///< the expert shape the kernels are compiled for
constexpr int kMaxBatch = 256;           ///< experts per launch

/// Experts [e0, e1) of one layer; blob[e - e0] is expert e's native blob on the device ([gate | up | down], GGUF
/// blocks, 2-byte aligned), read only when the expert has rows.
struct Batch {
    int e0 = 0, e1 = 0;
    const uint8_t* blob[kMaxBatch] = {};
};
/// A layer's native expert format (cpu::NativeFmt's fields the kernels read).
struct Geom {
    int gu_type = -1, d_type = -1;
    size_t gu_row = 0, d_row = 0;
    size_t up_off = 0, down_off = 0;
};

/// This build has the kernels.
bool built();
/// The kernels take a layer of this shape and these formats on the current device (and MANTISSA_PF_FUSED is not 0).
bool covers(int64_t n_embd, int64_t n_ff, int gu_type, int d_type);
/// Bytes of `rows` rows of `cols` values in the kernels' int8 form (80 bytes per 64 values).
size_t act_bytes(int64_t rows, int64_t cols);
/// Bytes of the grouping tables for `n` routed rows over `n_expert` experts.
size_t group_bytes(int64_t n, int n_expert);
/// x [rows][cols] FP32 -> `xa` (act_bytes(rows, cols)).
void quantize_act(const float* x, int64_t rows, int64_t cols, void* xa, void* stream);
/// The routing `ids` [n = tokens * k] -> the tables in `scratch` (group_bytes), `slot[i]` = the output row of pair i,
/// `src[row]` = its token.  On the GPU, no host sync.
void group(const int32_t* ids, int64_t n, int k, int n_expert, void* scratch, int32_t* slot, int32_t* src, void* stream);
/// The next experts() calls' down matrices are stored rotated (Gyro): their n_ff input's signs, on the device; null: plain.
/// A rotated gate/up wants x rotated before quantize_act.
void rotate_down(const float* signs);
/// The batch's products: gate/up from `xa` through `src`, SwiGLU, H as int8 into `ha` (act_bytes(n, n_ff)), down into
/// `dm` [n][n_embd] FP32 at the rows `group` gave.  `n`: the layer's routed rows (tokens * k).
void experts(const Batch& b, const Geom& g, int n_expert, int64_t n, const void* scratch, const void* xa,
             const int32_t* src, void* ha, float* dm, void* stream);

}  // namespace mfused
