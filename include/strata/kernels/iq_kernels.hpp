// include/strata/kernels/iq_kernels.hpp - the i-quant formats (IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S,
// IQ4_NL) and Q2_0 on the GPU for the IQ1_S / IQ2_XS / IQ3_XXS model files.
//
// The block layouts, codebook grids and dot products are llama.cpp's (ggml-common.h, ggml-cuda/vecdotq.cuh,
// ggml-cuda/dequantize.cuh; MIT, see third_party/ggml/LICENSE and VERSION.txt), so a weight means exactly what it
// means in llama.cpp.  Activations are q8_1 (32 values, fp16 scale and fp16 sum), the llama.cpp CUDA contract.
#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>

namespace strata::kernels {

/// ggml type ids handled here.
bool iq_supported(int ggml_type) noexcept;
bool iq_dequant_plain(int ggml_type) noexcept;   // iq_dequant_f16 also takes these (Q4_0/1, Q5_1, Q8_0, Q2_K, MXFP4)
/// iq_supported() plus Q8_0, Q4_K, Q5_K, Q6_K and BF16: the types iq_dequant_f32 and iq_embed_rows read (a token
/// embedding in a K-quant, as unsloth's Qwen4 UD-IQ3_S / UD-IQ4_XS / UD-Q4_K_M store it, or in BF16, as ISTA-DASLab's
/// GSQ-RCO GGUFs do).  No MMVQ or FP16 path takes these.
bool embed_supported(int ggml_type) noexcept;
/// Bytes of one row of `n` values of `ggml_type` (n a multiple of the type's block).
size_t iq_row_bytes(int ggml_type, int64_t n) noexcept;

/// q8_1 blocks for `n_rows` rows of `n_cols` floats (n_cols a multiple of 32): y is n_rows * n_cols/32 blocks.
void quantize_q8_1_rows(const float* x, int64_t n_rows, int64_t n_cols, void* y, void* stream);

/// y[c][r] = W[r] . x[c] for `ncols` columns of q8_1 activations (x stride n_in/32 blocks per column).
void iq_mmvq(int ggml_type, const void* w, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream);
/// iq_mmvq for n matrices (n <= 16) of one column each in one launch: matrix i's weights at w[i] (host array of device
/// pointers), its column x_q8_1 + i * x_stride_blocks q8_1 blocks, its n_out outputs at y + i * n_out.  The same sums as
/// iq_mmvq with one column.  False (nothing launched) for a type it doesn't cover.
bool iq_mmvq_experts(int ggml_type, const void* const* w, int n, const void* x_q8_1, int x_stride_blocks, float* y,
                     int n_in, int n_out, void* stream);

/// Gyro's trellis types (tq_types.hpp): iq_mmvq, iq_mmvq_experts and iq_row_bytes take them.  Not in
/// iq_supported() or native_mmvq_supported(): their files store the rows rotated (strata/artifact/hadamard.hpp), so an
/// engine takes them only where it rotates the input.
bool tq_supported(int ggml_type) noexcept;
/// `n` weights of a trellis type (n a multiple of 128) as Q8_0 blocks at dst: the same int8 weights iq_mmvq multiplies,
/// for the products of many tokens on the MMQ kernels, which have no trellis type.
void tq_to_q8_0(int ggml_type, const void* w, void* dst, int64_t n, void* stream);

/// Rows of n values (a multiple of 128) rotated in place, the input such a file's matrix wants: each 128-value piece
/// times its signs (n of them, a row's), then the orthonormal Hadamard transform.
void rotate128(float* x, const float* signs, int n, int rows, void* stream);

/// quantize_q8_1_rows of the rows rotated (n_cols a multiple of 128; signs null: exactly quantize_q8_1_rows); x stays.
void rotate_quantize_q8_1_rows(const float* x, const float* signs, int64_t n_rows, int64_t n_cols, void* y, void* stream);

/// The current device's copy of a rotation's `n` signs, made on the first call for this host array and kept (null for
/// null).  That first call copies synchronously: an engine makes it before it launches anything that waits.
const float* rotation_signs(const float* host, int64_t n);

/// Dequantize `n` contiguous values (n a multiple of 256) to fp16 / fp32.
void iq_dequant_f16(int ggml_type, const void* src, int64_t n, uint16_t* dst, void* stream);
void iq_dequant_f32(int ggml_type, const void* src, int64_t n, float* dst, void* stream);
/// Rows `tokens[0..n_tok)` (device ids) of a GGUF embedding table (`row_bytes` per row; the table may be mapped
/// host memory) dequantized to fp32, `n_embd` per row (a multiple of 256).
void iq_embed_rows(int ggml_type, const void* table, size_t row_bytes, const int32_t* tokens, int64_t n_tok,
                   int64_t n_embd, float* out, void* stream);
/// One expert's gate and up matrices (n_ff rows of n_embd each) into the interleaved fp16 layout the prompt path
/// uses: row 2r = gate row r, row 2r+1 = up row r.
void iq_dequant_gu_f16(int ggml_type, const void* gate, const void* up, int64_t n_ff, int64_t n_embd, uint16_t* dst,
                       void* stream);

/// The grouped WMMA launches' by-value weight table (the Volta prompt experts, MANTISSA_PF_WMMA): expert e's gate/up
/// matrix at gu[e], its down matrix at dn[e].  The prompt path's group size (16) is the table's capacity.
constexpr int kGroupedWeightTableMax = 16;
struct GroupedWeightTable {
    const void* gu[kGroupedWeightTableMax] = {};
    const void* dn[kGroupedWeightTableMax] = {};
    int n = 0;
};

/// Y[r][0..n_out) = X[ids ? ids[r] : r][0..K) . W_e (expert e's matrix: `n_out` rows of `K` values of `ggml_type`,
/// expert e at W + e * expert_bytes, or at the by-value table's gu[e]/dn[e] when `indirect`) for the group's rows
/// [bounds[e], bounds[e+1]), r in [bounds[0], bounds[n_experts]).  FP16 activations (X, row stride `ldx` halves,
/// uint4-aligned), FP32 sums (Y, row stride `ldy` floats).  One grouped launch of FP16 tensor-core tiles over the
/// whole group, the weights dequantized into shared memory.  Volta (sm_70) and up; returns false when this device
/// or shape is not covered, having launched nothing.  `down` selects the table's dn half.
bool gemm_iq_f16_grouped(int ggml_type, const void* W, size_t expert_bytes, int n_out, int K, const void* X, int ldx,
                         const int32_t* bounds, int n_experts, int max_rows, float* Y, int ldy, void* stream,
                         const int32_t* ids = nullptr, const GroupedWeightTable* indirect = nullptr, bool down = false);

/// Whether device `dev` (an engine device index, as cudaGetDevice reports it) accepts the grouped WMMA launches at
/// all: its tensor-core capability and the shared-memory attributes the kernels need.  A caller deciding whether to
/// convert its activations for the products (a conversion the MMQ path would not need) probes once with this instead
/// of attempting a launch; `gemm_iq_f16_grouped` checks the same table per launch either way.
bool gemm_iq_f16_grouped_supported(int dev);

/// The layout of one native expert blob: [gate rows | up rows | down rows], raw GGUF blocks.
struct NativeExpertLayout {
    int gu_type = -1, d_type = -1;
    int64_t n_embd = 0, n_ff = 0;
    size_t gu_row = 0, d_row = 0;       // bytes per row
    size_t up_off = 0, down_off = 0;    // byte offsets inside the blob
    size_t bytes = 0;                   // the whole blob
    int u_type = -1;                    // the up rows' type: gu_type except on a mixed layer (gate:up in the pack)
    size_t u_row = 0;
    const float* h_signs = nullptr;     // (device) the down rows are stored rotated (Gyro): the signs of their n_ff inputs
};
NativeExpertLayout native_expert_layout(int gu_type, int d_type, int64_t n_embd, int64_t n_ff);
/// The same for a layer whose up rows have their own type (up_type == gu_type: exactly the call above).
NativeExpertLayout native_expert_layout(int gu_type, int up_type, int d_type, int64_t n_embd, int64_t n_ff);
/// iq_dequant_gu_f16 with the gate and the up rows of two types (a mixed layer).
void iq_dequant_gu_f16_mixed(int gate_type, int up_type, const void* gate, const void* up, int64_t n_ff,
                             int64_t n_embd, uint16_t* dst, void* stream);

/// Bytes of scratch `native_expert_grouped` needs for `cap_entries` entries.
size_t native_expert_scratch_bytes(int64_t cap_entries, int64_t n_ff);

/// Grouped experts in the native format: group g's blob at device address grp_ptr[g]; its entries
/// [grp_start[g], grp_start[g+1]) read token ent_tok[e]'s q8_1 activation (n_embd/32 blocks per token in x_q8_1)
/// and write row ent_dst[e] of `out` (n_embd floats).  Counts are read on the device.  swiglu_limit
/// = +infinity (default) keeps the plain unclamped silu*up; a finite limit is a clamped swiglu.
/// False (a line on stderr, nothing launched) when L.gu_type or L.d_type has no kernel - the i-quants,
/// Q2_0 and the K-quants Q2_K .. Q6_K have one in both roles; the caller reports it.  gelu: gelu(gate) * up in
/// ggml_gelu's tanh form instead of the swiglu (Gemma 4's experts; swiglu_limit is then not read).  grp_dptr: group
/// g's down rows at grp_dptr[g] instead of grp_ptr[g] + L.down_off (an expert read in place from mapped host memory,
/// whose gate/up and down are apart).
bool native_expert_grouped(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start,
                           const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups,
                           int64_t cap_entries, const void* x_q8_1, void* scratch, float* out, void* stream,
                           float swiglu_limit = std::numeric_limits<float>::infinity(), bool gelu = false,
                           const unsigned long long* grp_dptr = nullptr);

}  // namespace strata::kernels
