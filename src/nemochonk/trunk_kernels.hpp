// trunk_kernels.hpp - the products of mantissa-nemochonk with the matrices that always stay on the GPU, for the 1 to 4 rows
// of a written token (kernels in trunk_kernels.cuh).  Every call queues on `stream`, a CUDA graph's capture included.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

struct CUstream_st;

namespace nemo {

constexpr int TRUNK_ROWS = 4;    // the most rows of activations
constexpr int TRUNK_MANY = 6;    // the most matrices in one launch
constexpr int Q6_K_LAID = 60;    // Q6_K with each row's codes first, then its scales, then its halves (trunk_lay_q6)
constexpr int Q6_K_TILES = 61, Q5_K_TILES = 62;   // trunk_lay_head's, for trunk_head alone

struct TrunkMat {
    const void* p = nullptr;   // [n_out][n_in], in GGUF order (type Q6_K_LAID: trunk_lay_q6's)
    int type = -1, n_in = 0, n_out = 0;
};
/// Whether the products below take a matrix: Q4_K, Q5_K, Q6_K, Q6_K_LAID, Q8_0, Q5_0, IQ1_S to IQ3_S or IQ4_XS, n_in a
/// multiple of 256, n_out of 4.
bool trunk_supported(int type, int n_in, int n_out);
/// Once, before the first call and outside a graph's capture: programmatic dependent launch on or off (it needs compute
/// capability 9.0: the RTX 50 series), and the tables of IQ1_S to IQ3_S in the card's memory (74 KB).
void trunk_init(bool pdl, int early = 0);
int trunk_early();   // (1: the matrices', 2: the experts' weights set out for the L2 while the kernel before ends)
/// Multiprocessors the launches from here on leave to a kernel that runs beside them (0: none).
void trunk_spare(int n);
int trunk_spared();
/// The tables trunk_init made, on the GPU (nullptr before it).
const uint32_t* trunk_iq_tables();

/// x [rows][n_in] rounded to int8 in groups of 32, q [rows][n_in], s [rows][n_in / 32] pairs of floats, both at a multiple
/// of 16 bytes.  relu2: (16 tanh(max(x, 0) / 16))^2 first.
void trunk_quant(const float* x, bool relu2, void* q, float* s, int n_in, int rows, CUstream_st* stream);
/// y [rows][n_out] = x w^T, of x rounded by trunk_quant.
void trunk_lin(const TrunkMat& w, const void* q, const float* s, float* y, int rows, CUstream_st* stream);
/// Up to 6 matrices with the same n_in and the same x (GGUF order only): one launch, and one more for each IQ1 to IQ3 format.
void trunk_lin_many(const TrunkMat* w, float* const* y, int n, const void* q, const float* s, int rows, CUstream_st* stream);

/// Q6_K rows with their codes, then their scales, then their halves, each row padded to 16 bytes: the bytes of n_out rows
/// from src, on the host.
size_t trunk_q6_bytes(int n_in, int n_out);
std::vector<uint8_t> trunk_lay_q6(const uint8_t* src, int n_in, int n_out, int threads);

/// The vocabulary's matrix read in two passes (trunk_head.cuh): y [rows][w.n_out], the scores trunk_lin gives for the best
/// `want` words of a row and a few more, -inf for the others (want = n_out: every score).  w: rows laid out by trunk_lay_head,
/// or the first of them; q, s: trunk_quant's; counts: trunk_head_counts() bytes on the GPU, zeroed once.
void trunk_head(const TrunkMat& w, const void* q, const float* s, int want, float* y, int rows, void* counts, CUstream_st* stream);
size_t trunk_head_counts();
/// The type a matrix of `type` has once trunk_lay_head has laid it out, as many bytes; -1: it doesn't.
int trunk_head_type(int type, int n_in, int n_out);
/// (words, if any: the row of src each of its rows is.)
std::vector<uint8_t> trunk_lay_head(const uint8_t* src, int type, int n_in, int n_out, int threads, const int* words = nullptr);
/// rows x n scores in that order to the vocabulary's: to[words[i]] = from[i], words on the GPU.
void trunk_head_words(const float* from, const int* words, float* to, int n, int rows, CUstream_st* stream);

/// The tables trunk_iq.cuh decodes IQ1_S to IQ3_S with (iq_tables.cpp).
std::vector<uint32_t> iq_tables();

}  // namespace nemo
