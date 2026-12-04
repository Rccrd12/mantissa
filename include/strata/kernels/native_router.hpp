#pragma once
#include <cstdint>

namespace strata::kernels {
// Configure before session capture. Existing graphs retain their selected kernels.
// This experiment is off by default and does not modify the legacy router.
void native_router_set_enabled(bool enabled);
bool native_router_enabled();

// Pinned CUDA topk-moe contract for ONE token, 512 experts, top 10, softmax,
// no selection bias, lower normalization clamp 2^-14, and scale 1.
// Reads 512 finite F32 logits; writes 10 I32 IDs and 10 F32 weights. Equal
// computed probabilities select the lower expert index. All spans must be
// four-byte aligned and outputs disjoint from each other and the input.
// Requires a nonnull ordered CUDA stream. No allocation or synchronization.
void native_router_top10(const float* logits, int32_t* ids, float* weights, void* stream);
/// n_tok rows at once (logits [n,512], ids/weights [n,10]); each row exactly as the single call.
void native_router_top10_multi(const float* logits, int32_t* ids, float* weights, int n_tok, void* stream);

/// The same contract at another expert count and top-k: (512, 10) for Qwen3.8-Flash-Next and (256, 8) for Qwen4
/// 35B-A3B are the instances; `native_router_supported` says whether a pair has one (the callers keep the generic
/// `router_top10` otherwise).  logits [n, n_expert], ids/weights [n, k].
bool native_router_supported(int64_t n_expert, int64_t k);
void native_router_topk(const float* logits, int32_t* ids, float* weights, int64_t n_expert, int64_t k, void* stream);
void native_router_topk_multi(const float* logits, int32_t* ids, float* weights, int n_tok, int64_t n_expert, int64_t k,
                              void* stream);
}
