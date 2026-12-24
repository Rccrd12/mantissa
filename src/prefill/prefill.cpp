// src/prefill/prefill.cpp - see include/strata/prefill/prefill.hpp.
#include "strata/prefill/prefill.hpp"
#include "strata/core/mtp.hpp"
#include "strata/core/picks_trace.hpp"
#include "strata/core/progress.hpp"
#include "strata/core/on_device.hpp"

#include "strata/core/layout.hpp"
#include "strata/kernels/cpu/expert.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/ple.hpp"
#include "strata/kernels/dflash2.hpp"
#include "strata/kernels/native_ple_postops.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/dequant_bf16.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/cvec.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_nvfp4.hpp"
#include "strata/core/layer.hpp"
#include "strata/core/native_head.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_prompt_attn.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/cpu/pool.hpp"
#include "strata/prefill/cpu_share.hpp"
#include "strata/prefill/failure.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/prefill/moe_mmq.hpp"
#include "strata/prefill/tile_groups.hpp"
#if defined(STRATA_PREFILL_FUSED)
#include "strata/prefill/fused_experts.hpp"
#endif
#include "strata/prefill/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <future>
#include <initializer_list>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

#ifndef STRATA_PREFILL_MMQ
// A build without the llama.cpp sources (no STRATA_NATIVE_EXPERTS): no MMQ, the FP16 expert path everywhere.
namespace strata::prefill::mmq {
bool built() { return false; }
bool supported(int) { return false; }
size_t matrix_bytes(int, int64_t, int64_t) { return 0; }
size_t q8_bytes(int64_t, int64_t) { return 0; }
void quantize(const float*, const int32_t*, void*, int, int64_t, int64_t, int64_t, void*) {}
Context::Context() {}
Context::~Context() {}
void Context::run(const Product&, void*) {}
void gather_native(const void*, const void*, size_t, const void*, size_t, void*, void*, void*) {}
void gather_strata_q2(const uint8_t*, void*, void*, void*) {}
void swiglu(const float*, float*, int64_t, int64_t, bool, void*) {}
void iota(int32_t*, int64_t, void*) {}
void bounds_one(int32_t*, int64_t, void*) {}
void quantize16(const uint16_t*, bool, void*, int, int64_t, int64_t, int64_t, void*) {}
bool set_whole_tiles(bool) { return false; }
bool whole_tiles() { return false; }
}  // namespace strata::prefill::mmq
#endif

namespace strata::prefill {
namespace {

using Clock = std::chrono::steady_clock;
constexpr float EPS = 1e-6f;
// The model's sizes, set from its geometry and the session's experts per token by set_geo() (init, bytes_needed):
// Qwen3.8-Flash-Next's below until then.  N/HC/D/LR: the residual (n_embd, 4 streams, hc_dim, hc_lr); K: experts a
// token; C/ZV/HV: the GDN conv channels, value width and value heads; FF/SFF: a routed / the shared expert's width;
// QH/QA/QF: the attention heads, their width (QH x 256) and the q|gate projection's (2 x QA).  One model a process.
int64_t N = 2560, HC = 4, D = N * HC, LR = 320, K = 10;
int64_t C = 10240, ZV = 6144, HV = 48;
int64_t FF = 640, SFF = 640, QH = 24, QA = 24 * 256, QF = 2 * 24 * 256;
bool set_geo(const core::ModelGeometry& g, int64_t k, std::string& err) {
    if (!set_geometry(g, err)) return false;   // (the kernels: kernels.hpp)
    if (k != 8 && k != 10) {
        err = "prefill: " + std::to_string(k) + " experts a token: the prompt kernels take 8 or 10";
        return false;
    }
    N = g.n_embd; HC = g.hc; D = g.hc_dim(); LR = g.hc_lr; K = k;
    C = g.ssm_conv_channels; ZV = g.ssm_value_dim; HV = g.ssm_v_heads;
    FF = g.n_ff; SFF = g.n_ff_shexp; QH = g.n_head; QA = g.n_head * g.head_dim; QF = 2 * QA;
    return true;
}
// plan v0.3 P6: staging holds the largest blob of the pack (a native pack's blobs differ per layer)
inline int64_t MAXBLOB() { return (int64_t) strata::kernels::cpu::expert_layout().max_blob; }
constexpr int STAGE = 8;           // host->device expert staging ring (chunks below STREAM_ALL_MIN)
// Step 3: from this chunk size on, every non-resident expert of every layer streams in a fixed order through a
// RING_MAX-slot ring (nearly all 512 are routed at such a chunk), so the copy engine keeps working through the
// attention halves instead of waiting for each layer's routing.
constexpr int RING_MAX = 512;           // the arrays; the ring itself is ring_slots()
// Below it a layer's experts are copied after its routing, only the picked ones, and the CPU lane may take some
// (set_cpu_pool).
constexpr int64_t STREAM_ALL_MIN = 2048;
double g_pinned_share = 1.0;
// The streamed ring: 384 slots when (nearly) every streamed expert is DMA'd from pinned RAM - measured on Q2_0,
// 8192-token chunks: 96 slots 1153 tok/s, 384 1294 (the next layer's experts arrive during its attention half) -
// and 96 when a large share goes through host copies (IQ3_S on 64 GB, a third unpinned: 96 slots 1216, 256 1070 -
// the host copies are the limit and the bigger ring only takes cache slots).  MANTISSA_PREFILL_RING overrides.
bool dg_wanted();
// With the direct groups (dg_wanted) and host copies the limit, 144: a group waits for its last expert, so a deeper
// ring keeps the copies ahead - an RTX 5070 Laptop (UD-IQ4_XS, 74% pinned, chunks of 6144 either way) read 16K / 32K
// tokens at 1,856 / 1,904 tok/s with 144 slots against 1,805 / 1,892 with 96 ('wait copy' 947 -> 309 ms at 32K);
// 192 lowered the auto chunk to 4096.
inline int ring_slots(size_t T) {
    const char* v = std::getenv("MANTISSA_PREFILL_RING");
    const int r = v ? std::atoi(v) : (g_pinned_share >= 0.9 ? 384 : dg_wanted() ? 144 : 96);
    const int big = r < 16 ? 16 : r > RING_MAX ? RING_MAX : r;
    return (int64_t) T >= STREAM_ALL_MIN ? big : STAGE;
}
// The ring's block: its slots plus room for the tails of the direct groups' buffers (one gate/up and one down tail
// for at most a group per 8 slots).  Counted the same way by `carve` and `bytes_needed`.
// A slot is MAXBLOB and the 256 bytes of slack every separate allocation had, in whole 256-byte units.
inline uint64_t slot_stride() { return ((uint64_t) MAXBLOB() + 256 + 255) & ~255ull; }
inline uint64_t ring_bytes(int ring) {
    return (uint64_t) ring * slot_stride() + 2ull * 4096ull * (uint64_t) (ring / 8 + 1);
}
// The direct groups' size: experts per MMQ launch on the streamed path (MANTISSA_PREFILL_GROUP, 8-64, default 16;
// the bounds table holds n_expert + 1 + (n_expert / 8) * 9 entries at most).
inline int dg_group() {
    static const int v = [] {
        const char* e = std::getenv("MANTISSA_PREFILL_GROUP");
        return e ? std::clamp(std::atoi(e), 8, 64) : 16;
    }();
    return v;
}
constexpr int DQ = 2;              // dequantized-expert ring (FP16 gate/up + down)

// F-1: MANTISSA_GR_UNFUSED=1 keeps the FP32 copy of the normalized rows (gr_norm + gr_mix), the A/B arm
inline bool gr_unfused() {
    static const bool v = [] { const char* e = std::getenv("MANTISSA_GR_UNFUSED"); return e && e[0] == '1'; }();
    return v;
}

// The hyper-connection read's up projection and its mix as one kernel (gr_upmix, Strata's STRATA_HC_UPMIX, on by default
// on NVIDIA there): the T x 4 n_embd FP32 `gated` is neither written nor read back.  On chunks of
// MANTISSA_HC_UPMIX_MIN_T (33) tokens or more: below that cuBLAS's up GEMM takes another kernel, rounding-level apart.
// MANTISSA_HC_UPMIX=0: the GEMM and gr_mix_r as before (the A/B; pf_hc_gdn_parity compares the two on the card).
inline bool hc_upmix() {
    static const bool v = [] { const char* e = std::getenv("MANTISSA_HC_UPMIX"); return e == nullptr || e[0] != '0'; }();
    return v;
}
inline int64_t hc_upmix_min_t() {
    static const int64_t v = [] { const char* e = std::getenv("MANTISSA_HC_UPMIX_MIN_T"); return e ? (int64_t) std::atoll(e) : (int64_t) 33; }();
    return v;
}

double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

// Either cudaMalloc (owned, freed with the object) or a bump allocation from a borrowed region; with no base and
// no region it only counts, which is how `bytes_needed` sizes the region.
struct Alloc {
    uint8_t* base = nullptr;
    uint64_t cap = 0, used = 0;
    bool count_only = false;
    std::vector<void*>* owned = nullptr;
    template <typename T> T* take(size_t n, bool& ok) {
        const uint64_t bytes = ((uint64_t) n * sizeof(T) + 256 + 255) & ~255ull;
        if (count_only) { used += bytes; return nullptr; }
        if (base != nullptr) {
            if (used + bytes > cap) { ok = false; return nullptr; }
            T* p = (T*) (base + used);
            used += bytes;
            return p;
        }
        void* p = nullptr;
        if (cudaMalloc(&p, bytes) != cudaSuccess) { ok = false; return nullptr; }
        owned->push_back(p);
        used += bytes;
        return (T*) p;
    }
};

}  // namespace

// Step 4 of the prompt-speed plan: the experts the arena could not pin (a third of the streamed ones on IQ3_S) are
// copied into pinned buffers by these threads, ahead of the launches.  Copied in line by the launching thread they
// left the GPU without queued work while each ~2 MB memcpy ran (~15 s of a 32K prompt on IQ3_S).  Job j - a layer's
// j-th unpinned expert, in launch order - lands in host buffer j % kRing, which is free again once the DMA of job
// j - kRing (recorded by the launching thread, `issued`) is done.
struct Stager {
    // D-5: the pinned ring's depth (MANTISSA_STAGER_RING, default 16) - how far the host copies can run ahead of the
    // DMAs of the unpinned experts' blobs
    int kRing = 16;
    // v1.1.32: `src` null = an expert a staging source assembles on demand (GgufExpertSource): copied by `from`
    struct Job { const uint8_t* src; size_t bytes; int32_t l = -1, e = -1; };
    core::ExpertSource* from = nullptr;
    std::vector<uint8_t*> buf;
    std::vector<char> pinned;
    std::vector<std::vector<uint8_t>> pageable;   // the fallback when no more RAM can be pinned
    std::vector<cudaEvent_t> dma_done;
    std::vector<Job> jobs;
    std::unique_ptr<std::atomic<int>[]> ready;
    size_t ready_cap = 0;
    // gen << 32 | n << 16 | next index: a claim is a CAS on the generation it woke for (a thread late from the
    // previous layer can never take a job of this one - the expert pool's issue #29 lesson)
    std::atomic<uint64_t> head{0};
    std::atomic<int> issued{0}, active{0};
    uint32_t gen = 0;
    bool quit = false;
    std::mutex mu;
    std::condition_variable cv;
    std::vector<std::thread> threads;
    int device = 0;

    bool init(size_t blob_bytes, int nthreads) {
        if (const char* v = std::getenv("MANTISSA_STAGER_RING")) kRing = std::clamp(std::atoi(v), 2, 256);
        buf.assign((size_t) kRing, nullptr);
        pinned.assign((size_t) kRing, 0);
        dma_done.assign((size_t) kRing, nullptr);
        pageable.resize(kRing);
        for (int i = 0; i < kRing; ++i) {
            pinned[i] = cudaHostAlloc((void**) &buf[i], blob_bytes, cudaHostAllocDefault) == cudaSuccess;
            if (!pinned[i]) {
                cudaGetLastError();
                pageable[(size_t) i].resize(blob_bytes);
                buf[i] = pageable[(size_t) i].data();
            }
            if (cudaEventCreateWithFlags(&dma_done[i], cudaEventDisableTiming) != cudaSuccess) return false;
        }
        cudaGetDevice(&device);
        for (int t = 0; t < nthreads; ++t) threads.emplace_back([this] { work(); });
        return true;
    }
    ~Stager() {
        finish();
        { std::lock_guard<std::mutex> lk(mu); quit = true; }
        cv.notify_all();
        for (auto& t : threads) t.join();
        for (int i = 0; i < kRing; ++i) {
            if (dma_done[i]) cudaEventDestroy(dma_done[i]);
            if (buf[i] && pinned[i]) cudaFreeHost(buf[i]);
        }
    }
    void work() {
        cudaSetDevice(device);
        uint32_t seen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return quit || gen != seen; });
                if (quit) return;
                seen = gen;
            }
            for (;;) {
                active.fetch_add(1, std::memory_order_acq_rel);
                const int j = claim(seen);
                if (j < 0) { active.fetch_sub(1, std::memory_order_acq_rel); break; }
                const int b = j % kRing;
                if (j >= kRing) {
                    while (issued.load(std::memory_order_acquire) <= j - kRing) std::this_thread::yield();
                    cudaEventSynchronize(dma_done[b]);
                }
                const Job& jb = jobs[(size_t) j];
                if (jb.src != nullptr) std::memcpy(buf[b], jb.src, jb.bytes);
                else if (from == nullptr || !from->copy_blob(jb.l, jb.e, buf[b])) std::memset(buf[b], 0, jb.bytes);
                ready[(size_t) j].store(1, std::memory_order_release);
                active.fetch_sub(1, std::memory_order_acq_rel);
            }
        }
    }
    int claim(uint32_t g) {
        uint64_t cur = head.load(std::memory_order_acquire);
        for (;;) {
            if ((uint32_t) (cur >> 32) != g) return -1;
            const int n = (int) ((cur >> 16) & 0xffff), j = (int) (cur & 0xffff);
            if (j >= n) return -1;
            if (head.compare_exchange_weak(cur, cur + 1, std::memory_order_acq_rel, std::memory_order_acquire)) return j;
        }
    }
    /// A layer's jobs; the previous layer's are finished (finish()).
    void start(std::vector<Job>&& js) {
        if (js.empty()) return;
        std::lock_guard<std::mutex> lk(mu);
        jobs = std::move(js);
        if (ready_cap < jobs.size()) {
            ready_cap = jobs.size() * 2;
            ready.reset(new std::atomic<int>[ready_cap]);
        }
        for (size_t i = 0; i < jobs.size(); ++i) ready[i].store(0, std::memory_order_relaxed);
        issued.store(0);
        ++gen;
        head.store((uint64_t) gen << 32 | (uint64_t) jobs.size() << 16, std::memory_order_release);
        cv.notify_all();
    }
    /// Job j's bytes, in a pinned buffer (waits for the copy).
    const uint8_t* wait(int j) {
        while (!ready[(size_t) j].load(std::memory_order_acquire)) std::this_thread::yield();
        return buf[j % kRing];
    }
    /// The launching thread queued job j's DMA on `copy`: its buffer is free once that is done.
    void issued_one(int j, cudaStream_t copy) {
        cudaEventRecord(dma_done[j % kRing], copy);
        issued.store(j + 1, std::memory_order_release);
    }
    /// No job is running after this (the end of a layer, or an early return in the middle of one).
    void finish() {
        head.store((uint64_t) gen << 32, std::memory_order_release);   // n = 0: nothing more to claim
        issued.store(1 << 30, std::memory_order_release);
        while (active.load(std::memory_order_acquire) != 0) std::this_thread::yield();
    }
};

struct Prefill::Impl {
    const core::WeightTable* wt = nullptr;
    const core::ModelGeometry* g = nullptr;
    core::SessionState* ss = nullptr;
    core::ExpertSource* src = nullptr;
    const core::ExpertCache* cache = nullptr;
    const int32_t* host_res = nullptr;
    int64_t T = 0, T_max = 0;
    bool borrowed = false;
    cudaStream_t cs = nullptr, copy = nullptr;
    Gemm gemm;
    std::vector<void*> owned;
    // chunk buffers
    float *emb = nullptr, *R = nullptr, *xn = nullptr, *lo = nullptr, *gated = nullptr, *inj = nullptr;
    float* grs = nullptr;                    // F-1: the hyper-connection read's row scales (T x 4)
    uint16_t *xn16 = nullptr, *lo16 = nullptr;
    float* mixed = nullptr;
    uint16_t *mixed_bf = nullptr, *mixed_h = nullptr;
    float* bo = nullptr;
    // GDN
    float *qkv = nullptr, *z = nullptr, *ab = nullptr, *gate = nullptr, *beta = nullptr, *hbuf = nullptr, *y = nullptr;
    uint16_t* y_h = nullptr;
    // QSA
    float *Kc = nullptr, *Vc = nullptr, *Qf = nullptr, *q = nullptr, *idx_raw = nullptr, *q_idx = nullptr, *attn = nullptr;
    uint16_t* attn_h = nullptr;
    int32_t* steps_dev = nullptr;
    std::vector<int32_t> steps_host;
    int32_t* sel_ids = nullptr;
    float* sel_scores = nullptr;          // [sel_batch, max_blocks]
    int64_t sel_batch = 256, max_blocks = 0;
    float* attn_scratch = nullptr;
    int64_t attn_batch = 32, cap = 0;
    // MoE
    float *logits = nullptr, *w = nullptr, *GU = nullptr, *Dm = nullptr, *sgate = nullptr, *sup = nullptr,
          *shared = nullptr, *sg = nullptr;
    int32_t *ids = nullptr, *slot_dev = nullptr, *src_dev = nullptr;
    uint16_t *Xs = nullptr, *Hh = nullptr, *sh_h = nullptr;
    size_t gu_floats = 0, h_floats = 0;   // GU's and (MMQ) H's sizes, for the NaN check
    // step 2b (MMQ): the activations quantized per layer, H in FP32 and its group's quantized rows, the identity
    // row map, the group bounds, the group buffers of gathered experts
    void *Xq = nullptr, *Hq = nullptr;
    float* H = nullptr;
    int32_t *ids_identity = nullptr, *bounds_dev = nullptr;
    int32_t* dense_bounds = nullptr;          // MANTISSA_PF_DENSE_MMQ: one product's bounds (dense_mmq)
    uint8_t *grp_gu = nullptr, *grp_d = nullptr;
    std::vector<int32_t> bounds_host;
    std::unique_ptr<mmq::Context> mmq_ctx;
    std::vector<int32_t> ids_host, slot_host, src_host, cnt, off;
    // The grouping tables in mapped pinned memory, [ids | slot | src] of T_max * K each, then the MMQ bounds: kernels
    // read and write them in place.  A cudaMemcpyAsync of them queues behind the expert blobs the copy stream already
    // holds (up to `ring` of them, ~70 us each), and the GPU idles meanwhile - measured 4.2 s of a 128K prompt's
    // 70 s at the default ring, 0.7 s with a 16-slot one.  MANTISSA_GROUP_COPY=1: the copies (the A/B arm).
    int32_t* grp_host = nullptr;
    int32_t* grp_dev = nullptr;          // its device alias
    size_t grp_n = 0, grp_tk = 0;        // int32s allocated; T_max * K (the offset of slot, and of src past it)
    int32_t* picks_host = nullptr;       // Prefill::picks: the experts of a chunk's last tokens, kPromptTokens * K a layer (pinned)
    uint16_t* dq_gu[DQ] = {};
    uint16_t* dq_d[DQ] = {};
    uint8_t* stage_dev[RING_MAX] = {};
    int ring = STAGE;                        // the slots of this layout's ring (ring_slots)
    uint8_t* ring_block = nullptr;           // the ring's memory, one block (ring_bytes): its slots, or the groups below
    // The direct groups (dg_wanted): the ring's block as dg_n buffers of dg_size experts in MMQ's layout, the gate/up
    // matrices then (at dg_gu_bytes) the down ones; a streamed expert is copied from the host straight to its place.
    int dg_n = 0, dg_size = 0;               // dg_n 0: this layout streams through the slots (the per-expert gather)
    uint64_t dg_stride = 0, dg_gu_bytes = 0;
    bool dg_live[RING_MAX] = {};             // the buffer's `used` event has been recorded (an earlier chunk's included)
    bool last_dg = false;                    // the previous chunk ran the direct groups (the ring's block is shared)
    std::unique_ptr<Stager> stager;          // the unpinned experts' host copies (step 4)
    cudaEvent_t copied[RING_MAX] = {}, used[RING_MAX] = {};
    bool stage_live[RING_MAX] = {};
    // PLE
    float* ple_emb = nullptr;
    std::vector<float> ple_pageable[2];      // the fallback when no more RAM can be pinned
    float* ple_emb_host[2] = {};             // pinned, double-buffered: the next chunk's rows are read while this
    cudaEvent_t ple_copied[2] = {};          // one runs; the event marks that buffer's upload done
    std::vector<uint32_t> ple_rows[2];
    float* ple_norm = nullptr;
    uint8_t* region = nullptr;               // the attention/MoE scratch region (idle while the PLE block runs)
    uint64_t region_bytes = 0;
    PrefillStats* stats = nullptr;
    // KV streaming: one layer's whole K/V, staged from the host copy per layer and chunk (identity layout)
    strata::kernels::KvHostPools stage;
    int32_t* ident_table = nullptr;
    // layer split: the device, and the hand-off to the next stage (two pinned chunk buffers, used in turn)
    int device = -1;
    float* hand[2] = {};
    // the next stage's read of the last chunk handed on (it runs on a thread while this stage reads the next chunk),
    // and which of the two hand-off buffers the next chunk goes to.  They outlive a `run` call: a stage that is
    // called once per chunk by the stage before it hands its chunk on and returns, so every stage of the chain
    // works on a different chunk at the same time.
    std::future<bool> next_run;
    std::string next_err;
    int hand_buf = 0;
    // C-4: the chunk's token ids on the device, for one batched embedding gather
    int32_t* tok_dev = nullptr;
    std::vector<int32_t> tok_host;
    // the CPU lane's share of a short chunk's missing experts (cpu_share.hpp): the layer's experts' input and the
    // lane's rows in pinned memory, their copies' events, and the two that time the GPU's part (read a layer later)
    struct Share {
        bool off = false;                    // a buffer the host could not give: every expert on the GPU from then on
        float *x = nullptr, *rows = nullptr;
        size_t x_n = 0, rows_n = 0;          // floats
        cudaEvent_t x_ready = nullptr, x_done = nullptr, rows_done = nullptr, t0 = nullptr, t1 = nullptr;
        int64_t timed = 0;                   // the missing experts between t0 and t1 (0: no reading pending)
        double timed_mb = 0;
        cpu_share::Meter meter;
        double gpu_ms = 0, cpu_ms = 0;       // MANTISSA_PREFILL_TIMING: this run's two sides, and their experts
        int64_t gpu_n = 0, cpu_n = 0;
        std::vector<char> on;                // per expert: the lane computes it
        std::vector<const uint8_t*> blob;
        std::vector<int32_t> toks;           // the tokens the lane's experts read
        std::vector<char> tok_on;
        std::vector<uint8_t> nact;           // their activations (kNativeActBytes each, by token)
        std::vector<strata::kernels::cpu::ActQ> actq;   // ...a Q2_0 layer's
        std::vector<strata::kernels::cpu::ExpertJobMulti> jobs;
        cpu_share::Helper helper;            // (last: it stops first)
    } share;
    bool share_ready(int64_t T, int64_t rows_layer);
    void lane_experts(strata::kernels::cpu::ExpertPool& pool, const strata::kernels::cpu::NativeFmt& f, const int32_t* src_rows,
                      int64_t rows_gpu);
};

// The pinned buffers of a chunk of T tokens and the events, once.
bool Prefill::Impl::share_ready(int64_t T, int64_t rows_layer) {
    Share& h = share;
    if (h.off) return false;
    const auto grow = [](float*& p, size_t& n, size_t want) {
        if (n >= want) return true;
        if (p != nullptr) cudaFreeHost(p);
        p = nullptr;
        n = 0;
        if (cudaHostAlloc((void**) &p, want * sizeof(float), cudaHostAllocDefault) != cudaSuccess) return false;
        n = want;
        return true;
    };
    const bool first = h.x_ready == nullptr;
    const unsigned plain = cudaEventDisableTiming;
    const bool ok = (!first || (cudaEventCreateWithFlags(&h.x_ready, plain) == cudaSuccess &&
                                cudaEventCreateWithFlags(&h.x_done, plain) == cudaSuccess &&
                                cudaEventCreateWithFlags(&h.rows_done, plain) == cudaSuccess &&
                                cudaEventCreate(&h.t0) == cudaSuccess && cudaEventCreate(&h.t1) == cudaSuccess)) &&
                    grow(h.x, h.x_n, (size_t) (T * N)) && grow(h.rows, h.rows_n, (size_t) (rows_layer * N));
    if (!ok) {
        cudaGetLastError();
        h.off = true;
        std::fprintf(stderr, "prefill: no pinned memory for the CPU's share of short prompts: the GPU reads them alone\n");
    }
    return ok;
}
// The layer's experts marked in share.on, on the lane's threads (share.helper's thread is the lane's host): the
// activations of the tokens they read, then every expert as decode computes it, up to MAXT rows a job.  `src_rows`: the
// token of each row of Dm; the lane's rows are the ones from `rows_gpu` on and go to share.rows.
void Prefill::Impl::lane_experts(strata::kernels::cpu::ExpertPool& pool, const strata::kernels::cpu::NativeFmt& f,
                                 const int32_t* src_rows, int64_t rows_gpu) {
    namespace cpu = strata::kernels::cpu;
    Share& h = share;
    const bool q2 = f.gu_type == 42 && cpu::q2_own_kernels();   // (a Q2_0 layer's own activations, as decode's)
    h.tok_on.assign((size_t) T, 0);
    h.toks.clear();
    h.jobs.clear();
    for (size_t e = 0; e < h.on.size(); ++e)
        for (int32_t r = 0; h.on[e] && r < cnt[e]; ++r) {
            const int32_t t = src_rows[off[e] + r];
            if (!h.tok_on[(size_t) t]) { h.tok_on[(size_t) t] = 1; h.toks.push_back(t); }
        }
    if (q2 && h.actq.size() < (size_t) T) h.actq.resize((size_t) T);
    if (!q2 && h.nact.size() < (size_t) T * cpu::kNativeActBytes) h.nact.resize((size_t) T * cpu::kNativeActBytes);
    struct Quant { Share* h; const cpu::NativeFmt* f; bool q2; } quant{&h, &f, q2};
    constexpr int PER = 8;   // tokens an item (about 3 us each)
    pool.run_items((int) ((h.toks.size() + PER - 1) / PER), [](void* p, int i) {
        const Quant& q = *(const Quant*) p;
        for (size_t j = (size_t) i * PER; j < std::min(q.h->toks.size(), ((size_t) i + 1) * PER); ++j) {
            const size_t t = (size_t) q.h->toks[j];
            const float* x = q.h->x + t * (size_t) N;
            if (q.q2) cpu::act_quant_any(x, (int) N, q.h->actq[t]);
            else cpu::native_quant_act(*q.f, x, q.h->nact.data() + t * cpu::kNativeActBytes);
        }
    }, &quant);
    for (size_t e = 0; e < h.on.size(); ++e)
        for (int32_t r = 0; h.on[e] && r < cnt[e]; r += cpu::MAXT) {
            cpu::ExpertJobMulti j;
            j.blob = h.blob[e];
            j.nt = std::min<int>(cpu::MAXT, cnt[e] - r);
            for (int k = 0; k < j.nt; ++k) {
                const int64_t row = (int64_t) off[e] + r + k;
                const size_t t = (size_t) src_rows[row];
                if (q2) j.act[k] = &h.actq[t];
                else j.nact[k] = h.nact.data() + t * cpu::kNativeActBytes;
                j.out[k] = h.rows + (size_t) (row - rows_gpu) * (size_t) N;
            }
            h.jobs.push_back(j);
        }
    pool.run_split_multi_native(f, h.jobs.data(), (int) h.jobs.size());
}

namespace {
// the staging pool of a streamed session: every page of one layer (same sequence in init and bytes_needed)
// MANTISSA_KV_STAGE_OWN (A/B only): the staging pool gets its own allocation instead of borrowed expert slots, so a
// streamed run lends the prompt path exactly the slots a resident one does (a lent expert runs on the CPU, which
// rounds differently: without this an A/B compares two expert placements as well as two KV placements)
bool stage_own() { static const bool v = std::getenv("MANTISSA_KV_STAGE_OWN") != nullptr; return v; }
void take_stage(Alloc& o_borrowed, const core::SessionState& ss, const strata::kernels::QsaShapes& s,
                strata::kernels::KvHostPools& st, bool& ok) {
    const core::QsaState& q0 = ss.qsa_states[0];
    if (q0.kv_mode != 1) return;
    if (stage_own() && o_borrowed.count_only) return;
    Alloc own;
    own.owned = o_borrowed.owned;
    Alloc& o = stage_own() ? own : o_borrowed;
    const size_t rows = (size_t) q0.n_pages * s.n_head_kv * s.page_size;
    if (q0.kv_q4) {
        st.k_q4 = o.take<uint8_t>(rows * strata::kernels::kv_q4_bytes_per_head((int) s.head_dim), ok);
        st.v_q4 = o.take<uint8_t>(rows * strata::kernels::kv_q4_bytes_per_head((int) s.head_dim), ok);
    } else if (q0.kv_int8) {
        st.k_q = o.take<int8_t>(rows * s.head_dim, ok);
        st.v_q = o.take<int8_t>(rows * s.head_dim, ok);
        st.k_scale = o.take<uint16_t>(rows * (s.head_dim / 64), ok);
        st.v_scale = o.take<uint16_t>(rows * (s.head_dim / 64), ok);
    } else {
        st.k_pool = o.take<uint16_t>(rows * s.head_dim, ok);
        st.v_pool = o.take<uint16_t>(rows * s.head_dim, ok);
    }
}
strata::kernels::QsaAttnPools pools_of(const strata::kernels::KvHostPools& h, const int32_t* table, bool nvfp4) {
    strata::kernels::QsaAttnPools p;
    p.k_pool = h.k_pool; p.v_pool = h.v_pool; p.k_q = h.k_q; p.v_q = h.v_q; p.k_scale = h.k_scale; p.v_scale = h.v_scale;
    p.k_q4 = h.k_q4; p.v_q4 = h.v_q4;
    p.q4_nvfp4 = nvfp4 && h.k_q4 != nullptr;   // the q4 rows hold NVFP4 (kv_nvfp4.hpp)
    p.page_table = table;
    return p;
}
}  // namespace

Prefill::Prefill() : impl_(new Impl) {}
Prefill::~Prefill() {
    if (!impl_) return;
    impl_->share.helper.wait();
    if (impl_->cs) cudaStreamSynchronize(impl_->cs);
    if (impl_->copy) cudaStreamSynchronize(impl_->copy);
    for (int i = 0; i < RING_MAX; ++i) {
        if (impl_->copied[i]) cudaEventDestroy(impl_->copied[i]);
        if (impl_->used[i]) cudaEventDestroy(impl_->used[i]);
    }
    for (int b = 0; b < 2; ++b) {
        if (impl_->hand[b]) cudaFreeHost(impl_->hand[b]);
        if (impl_->ple_copied[b]) cudaEventDestroy(impl_->ple_copied[b]);
        if (impl_->ple_emb_host[b] && impl_->ple_pageable[b].empty()) cudaFreeHost(impl_->ple_emb_host[b]);
    }
    if (impl_->copy) cudaStreamDestroy(impl_->copy);
    if (impl_->grp_host) cudaFreeHost(impl_->grp_host);
    if (impl_->picks_host) cudaFreeHost(impl_->picks_host);
    for (float* p : {impl_->share.x, impl_->share.rows}) if (p) cudaFreeHost(p);
    for (cudaEvent_t e : {impl_->share.x_ready, impl_->share.x_done, impl_->share.rows_done, impl_->share.t0, impl_->share.t1})
        if (e) cudaEventDestroy(e);
    for (void* p : impl_->owned) cudaFree(p);
}

namespace {
constexpr int64_t GEMM_SCRATCH = 32ll << 20;        // FP16 elements for the largest dequantized dense weight
constexpr size_t GEMM_WS = 32u << 20;               // cuBLAS workspace

// THE ATTENTION HALF AND THE MoE HALF SHARE THEIR BUFFERS.  A layer runs its attention (GDN or QSA), writes it back
// into the residual, and only then its MoE, so the three sets of scratch are never live at once: one region the size
// of the largest holds them all.  That is ~260 KB of the ~680 KB a prompt token cost - which is what lets a chunk
// grow (every expert is streamed once per chunk, so a bigger chunk streams fewer bytes per token).  The sizes are
// counted with the same `take` sequence `init` uses; a mismatch makes `init` fail with "do not fit", never overlap.
uint64_t gdn_set_bytes(size_t T) {
    Alloc a; a.count_only = true; bool ok = true;
    a.take<float>(T * C, ok); a.take<float>(T * ZV, ok); a.take<float>(T * 2 * HV, ok); a.take<float>(T * HV, ok);
    a.take<float>(T * HV, ok); a.take<float>(T * C, ok); a.take<float>(T * ZV, ok); a.take<uint16_t>(T * ZV, ok);
    return a.used;
}
uint64_t qsa_set_bytes(size_t T, int64_t cap, int64_t max_blocks, int64_t sel_batch, int64_t attn_batch,
                       const strata::kernels::QsaShapes& s) {
    Alloc a; a.count_only = true; bool ok = true;
    a.take<float>(T * 512, ok); a.take<float>(T * 512, ok); a.take<float>(T * QF, ok); a.take<float>(T * QA, ok);
    a.take<float>(T * 128, ok); a.take<float>(T * 512, ok); a.take<float>(T * QA, ok); a.take<uint16_t>(T * QA, ok);
    a.take<int32_t>(T * (size_t) cap, ok);
    a.take<float>((size_t) sel_batch * (size_t) max_blocks, ok);
    a.take<float>((size_t) attn_batch * strata::kernels::qsa_decode_attn_scratch_floats(cap, s), ok);
    return a.used;
}
// Step 2b: which layers' experts go through MMQ (both weight types covered; the Strata Q2_0 pack always - its blob
// is converted to GGUF Q2_0 blocks on the gather), whether any layer keeps the FP16 path (IQ1_M), and the largest
// gate/up and down matrices a group buffer slot holds.  MANTISSA_PREFILL_MMQ=0: the FP16 path everywhere (the A/B).
// The tiles of a launch over n experts as wide as suits them all, not the busiest alone (tile_groups.hpp)
int tile_of(const int* rows, int n) { return n > 0 ? tiles::width(rows, n) : 0; }
constexpr int MMQ_GROUP = 16;                  // experts per MMQ launch (the gather is per expert, as blobs arrive)
// MMQ reads up to one 256-value tile past a matrix's last row when the row length is not a multiple of it (the down
// product: 640 values).  Those bytes meet zero activations, which is harmless only if they decode to finite numbers -
// llama.cpp zero-pads after every tensor, and so does a group buffer: this many zeroed bytes follow its last expert.
constexpr size_t MMQ_TAIL = 4096;
// the id table carries readable entries after its T * K: MMQ reads whole tiles of ids past the last row (see IDS_PAD)
constexpr size_t MMQ_IDS_PAD = (size_t) mmq::IDS_PAD;
// Gyro's trellis types have no MMQ kernels: the gather writes such a matrix as Q8_0, the same int8 weights
int mmq_type(int t) { return strata::kernels::tq_supported(t) ? 8 : t; }   // 8: GGML_TYPE_Q8_0
struct MmqPlan {
    bool any = false, fallback = true;
    std::vector<char> layer;                   // per layer: MMQ
    size_t gu_max = 0, d_max = 0;
};
const MmqPlan& mmq_plan() {
    static const MmqPlan plan = [] {
        MmqPlan p;
        const auto& lay = strata::kernels::cpu::expert_layout();
        const char* env = std::getenv("MANTISSA_PREFILL_MMQ");
        const bool on = mmq::built() && (env == nullptr || std::atoi(env) != 0);
        const int64_t layers = lay.native ? (int64_t) lay.fmt.size() : lay.n_layers;
        p.layer.assign((size_t) std::max<int64_t>(layers, 0), 0);
        p.fallback = !on || layers <= 0;
        for (int64_t l = 0; on && l < layers; ++l) {
            const int gt = lay.native ? mmq_type(lay.fmt[(size_t) l].gu_type) : 42, dt = lay.native ? mmq_type(lay.fmt[(size_t) l].d_type) : 42;
            // (+ Q5_0 here only: unsloth's Qwen3.8 UD-IQ2_XS keeps blk.4's routed down experts in it; mmq::supported()
            //  leaves it out, so the prompt path takes the same route as before for every pack)
            const auto ok = [](int t) { return mmq::supported(t) || t == 6; };   // 6: GGML_TYPE_Q5_0
            if (!ok(gt) || !ok(dt)) { p.fallback = true; continue; }
            // a mixed layer (gate and up of two types: one MMQ product cannot read both) takes the FP16 route
            // (two trellis types both become Q8_0)
            if (lay.native && lay.fmt[(size_t) l].mixed() && !(strata::kernels::tq_supported(lay.fmt[(size_t) l].gu_type) &&
                                                               strata::kernels::tq_supported(lay.fmt[(size_t) l].u_type))) { p.fallback = true; continue; }
            p.layer[(size_t) l] = 1;
            p.any = true;
            p.gu_max = std::max(p.gu_max, mmq::matrix_bytes(gt, 2 * FF, N));
            p.d_max = std::max(p.d_max, mmq::matrix_bytes(dt, N, FF));
        }
        return p;
    }();
    return plan;
}
// The Volta grouped-WMMA prompt experts (MANTISSA_PF_WMMA): requested, this pack's layers all in the kernel's format
// set (gate/up IQ3_XXS / IQ3_S / IQ2_S / IQ4_XS, down IQ4_NL / Q2_0 - the 640-column down needs a block size that
// divides it), and the current device strict Volta (sm_70).  When on, the MoE products skip the q8_1 quantization:
// the activations stay FP16 (mixed_h, gathered by src; H reused as FP16), so Xq and Hq are not sized and H is a
// view of xn16 (T * D uint16 >= T * 640).
bool wmma_buffers() {
    static const bool covered = [] {
        const char* e = std::getenv("MANTISSA_PF_WMMA");
        if (!e || std::atoi(e) == 0 || !mmq_plan().any || mmq_plan().fallback) return false;
        const auto& lay = strata::kernels::cpu::expert_layout();
        if (!lay.native || lay.fmt.empty()) return false;
        for (const auto& f : lay.fmt)
            if ((f.gu_type != 18 && f.gu_type != 21 && f.gu_type != 22 && f.gu_type != 23) ||
                (f.d_type != 20 && f.d_type != 42)) return false;
        return true;
    }();
    if (!covered) return false;
    static thread_local int cached_device = -1;
    static thread_local bool volta = false;
    int device = -1;
    if (cudaGetDevice(&device) != cudaSuccess) return false;
    if (device != cached_device) {
        int major = 0, minor = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess) return false;
        volta = major == 7 && minor == 0;
        cached_device = device;
        if (volta) std::fprintf(stderr, "prefill: Volta grouped-WMMA prompt experts on (CUDA%d)\n", device);
    }
    return volta;
}
// The layers whose routed experts take Strata's fused int8 kernels (fused_experts.hpp) on the streamed walk: a native
// pack's layer of the kernels' shape whose gate/up and down formats they cover on this card (never IQ1_M, never a
// mixed layer), with MMQ's buffers sized (they hold the kernels' data).  MANTISSA_PF_FUSED=0: none (MMQ, the A/B).
// Asked first from Prefill::init, on the prompt path's device.
const std::vector<char>& fused_plan() {
    static const std::vector<char> plan = [] {
        const auto& lay = strata::kernels::cpu::expert_layout();
        std::vector<char> p(lay.native ? lay.fmt.size() : 0, 0);
#if defined(STRATA_PREFILL_FUSED)
        if (!mmq_plan().any || wmma_buffers()) return p;
        for (size_t l = 0; l < p.size(); ++l) {
            const auto& f = lay.fmt[l];
            // (a rotated layer only of the trellis types: the kernels rotate H for no others)
            p[l] = !f.mixed() && (!f.rotated() || (strata::kernels::tq_supported(f.gu_type) && strata::kernels::tq_supported(f.d_type))) &&
                   f.n_embd == N && f.n_ff == FF && mfused::covers(f.n_embd, f.n_ff, f.gu_type, f.d_type);
        }
#endif
        return p;
    }();
    return plan;
}
bool fused_layer(int64_t l) { return l >= 0 && (size_t) l < fused_plan().size() && fused_plan()[(size_t) l] != 0; }
bool fused_any() {
    for (char c : fused_plan()) if (c) return true;
    return false;
}
// The direct groups: on the streamed path (chunks of STREAM_ALL_MIN tokens or more), each MMQ launch reads a group
// of dg_group() consecutive expert ids from a buffer the copy stream fills straight from the host, gate/up and down
// each where MMQ looks for them - instead of a ring slot per expert and a device copy of every blob into the group
// buffer (the 'dequant' phase: 2.2 s of a 32K prompt's 18 s on an RTX 5070 Laptop, UD-IQ4_XS).  Every layer must be
// on MMQ in one GGUF-native format pair whose blob is [gate | up | down] as MMQ reads it, with rows of whole 256-value
// tiles (MMQ then reads nothing past an expert's matrix, so a group's unused places can hold anything).
// MANTISSA_PREFILL_DIRECT=0: the slots and the gather (the A/B arm).
bool dg_wanted() {
    static const bool fmt_ok = [] {
        const char* e = std::getenv("MANTISSA_PREFILL_DIRECT");
        if (e && std::atoi(e) == 0) return false;
        // (the fused kernels read each expert from a ring slot, which the direct groups' buffers replace)
        if (fused_any()) return false;
        const MmqPlan& mp = mmq_plan();
        const auto& lay = strata::kernels::cpu::expert_layout();
        if (!mp.any || mp.fallback || !lay.native || lay.fmt.empty() || N % 256 != 0 || FF % 256 != 0) return false;
        for (const auto& f : lay.fmt) {
            if (f.mixed() || f.n_embd != N || f.n_ff != FF) return false;
            if (f.rotated() || mmq_type(f.gu_type) != f.gu_type || mmq_type(f.d_type) != f.d_type) return false;   // (Gyro: the gather converts)
            if (f.down_off != mmq::matrix_bytes(f.gu_type, 2 * FF, N) ||
                f.bytes - f.down_off != mmq::matrix_bytes(f.d_type, N, FF)) return false;
        }
        return true;
    }();
    return fmt_ok && !wmma_buffers();
}
// Every layer MMQ would take runs Strata's fused kernels at a streamed chunk (fused_plan): MMQ's buffers then serve only a
// chunk under STREAM_ALL_MIN (a short last one), and the fused kernels' own data (int8 activations a token, int8 H a
// routed row) is far smaller than MMQ's q8_1 rows a routed row and FP32 H - what lets the chunk grow.  One CUDA device
// only: fused_plan is asked on the prompt path's device, and with one card the sizing (bytes_needed, before init) and
// init ask the same one.  MANTISSA_PREFILL_FUSED_BUFS=0: MMQ's sizes at every chunk (the A/B).
bool fused_bufs(size_t T) {
#if defined(STRATA_PREFILL_FUSED)
    static const bool on = [] {
        const char* e = std::getenv("MANTISSA_PREFILL_FUSED_BUFS");
        if (e != nullptr && e[0] == '0') return false;
        int n = 0;
        if (cudaGetDeviceCount(&n) != cudaSuccess || n != 1) { cudaGetLastError(); return false; }
        const MmqPlan& mp = mmq_plan();
        if (!mp.any || wmma_buffers() || dg_wanted()) return false;
        for (size_t l = 0; l < mp.layer.size(); ++l)
            if (mp.layer[l] && !fused_layer((int64_t) l)) return false;
        return true;
    }();
    return on && (int64_t) T >= STREAM_ALL_MIN;
#else
    (void) T;
    return false;
#endif
}
struct MmqBufs { size_t xq, h_floats, hq; };
MmqBufs mmq_bufs(size_t T) {
    if (!fused_bufs(T))
        return {mmq::q8_bytes((int64_t) (T * K), N), T * K * FF, mmq::q8_bytes((int64_t) (T * K), FF)};
#if defined(STRATA_PREFILL_FUSED)
    const size_t qt = (size_t) STREAM_ALL_MIN - 1;   // MMQ's rows: a chunk under STREAM_ALL_MIN
    return {std::max(mmq::q8_bytes((int64_t) (qt * K), N), mfused::act_bytes((int64_t) T, N)),
            std::max(qt * K * FF, (mfused::act_bytes((int64_t) (T * K), FF) + 3) / 4),
            mmq::q8_bytes((int64_t) (qt * K), FF)};
#else
    return {0, 0, 0};
#endif
}
// GU, in floats: the FP16 fallback's gate/up of ONE expert (it gathers, multiplies and frees its rows expert by
// expert: at most a row a token), MMQ's and the WMMA path's of the layer's routed rows (MMQ only under
// STREAM_ALL_MIN when the fused kernels take the streamed chunks), and the fused kernels' grouping tables.
size_t gu_floats(size_t T, int64_t n_expert) {
    const MmqPlan& mp = mmq_plan();
    size_t f = mp.fallback ? T * 2 * FF : 0;
    if (mp.any) f = std::max(f, (fused_bufs(T) ? (size_t) (STREAM_ALL_MIN - 1) : T) * K * 2 * FF);
#if defined(STRATA_PREFILL_FUSED)
    if (fused_any()) f = std::max(f, (mfused::group_bytes((int64_t) (T * K), (int) n_expert) + 3) / 4);
#else
    (void) n_expert;
#endif
    return f;
}
uint64_t moe_set_bytes(size_t T, int64_t n_expert) {
    const MmqPlan& mp = mmq_plan();
    const bool wmma = wmma_buffers();
    // (the WMMA path's H is a view of xn16: T * D uint16 must cover T * K * FF floats - init refuses it otherwise)
    Alloc a; a.count_only = true; bool ok = true;
    a.take<float>(T * n_expert, ok); a.take<float>(T * K, ok); a.take<int32_t>(T * K, ok); a.take<int32_t>(T * K, ok);
    a.take<int32_t>(T * K, ok);
    if (mp.fallback) a.take<uint16_t>(T * N, ok);
    a.take<float>(gu_floats(T, n_expert), ok);
    if (mp.fallback) a.take<uint16_t>(T * FF, ok);
    a.take<float>(T * K * N, ok); a.take<float>(T * SFF, ok);
    a.take<float>(T * SFF, ok); a.take<uint16_t>(T * SFF, ok); a.take<float>(T * N, ok); a.take<float>(T, ok);
    if (mp.any && !wmma) {
        const MmqBufs mb = mmq_bufs(T);
        a.take<uint8_t>(mb.xq, ok);
        a.take<float>(mb.h_floats, ok);
        a.take<uint8_t>(mb.hq, ok);
    }
    return a.used;
}
// The hyper-connection read's FP32 `gated` (the up product, when gr_upmix does not take it) lives in the region: the
// read runs between one half's end and the next half's projections, when nothing else in the region is live.
uint64_t hc_set_bytes(size_t T) {
    Alloc a; a.count_only = true; bool ok = true;
    a.take<float>(T * D, ok);
    return a.used;
}
}

bool Prefill::init(const core::WeightTable& wt, const core::ModelGeometry& g, core::SessionState& ss,
                   core::ExpertSource* src, const core::ExpertCache* cache, const int32_t* host_res, int64_t chunk,
                   void* stream, std::string& err, void* borrow, uint64_t borrow_bytes) {
    Impl& m = *impl_;
    m.wt = &wt; m.g = &g; m.ss = &ss; m.src = src; m.cache = cache; m.host_res = host_res;
    m.T = chunk; m.cs = (cudaStream_t) stream; m.stats = &stats_;
    if (g.n_expert < 1 || !set_geo(g, ss.k, err)) {
        if (err.empty()) err = "prefill: the model has no experts";
        return false;
    }
    if (!geometry_canonical() && !strata::kernels::cpu::expert_layout().native) {
        err = "prefill: the Strata Q2_0 pack holds Qwen3.8-Flash-Next's 2560 x 640 experts: this model needs a native "
              "(GGUF) pack";
        return false;
    }
    if (wmma_buffers() && D < K * FF) {
        err = "prefill: the WMMA path's H view (T x " + std::to_string(D) + " FP16) cannot hold T x " +
              std::to_string(K) + " x " + std::to_string(FF) + " floats";
        return false;
    }
    cudaGetDevice(&m.device);
    for (const auto& [n, sg] : strata::kernels::cpu::expert_layout().signs) (void) strata::kernels::rotation_signs(sg.data(), n);
    for (size_t l = 0; l < strata::kernels::cpu::expert_layout().fmt.size(); ++l) {
        const auto& f = strata::kernels::cpu::expert_layout().fmt[l];
        const bool tq = strata::kernels::tq_supported(f.gu_type) || strata::kernels::tq_supported(f.u_type) || strata::kernels::tq_supported(f.d_type);
        if ((tq || f.rotated()) && (!mmq_plan().layer[l] || wmma_buffers())) {
            err = "prefill: layer " + std::to_string(l) + "'s Gyro experts are read only by the MMQ kernels (MANTISSA_PREFILL_MMQ=0, "
                  "MANTISSA_PF_WMMA or a build without them turns those off)";
            return false;
        }
    }
    // once: which path the prompt's routed experts take, by the layers' (gate/up, down) types - a layer MMQ cannot read
    // (IQ1_M, or gate and up of two types) takes the FP16 path, and one such layer turns the direct groups off for all
    if (static bool said = false; !said) {
        said = true;
        const auto& lay = strata::kernels::cpu::expert_layout();
        const MmqPlan& mp = mmq_plan();
        std::map<std::string, int> pairs;
        for (size_t l = 0; lay.native && l < lay.fmt.size(); ++l) {
            const auto& f = lay.fmt[l];
            char b[64];
            std::snprintf(b, sizeof b, "%s%d/%d%s", fused_layer((int64_t) l) ? "fused " : l < mp.layer.size() && mp.layer[l] ? "mmq " : "fp16 ", f.gu_type,
                          f.d_type, f.mixed() ? " mixed" : "");
            ++pairs[b];
        }
        std::string line;
        for (const auto& [k, n] : pairs) line += " " + std::to_string(n) + "x " + k + ";";
        std::fprintf(stderr, "mantissa prefill: prompt experts by layer (path gate-up/down ggml types):%s direct groups %s\n",
                     line.c_str(), dg_wanted() ? "on" : "off");
    }
    if (stage_le_ < 0) stage_le_ = g.n_layers;
    if (stage_lb_ < 0 || stage_lb_ >= stage_le_ || stage_le_ > g.n_layers || (stage_le_ < g.n_layers) != (next_ != nullptr)) {
        err = "prefill: the stage's layer range is wrong";
        return false;
    }
    for (int b = 0; next_ != nullptr && b < 2; ++b)
        if (!m.hand[b] && cudaHostAlloc((void**) &m.hand[b], (size_t) chunk * D * 4, cudaHostAllocPortable) != cudaSuccess) {
            err = "prefill: the layer split's hand-off buffers";
            return false;
        }
    if (m.tok_dev == nullptr) {
        if (cudaMalloc((void**) &m.tok_dev, (size_t) chunk * sizeof(int32_t)) != cudaSuccess) {
            err = "prefill: the token id buffer";
            return false;
        }
        m.owned.push_back(m.tok_dev);
        m.tok_host.resize((size_t) chunk);
    }
    if (cudaStreamCreateWithFlags(&m.copy, cudaStreamNonBlocking) != cudaSuccess) { err = "prefill: copy stream"; return false; }
    const size_t T = (size_t) chunk;
    m.T_max = chunk;
    m.borrowed = borrow != nullptr;
    bool ok = true;
    // one-time: events, the stager, the host buffers (for the largest chunk), the identity page table
    for (int i = 0; i < RING_MAX; ++i) {
        if (cudaEventCreateWithFlags(&m.copied[i], cudaEventDisableTiming) != cudaSuccess) ok = false;
        if (cudaEventCreateWithFlags(&m.used[i], cudaEventDisableTiming) != cudaSuccess) ok = false;
    }
    if (!m.stager) {
        m.stager = std::make_unique<Stager>();
        m.stager->from = src;
        const int hw = (int) std::thread::hardware_concurrency();
        const char* stv = std::getenv("MANTISSA_STAGER_THREADS");   // D-5: the host copy threads of unpinned blobs
        if (!m.stager->init((size_t) MAXBLOB(), stv ? std::clamp(std::atoi(stv), 1, 32) : std::max(2, std::min(4, hw / 4))))
            ok = false;
    }
    m.steps_host.resize(T * strata::kernels::kStepCount);
    m.ids_host.resize(T * K); m.slot_host.resize(T * K); m.src_host.resize(T * K); m.cnt.resize(m.g->n_expert); m.off.resize(m.g->n_expert + 1);
    {
        const size_t need = 3 * T * K + (size_t) (2 * (m.g->n_expert + m.g->n_expert / MMQ_GROUP + 2));
        const char* gc = std::getenv("MANTISSA_GROUP_COPY");
        if (m.grp_n < need && !(gc && gc[0] == '1')) {
            if (m.grp_host) cudaFreeHost(m.grp_host);
            m.grp_host = m.grp_dev = nullptr;
            m.grp_n = m.grp_tk = 0;
            void *h = nullptr, *d = nullptr;
            if (cudaHostAlloc(&h, need * 4, cudaHostAllocMapped) == cudaSuccess &&
                cudaHostGetDevicePointer(&d, h, 0) == cudaSuccess) {
                m.grp_host = (int32_t*) h;
                m.grp_dev = (int32_t*) d;
                m.grp_n = need;
                m.grp_tk = T * K;
            } else {                              // the copies, as before
                if (h) cudaFreeHost(h);
                cudaGetLastError();
            }
        }
    }
    for (int b = 0; b < 2; ++b) {
        if (!m.ple_emb_host[b] &&
            cudaHostAlloc((void**) &m.ple_emb_host[b], (size_t) T * N * 4, cudaHostAllocDefault) != cudaSuccess) {
            cudaGetLastError();
            m.ple_pageable[b].resize(T * N);          // pageable: the upload is staged before it returns
            m.ple_emb_host[b] = m.ple_pageable[b].data();
        }
        if (!m.ple_copied[b] && cudaEventCreateWithFlags(&m.ple_copied[b], cudaEventDisableTiming) != cudaSuccess)
            ok = false;
        m.ple_rows[b].resize(T * strata::kernels::PLE_N_HEADS);
    }
    if (ss.qsa_states[0].kv_mode == 1) {   // KV streaming: the staging pool's identity page table
        const int64_t pages = ss.qsa_states[0].n_pages;
        std::vector<int32_t> ident((size_t) pages);
        for (int64_t i = 0; i < pages; ++i) ident[(size_t) i] = (int32_t) i;
        if (cudaMalloc((void**) &m.ident_table, ident.size() * 4) != cudaSuccess ||
            cudaMemcpy(m.ident_table, ident.data(), ident.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess)
            ok = false;
        else
            m.owned.push_back(m.ident_table);
    }
    if (!ok) { err = "prefill: host buffers or events for a chunk of " + std::to_string(chunk) + " tokens"; return false; }
    Alloc o;
    o.base = (uint8_t*) borrow;
    o.cap = borrow_bytes;
    o.owned = &m.owned;
    {
        uint16_t* gs = o.take<uint16_t>((size_t) GEMM_SCRATCH, ok);
        void* ws = o.take<uint8_t>(GEMM_WS, ok);
        if (!ok) { err = "prefill: GEMM scratch does not fit"; return false; }
        if (!m.gemm.init_external(stream, gs, GEMM_SCRATCH, ws, GEMM_WS, err)) return false;
    }
    if (!carve(T, &o)) {
        err = "prefill: device buffers for a chunk of " + std::to_string(chunk) + " tokens do not fit";
        return false;
    }
    return true;
}

// Every device buffer of a chunk of T tokens, from the Alloc `alloc` (after the GEMM scratch and workspace): `init`
// once, and `relayout` for a request's own chunk.  The order is `bytes_needed`'s.
bool Prefill::carve(size_t T, void* alloc) {
    Impl& m = *impl_;
    Alloc& o = *static_cast<Alloc*>(alloc);
    const core::ModelGeometry& g = *m.g;
    core::SessionState& ss = *m.ss;
    bool ok = true;
    m.emb = o.take<float>(T * N, ok); m.R = o.take<float>(T * D, ok);
    m.xn = gr_unfused() ? o.take<float>(T * D, ok) : nullptr;   // F-1: not needed (gr_mix_r reads R)
    m.grs = o.take<float>(T * HC, ok);
    m.xn16 = o.take<uint16_t>(T * D, ok); m.lo = o.take<float>(T * LR, ok); m.lo16 = o.take<uint16_t>(T * LR, ok);
    m.inj = o.take<float>(T * HC, ok);   // (gated: in the region, below)
    m.mixed = o.take<float>(T * N, ok); m.mixed_bf = o.take<uint16_t>(T * N, ok);
    m.mixed_h = o.take<uint16_t>(T * N, ok); m.bo = o.take<float>(T * N, ok);
    m.steps_dev = o.take<int32_t>(T * strata::kernels::kStepCount, ok);
    strata::kernels::QsaShapes s = strata::kernels::qsa_real_shapes();
    s.n_head = g.n_head; s.n_head_kv = g.n_head_kv; s.head_dim = g.head_dim; s.idx_n_head = g.idx_q_heads;
    s.idx_dim = g.idx_key_dim;
    m.cap = strata::kernels::qsa_selection_width(strata::kernels::kTopkMaxCells, s);
    m.max_blocks = ss.qsa_states[0].max_cells / s.idx_block + 2;
    {
        // one region for the attention half's and the MoE half's scratch (see gdn_set_bytes)
        const uint64_t region = std::max({gdn_set_bytes(T), qsa_set_bytes(T, m.cap, m.max_blocks, m.sel_batch,
                                                                           m.attn_batch, s), moe_set_bytes(T, m.g->n_expert),
                                          hc_set_bytes(T)});
        uint8_t* base = o.take<uint8_t>((size_t) region, ok);
        m.region = base;
        m.region_bytes = region;
        {
            Alloc h;
            h.base = base; h.cap = region; h.owned = &m.owned;
            m.gated = h.take<float>(T * D, ok);
        }
        Alloc a;
        a.base = base; a.cap = region; a.owned = &m.owned;
        m.qkv = a.take<float>(T * C, ok); m.z = a.take<float>(T * ZV, ok); m.ab = a.take<float>(T * 2 * HV, ok);
        m.gate = a.take<float>(T * HV, ok); m.beta = a.take<float>(T * HV, ok); m.hbuf = a.take<float>(T * C, ok);
        m.y = a.take<float>(T * ZV, ok); m.y_h = a.take<uint16_t>(T * ZV, ok);
        Alloc b;
        b.base = base; b.cap = region; b.owned = &m.owned;
        m.Kc = b.take<float>(T * 512, ok); m.Vc = b.take<float>(T * 512, ok); m.Qf = b.take<float>(T * QF, ok);
        m.q = b.take<float>(T * QA, ok); m.idx_raw = b.take<float>(T * 128, ok); m.q_idx = b.take<float>(T * 512, ok);
        m.attn = b.take<float>(T * QA, ok); m.attn_h = b.take<uint16_t>(T * QA, ok);
        m.sel_ids = b.take<int32_t>(T * (size_t) m.cap, ok);
        m.sel_scores = b.take<float>((size_t) m.sel_batch * (size_t) m.max_blocks, ok);
        m.attn_scratch = b.take<float>((size_t) m.attn_batch * strata::kernels::qsa_decode_attn_scratch_floats(m.cap, s), ok);
        Alloc c;
        c.base = base; c.cap = region; c.owned = &m.owned;
        m.logits = c.take<float>(T * m.g->n_expert, ok); m.w = c.take<float>(T * K, ok); m.ids = c.take<int32_t>(T * K, ok);
        m.slot_dev = c.take<int32_t>(T * K, ok); m.src_dev = c.take<int32_t>(T * K, ok);
        const MmqPlan& mp = mmq_plan();
        // (the FP16 fallback's Xs, GU and Hh hold one expert's rows: see gu_floats)
        m.Xs = mp.fallback ? c.take<uint16_t>(T * N, ok) : nullptr;
        m.gu_floats = gu_floats(T, m.g->n_expert);
        m.GU = c.take<float>(m.gu_floats, ok);
        m.Hh = mp.fallback ? c.take<uint16_t>(T * FF, ok) : nullptr;
        m.Dm = c.take<float>(T * K * N, ok);
        m.sgate = c.take<float>(T * SFF, ok); m.sup = c.take<float>(T * SFF, ok); m.sh_h = c.take<uint16_t>(T * SFF, ok);
        m.shared = c.take<float>(T * N, ok); m.sg = c.take<float>(T, ok);
        if (mp.any) {
            // the WMMA path keeps the activations FP16: no q8_1 row tables, and H is a view of xn16 (T * D uint16
            // >= T * K * FF float).  The order and sizes must match moe_set_bytes exactly.
            const bool wmma = wmma_buffers();
            const MmqBufs mb = mmq_bufs(T);
            m.Xq = wmma ? nullptr : c.take<uint8_t>(mb.xq, ok);
            m.H = wmma ? reinterpret_cast<float*>(m.xn16) : c.take<float>(mb.h_floats, ok);
            m.h_floats = wmma ? 0 : mb.h_floats;
            m.Hq = wmma ? nullptr : c.take<uint8_t>(mb.hq, ok);
        }
        if (base == nullptr) ok = false;
    }
    for (int i = 0; i < DQ; ++i) { m.dq_gu[i] = o.take<uint16_t>(2 * FF * N, ok); m.dq_d[i] = o.take<uint16_t>(N * FF, ok); }
    if (mmq_plan().any) {
        const MmqPlan& mp = mmq_plan();
        m.ids_identity = o.take<int32_t>(T * K + MMQ_IDS_PAD, ok);
        m.bounds_dev = o.take<int32_t>((size_t) (2 * (m.g->n_expert + m.g->n_expert / MMQ_GROUP + 2)), ok);
        m.grp_gu = o.take<uint8_t>(MMQ_GROUP * mp.gu_max + MMQ_TAIL, ok);
        m.grp_d = o.take<uint8_t>(MMQ_GROUP * mp.d_max + MMQ_TAIL, ok);
        // (written at every run's start, not here: when serving, these are live expert-cache slots until a request
        // lends them - a write now would corrupt a resident expert)
        if (!m.mmq_ctx) m.mmq_ctx = std::make_unique<mmq::Context>();
    }
    m.ring = ring_slots(T);
    m.ring_block = o.take<uint8_t>((size_t) ring_bytes(m.ring), ok);
    for (int i = 0; i < m.ring; ++i) {
        m.stage_dev[i] = m.ring_block ? m.ring_block + (size_t) i * (size_t) slot_stride() : nullptr;
        m.stage_live[i] = false;                        // a new buffer: nothing of an earlier layout to wait for
    }
    m.dg_n = 0;
    if (m.ring_block && m.ring > STAGE && dg_wanted()) {
        const MmqPlan& mp = mmq_plan();
        const int gs = dg_group();
        const auto round = [](uint64_t b) { return (b + 255) & ~255ull; };
        const uint64_t gu = round((uint64_t) gs * mp.gu_max + MMQ_TAIL), d = round((uint64_t) gs * mp.d_max + MMQ_TAIL);
        const int64_t n = std::min<int64_t>((int64_t) (ring_bytes(m.ring) / (gu + d)), RING_MAX);
        if (n >= 2) {   // (fewer: no copy could run ahead of the products - the slots, as before)
            m.dg_n = (int) n;
            m.dg_size = gs;
            m.dg_stride = gu + d;
            m.dg_gu_bytes = gu;
            for (int i = 0; i < m.dg_n; ++i) m.dg_live[i] = false;
        }
    }
    m.ple_emb = o.take<float>(T * N, ok);
    m.ple_norm = o.take<float>((size_t) D, ok);   // (hc_dim: the PLE block's normalized row)
    take_stage(o, ss, s, m.stage, ok);
    m.T = (int64_t) T;
    return ok;
}

int64_t Prefill::equal_cut(int64_t n, int64_t c) {
    static const bool off = [] { const char* v = std::getenv("MANTISSA_PREFILL_EQUAL"); return v != nullptr && v[0] == '0'; }();
    if (off || c <= 0 || n <= c) return c;
    const int64_t cnt = (n + c - 1) / c, per = (n + cnt - 1) / cnt, last = n - (cnt - 1) * per;
    if (per > c || last < STREAM_ALL_MIN || last <= 0) return c;
    if (c >= 8192 && per < (cnt == 2 ? 5400 : 6144)) return c;
    return per;
}

bool Prefill::relayout(int64_t chunk, void* borrow, uint64_t borrow_bytes, std::string& err) {
    Impl& m = *impl_;
    // A test hook: MANTISSA_PREALLOC_FAIL=<tokens> makes the layout of a chunk bigger than that fail, so the
    // recovery (the request is read again with a smaller chunk) can be checked.
    static const int64_t fail_above = [] {
        const char* v = std::getenv("MANTISSA_PREALLOC_FAIL");
        return v ? std::atoll(v) : 0;
    }();
    if (fail_above > 0 && chunk > fail_above) {
        err = "prefill: device buffers for a chunk of " + std::to_string(chunk) + " tokens do not fit";
        return false;
    }
    if (!m.borrowed || borrow == nullptr || chunk <= 0 || chunk > m.T_max) {
        err = "prefill: relayout needs borrowed buffers and a chunk of at most " + std::to_string(m.T_max);
        return false;
    }
    if (cudaStreamSynchronize(m.cs) != cudaSuccess || cudaStreamSynchronize(m.copy) != cudaSuccess) {
        err = "prefill: relayout: the stream failed";
        return false;
    }
    bool ok = true;
    Alloc o;
    o.base = (uint8_t*) borrow;
    o.cap = borrow_bytes;
    o.owned = &m.owned;
    uint16_t* gs = o.take<uint16_t>((size_t) GEMM_SCRATCH, ok);
    void* ws = o.take<uint8_t>(GEMM_WS, ok);
    if (ok) m.gemm.rebind(gs, GEMM_SCRATCH, ws, GEMM_WS);
    if (!ok || !carve((size_t) chunk, &o)) {
        err = "prefill: device buffers for a chunk of " + std::to_string(chunk) + " tokens do not fit";
        return false;
    }
    return true;
}

int64_t Prefill::chunk() const { return impl_->T; }

bool Prefill::draft_kv(core::MtpDrafter& mtp, const float* R_rows, const int32_t* next_tokens, int64_t n, int64_t cell0,
                       std::string& err) {
    Impl& m = *impl_;
    static const bool off = [] { const char* v = std::getenv("MANTISSA_MTP_BATCH"); return v != nullptr && v[0] == '0'; }();
    core::QsaState& st = mtp.kv_state_rw();
    if (off || n <= 0 || m.g == nullptr || m.region == nullptr || st.kv_mode != 0 || st.kv_hybrid ||
        mtp.device() != m.device)
        return false;
    const auto t0 = Clock::now();
    const core::ModelGeometry& g = *m.g;
    const int64_t Nn = g.n_embd, HCN = g.hc * g.n_embd, KV = g.n_head_kv * g.head_dim;
    constexpr int kQ8_0 = 8;   // GGML_TYPE_Q8_0
    const float* w_ne = mtp.tensor_f32("pre_fc_norm_embedding.weight");
    const void* w_fe = mtp.tensor_q8("fc_embedding.weight");
    const float* w_nh = mtp.tensor_f32("pre_fc_norm_hidden.weight");
    const void* w_fh = mtp.tensor_q8("fc_hidden.weight");
    const float* w_hn = mtp.tensor_f32("attn_hyper_connection.hc_norm.weight");
    const uint16_t* w_dn = mtp.tensor_bf16("attn_hyper_connection.input_mix_weight_down.weight");
    const uint16_t* w_up = mtp.tensor_bf16("attn_hyper_connection.input_mix_weight_up.weight");
    const void* w_k = mtp.tensor_q8("self_attn.k_proj.weight");
    const void* w_v = mtp.tensor_q8("self_attn.v_proj.weight");
    const float* w_kn = mtp.tensor_f32("self_attn.k_norm.weight");
    if (!w_ne || !w_fe || !w_nh || !w_fh || !w_hn || !w_dn || !w_up || !w_k || !w_v || !w_kn) return false;
    const core::NativeEmbed* nemb = core::native_embed();
    const core::WeightRef* wemb = nemb ? nullptr : m.wt->find("token_embd.weight");
    if (!nemb && (wemb == nullptr || wemb->codebook_iq4nl || wemb->ne0 != g.n_embd || wemb->group_elems <= 0 ||
                  (wemb->code_bits != 2 && wemb->code_bits != 4 && wemb->code_bits != 8)))
        return false;
    // the cells the drafter's window can still reach
    const int64_t r0 = std::max<int64_t>(0, mtp.first_needed() - cell0);
    if (r0 >= n) return true;
    // per row: emb/e2 (N), en16 (N half), hn/h2/Rm/gated (HCN), hn16/xn16 (HCN half), lo (LR) + lo16, grs, mixed (N) +
    // mixed_h, K and V (KV each), the token id
    // E-9: the drafter's Q8_0 matrices through Q8_1 x Q8_0 MMQ - its own pass's integer dot products (mmvq), so
    // its K/V stay close to what the drafter computes itself; MANTISSA_MTP_BATCH_F16=1: FP16 GEMMs (the A/B)
    static const bool f16_only = [] { const char* v = std::getenv("MANTISSA_MTP_BATCH_F16"); return v && v[0] == '1'; }();
    const bool q8 = !f16_only && mmq::built() && mmq::supported(kQ8_0);
    const uint64_t per_row = 4 * (2 * Nn + 4 * HCN + LR + HC + Nn + 2 * KV + 1) + 2 * (Nn + 2 * HCN + LR + Nn) + 64 +
                             (q8 ? (uint64_t) mmq::q8_bytes(g.hc, Nn) + 4 * g.hc : 0);
    const int64_t B = std::min<int64_t>(n - r0, (int64_t) (m.region_bytes / per_row) & ~(int64_t) 63);
    if (B < 64) return false;
    uint8_t* q = m.region;
    auto carve = [&](size_t bytes) { void* p = q; q += (bytes + 255) & ~(size_t) 255; return p; };
    float* emb = (float*) carve((size_t) B * Nn * 4);
    float* e2 = (float*) carve((size_t) B * Nn * 4);
    uint16_t* en16 = (uint16_t*) carve((size_t) B * Nn * 2);
    float* hn = (float*) carve((size_t) B * HCN * 4);
    float* h2 = (float*) carve((size_t) B * HCN * 4);
    float* Rm = (float*) carve((size_t) B * HCN * 4);
    float* gated = (float*) carve((size_t) B * HCN * 4);
    uint16_t* hn16 = (uint16_t*) carve((size_t) B * HCN * 2);
    uint16_t* xn16 = (uint16_t*) carve((size_t) B * HCN * 2);
    float* lo = (float*) carve((size_t) B * LR * 4);
    uint16_t* lo16 = (uint16_t*) carve((size_t) B * LR * 2);
    float* grs = (float*) carve((size_t) B * HC * 4);
    float* mixed = (float*) carve((size_t) B * Nn * 4);
    uint16_t* mixed_h = (uint16_t*) carve((size_t) B * Nn * 2);
    float* Kc = (float*) carve((size_t) B * KV * 4);
    float* Vc = (float*) carve((size_t) B * KV * 4);
    int32_t* tok = (int32_t*) carve((size_t) B * 4);
    void* xq = q8 ? carve(mmq::q8_bytes(B * g.hc, Nn)) : nullptr;
    int32_t* ident = q8 ? (int32_t*) carve((size_t) B * g.hc * 4) : nullptr;
    int32_t* bnd = q8 ? (int32_t*) carve(16) : nullptr;
    if ((uint64_t) (q - m.region) > m.region_bytes) return false;
    if (!mtp.idle(err)) return false;   // the drafter's own stream (its graph uploads) before this writes its K/V
    strata::kernels::QsaShapes s = strata::kernels::qsa_real_shapes();
    s.n_head = g.n_head; s.n_head_kv = g.n_head_kv; s.head_dim = g.head_dim; s.idx_n_head = g.idx_q_heads;
    s.idx_dim = g.idx_key_dim;
    std::vector<int32_t> tk((size_t) B);
    if (q8) {
        if (!m.mmq_ctx) m.mmq_ctx = std::make_unique<mmq::Context>();
        mmq::iota(ident, B * g.hc, m.cs);
    }
    // y[rows, n_out] = x[rows, k] . w^T for a Q8_0 matrix: MMQ from the FP32 rows (bounds slot 0: rows, 1: rows*hc)
    auto proj = [&](const float* x, const uint16_t* x16, const void* w, float* y, int64_t rows, int64_t n_out,
                    int64_t k, int slot) {
        if (!q8) { m.gemm.native(x16, kQ8_0, w, y, rows, n_out, k); return; }
        mmq::quantize(x, nullptr, xq, kQ8_0, k, k, rows, m.cs);
        mmq::Product p;
        p.w = w; p.type = kQ8_0; p.w_rows = n_out; p.w_cols = k; p.expert_bytes = mmq::matrix_bytes(kQ8_0, n_out, k);
        p.n = 1; p.xq = xq; p.bounds = bnd + 2 * slot; p.ids = ident; p.total_rows = rows; p.max_rows = rows;
        p.dst = y; p.ld_dst = n_out;
        m.mmq_ctx->run(p, m.cs);
    };
    for (int64_t b0 = r0; b0 < n; b0 += B) {
        const int64_t nb = std::min(B, n - b0), c0 = cell0 + b0;
        for (int64_t i = 0; i < nb; ++i) tk[(size_t) i] = next_tokens[b0 + i];
        const int32_t bh[4] = {0, (int32_t) nb, 0, (int32_t) (nb * g.hc)};
        if (q8 && cudaMemcpyAsync(bnd, bh, sizeof bh, cudaMemcpyHostToDevice, m.cs) != cudaSuccess) {
            err = "prefill: the draft bounds' upload failed";
            return false;
        }
        if (cudaMemcpyAsync(tok, tk.data(), (size_t) nb * 4, cudaMemcpyHostToDevice, m.cs) != cudaSuccess) {
            err = "prefill: the draft tokens' upload failed";
            return false;
        }
        // the input branches: the next token's embedding, and this cell's final residual rows
        if (nemb) {
            nemb->gather_dev(tok, nb, emb, m.cs);
        } else {
            const auto* codes = (const uint8_t*) wemb->data;
            const auto* scales = (const float*) (codes + wemb->codes_bytes);
            const auto* offsets = wemb->has_offset ? (const float*) (codes + wemb->codes_bytes + wemb->scales_bytes)
                                                   : nullptr;
            strata::kernels::embedding_gather_dev(codes, scales, offsets, tok, (int) nb, wemb->ne0, wemb->code_bits,
                                                  wemb->code_bias, wemb->group_elems,
                                                  (uint64_t) (wemb->ne0 / (8 / wemb->code_bits)),
                                                  (uint64_t) (wemb->ne0 / wemb->group_elems), emb, m.cs);
        }
        rms_rows(emb, w_ne, nb, Nn, Nn, EPS, m.cs);
        if (!q8) to_f16(emb, en16, nb * Nn, m.cs);
        proj(emb, en16, w_fe, e2, nb, Nn, Nn, 0);
        cudaMemcpyAsync(hn, R_rows + (size_t) b0 * HCN, (size_t) nb * HCN * 4, cudaMemcpyDeviceToDevice, m.cs);
        rms_rows(hn, w_nh, nb, HCN, HCN, EPS, m.cs);
        if (!q8) to_f16(hn, hn16, nb * HCN, m.cs);
        proj(hn, hn16, w_fh, h2, nb * g.hc, Nn, Nn, 1);   // every stream through fc_hidden
        strata::kernels::add_streams_broadcast(h2, e2, Rm, Nn, (int) g.hc, (int) nb, m.cs);
        // the attention hyper-connection's read (its mixed input only: this pass writes nothing back)
        gr_norm_rs(Rm, w_hn, EPS, grs, xn16, nb, m.cs);
        m.gemm.bf16(xn16, w_dn, lo, nb, LR, HCN);
        gr_silu(lo, lo16, nb, m.cs);
        m.gemm.bf16(lo16, w_up, gated, nb, HCN, LR);
        gr_mix_r(Rm, grs, w_hn, gated, mixed, nullptr, nb, m.cs, mixed_h);
        // K and V into the drafter's cache, as the prompt path's QSA layers append theirs
        proj(mixed, mixed_h, w_k, Kc, nb, KV, Nn, 0);
        proj(mixed, mixed_h, w_v, Vc, nb, KV, Nn, 0);
        rms_rows(Kc, w_kn, nb * g.n_head_kv, g.head_dim, g.head_dim, EPS, m.cs);
        rope(Kc, nb, g.n_head_kv, g.head_dim, KV, c0, (float) strata::kernels::qsa_freq_base(), m.cs);
        if (st.kv_q4) {
            if (st.kv_rotate) {
                strata::kernels::fwht256_inplace_cuda(Kc, nb * g.n_head_kv, m.cs);
                strata::kernels::fwht256_inplace_cuda(Vc, nb * g.n_head_kv, m.cs);
            }
            if (st.kv_nvfp4) strata::kernels::kv_append_nvfp4(st.k_q4, st.v_q4, st.page_table, c0, nb, Kc, Vc, s, m.cs, &st.host);
            else strata::kernels::kv_append_q4(st.k_q4, st.v_q4, st.page_table, c0, nb, Kc, Vc, s, m.cs, &st.host);
        } else {
            kv_append(Kc, Vc, nb, c0, st.page_table, s.page_size, st.kv_int8 ? nullptr : st.k_pool,
                      st.kv_int8 ? nullptr : st.v_pool, st.k_q, st.v_q, st.k_scale, st.v_scale, m.cs, &st.host);
        }
    }
    if (cudaStreamSynchronize(m.cs) != cudaSuccess) {
        err = std::string("prefill: the draft layer's K/V: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    mtp.ms_prefill += ms_since(t0);
    return true;
}
void Prefill::set_pinned_share(double share) { g_pinned_share = share; }
double Prefill::pinned_share() { return g_pinned_share; }

uint64_t Prefill::bytes_needed(const core::ModelGeometry& g, const core::SessionState& ss, int64_t chunk) {
    // the same allocation sequence as `init`, counted (with this model's sizes: init refuses one it cannot run)
    std::string geo_err;
    set_geo(g, ss.k, geo_err);
    const size_t T = (size_t) chunk;
    bool ok = true;
    Alloc o;
    o.count_only = true;
    o.take<uint16_t>((size_t) GEMM_SCRATCH, ok);
    o.take<uint8_t>(GEMM_WS, ok);
    auto f = [&](size_t n) { o.take<float>(n, ok); };
    // `carve`'s order: emb, R, xn (only unfused), the row scales, xn16, lo, lo16, inj, mixed, its images, bo (gated is
    // in the region).  Counting xn always overstated a chunk's bytes by T x 4 n_embd floats and made the auto chunk smaller.
    f(T * N); f(T * D);
    if (gr_unfused()) f(T * D);
    f(T * HC); o.take<uint16_t>(T * D, ok); f(T * LR); o.take<uint16_t>(T * LR, ok);
    f(T * HC); f(T * N); o.take<uint16_t>(T * N, ok); o.take<uint16_t>(T * N, ok); f(T * N);
    o.take<int32_t>(T * strata::kernels::kStepCount, ok);
    strata::kernels::QsaShapes s = strata::kernels::qsa_real_shapes();
    s.n_head = g.n_head; s.n_head_kv = g.n_head_kv; s.head_dim = g.head_dim; s.idx_n_head = g.idx_q_heads;
    s.idx_dim = g.idx_key_dim;
    const int64_t cap = strata::kernels::qsa_selection_width(strata::kernels::kTopkMaxCells, s);
    const int64_t max_blocks = ss.qsa_states[0].max_cells / s.idx_block + 2;
    o.take<uint8_t>((size_t) std::max({gdn_set_bytes(T), qsa_set_bytes(T, cap, max_blocks, 256, 32, s),
                                       moe_set_bytes(T, g.n_expert), hc_set_bytes(T)}), ok);
    for (int i = 0; i < DQ; ++i) { o.take<uint16_t>(2 * FF * N, ok); o.take<uint16_t>(N * FF, ok); }
    if (mmq_plan().any) {
        const MmqPlan& mp = mmq_plan();
        o.take<int32_t>(T * K + MMQ_IDS_PAD, ok);
        o.take<int32_t>((size_t) (2 * (g.n_expert + g.n_expert / MMQ_GROUP + 2)), ok);
        o.take<uint8_t>(MMQ_GROUP * mp.gu_max + MMQ_TAIL, ok);
        o.take<uint8_t>(MMQ_GROUP * mp.d_max + MMQ_TAIL, ok);
    }
    o.take<uint8_t>((size_t) ring_bytes(ring_slots(T)), ok);
    f(T * N);
    f((size_t) D);
    strata::kernels::KvHostPools stage;
    take_stage(o, ss, s, stage, ok);
    return o.used + (8u << 20);   // alignment slack
}

namespace {

const core::WeightRef* need(const core::LayerView& v, const char* suffix, std::string& err) {
    const core::WeightRef* r = v.get(suffix);
    if (!r) err = v.name(suffix) + " is missing";
    return r;
}
bool native_proj(Gemm& gm, const core::WeightRef* w, const uint16_t* X, float* Y, int64_t T, const std::string& name,
                 std::string& err, int64_t ldy = 0) {
    if (!w->native_data) { err = "prefill: " + name + " has no native GGUF blocks (run with --native)"; return false; }
    gm.native(X, w->native_type, w->native_data, Y, T, w->ne1, w->ne0, ldy);
    return true;
}
bool bf16_proj(Gemm& gm, const core::WeightRef* w, const uint16_t* X, float* Y, int64_t T, const std::string& name,
               std::string& err, int64_t ldy = 0) {
    if (w->kind != core::WeightKind::Bf16InF32 || !w->data) { err = "prefill: " + name + " is not a resident BF16 tensor"; return false; }
    gm.bf16(X, (const uint16_t*) w->data, Y, T, w->ne1 > 0 ? w->ne1 : 1, w->ne0, ldy);
    return true;
}

// The hyper-connection weights: the pack's BF16 copy, or (MANTISSA_HC_NATIVE) the GGUF's Q8_0 blocks dequantized to
// BF16 per chunk - the same BF16 values `iq_pack.py --compat-bf16` writes, so either way the product is the same.
bool hc_proj(Gemm& gm, const core::WeightRef* w, const uint16_t* X, float* Y, int64_t T, const std::string& name,
             std::string& err) {
    if (!core::hc_q8(w)) return bf16_proj(gm, w, X, Y, T, name, err);
    gm.native_bf16(X, w->native_type, w->native_data, Y, T, w->ne1 > 0 ? w->ne1 : 1, w->ne0);
    return true;
}

// The layers' GGUF-native dense projections (GDN qkv / gate / out, attention q / out) on the int8 tensor cores through
// llama.cpp's MMQ, as llama.cpp reads a prompt: the weights stay in their blocks and the activations are rounded to q8_1
// (per 32 values) straight from their FP16 rows, where the FP16 path dequantizes each weight and multiplies in FP16
// with FP32 sums (cuBLAS).  The RTX 5070 Laptop's int8 tensor cores run about 3x its FP16-with-FP32-sums rate; Basalt
// 0.7.2 moved its Q8_0 dense products the same way.  Projections that read the same rows share one rounding; the rows
// go in slices whose q8_1 image fits the dense scratch.  On the 8 GB laptop (GSQ-RCO IQ3_XXS): 21K-token prompts
// +4.4%, 6K +5.8%.  The shared expert (512 rows) and the hyper-connection products measured no faster: they stay.
// MANTISSA_PF_DENSE_MMQ=0: the FP16 path for every projection (the A/B).
bool dense_mmq_wanted() {
    static const bool v = [] { const char* e = std::getenv("MANTISSA_PF_DENSE_MMQ"); return e == nullptr || e[0] != '0'; }();
    return v;
}
struct DenseQ8 {
    mmq::Context* ctx = nullptr;
    uint8_t* scratch = nullptr;      // the Gemm's dequant scratch
    size_t scratch_bytes = 0;
    const int32_t* ids = nullptr;    // the identity row table (at least the chunk's rows + MMQ_IDS_PAD)
    int32_t* bounds = nullptr;       // two ints of device memory
    void* stream = nullptr;
    bool on() const { return ctx != nullptr && scratch != nullptr && ids != nullptr && bounds != nullptr; }
};
struct DenseOut {
    const core::WeightRef* w;
    float* y;
    int64_t ldy;   // 0: the matrix's rows
};
// Y_i[T, rows_i] = X[T, K] . W_i^T for n weights over the same 16-bit rows X (FP16, or BF16 with `bf16`).  false: not
// taken (a type MMQ lacks, different widths, no scratch); nothing was launched, the caller runs the FP16 / BF16 path.
bool dense_mmq(const DenseQ8& d, const uint16_t* X, bool bf16, int64_t T, const DenseOut* outs, int n) {
    if (!d.on() || n <= 0 || T <= 0) return false;
    const int64_t K = outs[0].w->ne0;
    for (int i = 0; i < n; ++i) {
        const core::WeightRef* w = outs[i].w;
        if (w->native_data == nullptr || !mmq::supported(w->native_type) || w->ne0 != K || w->ne1 <= 0 || K % 256 != 0)
            return false;
    }
    // rows a slice: their q8_1 image in the scratch
    int64_t R = T;
    while (R > 0 && mmq::q8_bytes(R, K) > d.scratch_bytes) R = R > 64 ? R / 2 : 0;
    if (R <= 0) return false;
    void* xq = d.scratch;
    for (int64_t a = 0; a < T; a += R) {
        const int64_t r = std::min(R, T - a);
        mmq::bounds_one(d.bounds, r, d.stream);
        int qtype = -1;
        for (int i = 0; i < n; ++i) {
            const core::WeightRef* w = outs[i].w;
            // the q8_1 image's layout follows the weight type: once a type, again only when it changes
            if (w->native_type != qtype) {
                mmq::quantize16(X + a * K, bf16, xq, w->native_type, K, K, r, d.stream);
                qtype = w->native_type;
            }
            const int64_t ldy = outs[i].ldy > 0 ? outs[i].ldy : w->ne1;
            mmq::Product p;
            p.w = w->native_data; p.type = w->native_type; p.w_rows = w->ne1; p.w_cols = K;
            p.expert_bytes = mmq::matrix_bytes(w->native_type, w->ne1, K);
            p.n = 1; p.xq = xq; p.bounds = d.bounds; p.ids = d.ids; p.total_rows = r; p.max_rows = r;
            p.dst = outs[i].y + a * ldy; p.ld_dst = ldy;
            d.ctx->run(p, d.stream);
        }
    }
    return true;
}

}  // namespace

namespace {
// MANTISSA_PREFILL_TIMING=1: the prompt path's GPU time by phase.  Events are recorded on the compute stream in order;
// the time between two consecutive marks is charged to the phase of the first, so a gap where the GPU waits (for the
// host's expert grouping, or for an expert's copy) lands on the phase that was waiting.  Events are reused: the marks
// are folded at every MoE layer's host sync, after which all of them have completed.
// The hyper-connection read's parts and its write have lines of their own, with Strata's names (the write used to be
// charged to the phase before it), and the end of a chunk (the drafter's layer, the progress) is apart from its start.
enum PfPhase { kPfStart, kPfHc, kPfGdn, kPfQsa, kPfQsaIdx, kPfQsaSel, kPfQsaAttn, kPfRouter, kPfHostGroup, kPfGather,
               kPfWaitCopy, kPfDequant, kPfGemmGU, kPfGemmD, kPfCombine, kPfPle, kPfKvStage, kPfGdnConv, kPfGdnRec, kPfGdnOut,
               kPfHcWrite, kPfHcDown, kPfHcUp, kPfHcInj, kPfHcMix, kPfChunkEnd, kPfCount };
const char* const kPfNames[kPfCount] = {"embed+steps", "hc read", "gdn", "qsa proj", "qsa indexer", "qsa select",
                                        "qsa attn", "router+shared", "host grouping", "gather", "wait copy", "dequant",
                                        "gemm gate/up", "gemm down", "combine", "ple", "kv stage", "gdn conv+gates",
                                        "gdn recurrence", "gdn out proj", "hc write", "hc read: down+silu",
                                        "hc read: up", "hc read: inject", "hc read: mix", "chunk end"};
struct PfTimer {
    bool on = std::getenv("MANTISSA_PREFILL_TIMING") != nullptr;
    std::vector<cudaEvent_t> ev;
    std::vector<int> ph;
    size_t used = 0;
    double ms[kPfCount] = {};
    void mark(int phase, cudaStream_t s) {
        if (!on) return;
        // (as Strata's timer) a mark in the phase already running changes no total - the gap is charged to the earlier
        // mark's phase either way - but under WDDM every event record is a submission of its own (~80 us): the
        // per-expert "dequant" marks charged their own launch gaps to the prompt.  The same totals, fewer records.
        if (used > 0 && ph[used - 1] == phase) return;
        if (used == ev.size()) {
            cudaEvent_t e = nullptr;
            cudaEventCreate(&e);
            ev.push_back(e);
            ph.push_back(0);
        }
        ph[used] = phase;
        cudaEventRecord(ev[used], s);
        ++used;
    }
    // every recorded mark has completed (the stream was synchronized): charge the gaps, keep the last mark
    void fold() {
        if (!on || used < 2) return;
        for (size_t i = 0; i + 1 < used; ++i) {
            float t = 0.0f;
            if (cudaEventElapsedTime(&t, ev[i], ev[i + 1]) == cudaSuccess) ms[ph[i]] += t;
        }
        std::swap(ev[0], ev[used - 1]);
        std::swap(ph[0], ph[used - 1]);
        used = 1;
    }
    ~PfTimer() {
        for (cudaEvent_t e : ev) cudaEventDestroy(e);
    }
};
}  // namespace

// Waits for every chunk this stage handed on, then for the stages after it (their own hand-offs), in the order of the
// chain: a stage launches its next hand-off only from its own task, which is finished by the time it is waited for.
// Everything has finished before the first result is read, so a task's exception (rethrown by `get`) leaves no thread
// running.  false with `err` when one of them failed.
bool Prefill::drain_pipe(std::string& err) {
    for (Prefill* p = this; p != nullptr; p = p->next_)
        if (p->impl_->next_run.valid()) p->impl_->next_run.wait();
    bool ok = true;
    for (Prefill* p = this; p != nullptr; p = p->next_)
        if (p->impl_->next_run.valid() && !p->impl_->next_run.get() && ok) {
            ok = false;
            err = p->impl_->next_err;
        }
    return ok;
}

bool Prefill::run(const int64_t* tokens, int64_t n, int64_t pos0, std::string& err) {
    impl_->share.gpu_ms = impl_->share.cpu_ms = 0;
    impl_->share.gpu_n = impl_->share.cpu_n = 0;
    Impl& m = *impl_;
    const core::OnDevice on_device(m.device);
    const core::ModelGeometry& g = *m.g;
    core::SessionState& ss = *m.ss;
    const auto t_start = Clock::now();
    const int64_t LB = stage_lb_, LE = stage_le_;
    if (!core::qsa_kv_host_reserve(ss.qsa_states, g.n_qsa_layers(), pos0 + n, err)) return false;   // a growing KV copy
    // The next stage reads chunk c on a thread while this one reads chunk c + 1.  The first stage of the chain (the
    // one `run` is called on from outside) waits for all of them before it returns, an early return too, before
    // anything they read goes away; a later stage, called once per chunk by the one before it, returns as soon as it
    // has handed its chunk on.
    std::string& next_err = m.next_err;
    std::future<bool>& next_run = m.next_run;
    int& hand_buf = m.hand_buf;
    struct PipeEnd {
        Prefill* p;
        ~PipeEnd() {
            if (p != nullptr) {
                try {
                    std::string e;
                    p->drain_pipe(e);
                } catch (...) {   // (a task's exception: the caller is already leaving this call)
                }
            }
        }
    } pipe_end{hand_in_ == nullptr ? this : nullptr};
    double host_sync_ms = 0, host_chunk_ms = 0, host_setup_ms = 0;   // MANTISSA_PREFILL_TIMING: the host's share
    strata::kernels::QsaShapes s = strata::kernels::qsa_real_shapes();
    s.n_head = g.n_head; s.n_head_kv = g.n_head_kv; s.head_dim = g.head_dim; s.idx_n_head = g.idx_q_heads;
    s.idx_dim = g.idx_key_dim;
    const uint64_t gdn_floats = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                                (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
    int32_t prev[2] = {ss.ple_prev[0], ss.ple_prev[1]};
    PfTimer pt;
    const cudaStream_t cs = (cudaStream_t) m.cs;
    // the MMQ row table lives in the borrowed cache slots, which the refill after a prompt overwrites with experts:
    // write it again for every prompt (a layout is reused as long as the chunk and the slots are the same)
    if (m.ids_identity != nullptr) mmq::iota(m.ids_identity, m.T * K + (int64_t) MMQ_IDS_PAD, m.cs);
    // the dense projections through MMQ (dense_mmq) unless MANTISSA_PF_DENSE_MMQ=0, else the FP16 path
    DenseQ8 dq;
    if (dense_mmq_wanted() && mmq::built() && m.ids_identity != nullptr && m.mmq_ctx) {
        if (m.dense_bounds == nullptr && cudaMalloc((void**) &m.dense_bounds, 16) == cudaSuccess)
            m.owned.push_back(m.dense_bounds);
        dq.ctx = m.mmq_ctx.get();
        dq.scratch = (uint8_t*) m.gemm.scratch();
        dq.scratch_bytes = (size_t) m.gemm.scratch_elems() * sizeof(uint16_t);
        dq.ids = m.ids_identity;
        dq.bounds = m.dense_bounds;
        dq.stream = m.cs;
        if (static bool said = false; !said && (said = true))
            std::fprintf(stderr, "mantissa prefill: dense projections on MMQ (int8 tensor cores; MANTISSA_PF_DENSE_MMQ=0: FP16)\n");
    }
    // a native projection, or several over the same rows: MMQ when dense_mmq takes them, else each on the FP16 path
    auto nproj = [&](const uint16_t* X, int64_t T, std::initializer_list<std::pair<const core::WeightRef*, float*>> outs,
                     const core::LayerView& v, std::initializer_list<const char*> names, int64_t ldy = 0) -> bool {
        DenseOut o[4];
        int n = 0;
        for (const auto& pr : outs) o[n++] = DenseOut{pr.first, pr.second, ldy};
        if (dense_mmq(dq, X, false, T, o, n)) return true;
        auto nm = names.begin();
        for (int i = 0; i < n; ++i, ++nm)
            if (!native_proj(m.gemm, o[i].w, X, o[i].y, T, v.name(*nm), err, ldy)) return false;
        return true;
    };
    // The PLE rows of a chunk are read from the model file on the host (an SSD read per missed row): the chunk
    // after this one is read on a thread while the GPU runs this one, into the other of two buffers.  The rows
    // depend only on the tokens (the two before a position name its n-grams), so this is the same data.
    const bool ple_on = ss.ple.ready() && LB <= 1 && 1 < LE;
    // the PLE block batched over the chunk: the pinned postops and a BF16 or GGUF-native key (else token by token);
    // MANTISSA_PLE_BATCH=0 keeps the per-token block (the A/B)
    static const bool ple_batch_env = [] {
        const char* v = std::getenv("MANTISSA_PLE_BATCH");
        return v == nullptr || std::atoi(v) != 0;
    }();
    const bool ple_batch = ple_on && ple_batch_env && strata::kernels::ple_native_postops_enabled() &&
                           (ss.ple.w.key_bf16 != nullptr || ss.ple.w.key_native_data != nullptr) &&
                           m.region_bytes / ((uint64_t) (3 * D + N + 4) * 4 + (uint64_t) N * 2 + 4096) >= 64;
    // The chunks this call reads: Strata's equal cut (its include/strata/prefill/equal_cut_rule.hpp, MIT): a prompt
    // longer than the chunk is read in n = ceil(tokens / chunk) chunks of EQUAL size instead of full chunks and a short
    // remainder, which (under STREAM_ALL_MIN) takes the slow per-expert path and costs close to a full pass over the
    // experts: 5,499 tokens at 4096 as 2 x 2,750, not 4,096 + 1,403 (whose short chunk made 4096 19% slower than auto at
    // 5.5K on the RTX 5070 Laptop).  Kept as before: a cut whose last chunk would still be under STREAM_ALL_MIN, a layer
    // split (one stage after another; Strata measured the equal cut 25% slower there), and with a chunk of 8,192 or more
    // equal chunks under 5,400 (two) or 6,144 (three or more), Strata's measured minimums.  MANTISSA_PREFILL_EQUAL=0: as
    // before everywhere (the A/B).
    const int64_t step = next_ != nullptr || hand_in_ != nullptr ? m.T : equal_cut(n, m.T);
    if (static bool said = false; step != m.T && !said && (said = true))
        std::fprintf(stderr, "mantissa prefill: %lld tokens in chunks of %lld (equal cut; chunk %lld)\n", (long long) n,
                     (long long) step, (long long) m.T);
    const int32_t prev0[2] = {prev[0], prev[1]};
    auto ple_gather = [&m, &ss, tokens, n, prev0, step](int64_t c0, int buf, std::string& e) -> bool {
        const int64_t T = std::min(step, n - c0);
        auto at = [&](int64_t i) { return i < 2 ? prev0[i] : (int32_t) tokens[i - 2]; };   // prev0, then the tokens
        int32_t pv[2] = {at(c0), at(c0 + 1)};
        for (int64_t t = 0; t < T; ++t) {
            const int32_t tok = (int32_t) tokens[c0 + t];
            strata::kernels::ngram_rows(&tok, pv, 1, ss.ple.consts,
                                        m.ple_rows[buf].data() + t * strata::kernels::PLE_N_HEADS);
            pv[0] = pv[1];
            pv[1] = tok;
        }
        return ss.ple.table->gather_batch(m.ple_rows[buf].data(), (size_t) T, m.ple_emb_host[buf], e);
    };
    std::string ple_next_err;
    std::future<bool> ple_next;             // declared after everything it reads: an early return waits for it
    int ple_buf = 0;

    // the picks of each chunk's last tokens, counted once it is read (no layer split: a stage would count its layers only)
    bool counting = !picks_.count.empty() && LB == 0 && LE == g.n_layers && next_ == nullptr && hand_in_ == nullptr;
    const size_t picks_row = (size_t) core::tier::kPromptTokens * (size_t) K;
    if (counting && m.picks_host == nullptr &&
        cudaHostAlloc((void**) &m.picks_host, (size_t) g.n_layers * picks_row * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess) {
        cudaGetLastError();   // (the answer then starts from the counts it finds)
        m.picks_host = nullptr;
        counting = false;
    }
    for (int64_t c0 = 0; c0 < n; c0 += step) {
        if (should_stop && should_stop()) { err = "cancelled"; return false; }
        if (std::getenv("MANTISSA_TRACE")) { std::fprintf(stderr, "mantissa trace: prompt chunk %lld of %lld\n", (long long) c0, (long long) n); std::fflush(stderr); }
        const int64_t T = std::min(step, n - c0), p0 = pos0 + c0;
        ++stats_.chunks;
        pt.mark(kPfStart, cs);
        const auto tsetup = Clock::now();
        // ---- embeddings, broadcast to the four streams - or, in a later stage of a layer split, the rows the
        // previous stage handed on
        if (hand_in_ != nullptr) {
            if (cudaMemcpyAsync(m.R, hand_in_ + (size_t) c0 * D, (size_t) T * D * 4, cudaMemcpyHostToDevice, m.cs) !=
                cudaSuccess) {
                err = "prefill: the layer split's hand-off upload failed";
                return false;
            }
        }
        // C-4: the whole chunk's rows in one gather (the same per-element arithmetic as the per-token path, so the
        // same bits); a chunk with picture rows, or a token outside the table, takes the per-token path
        bool batched = hand_in_ == nullptr && m.tok_dev != nullptr;
        const core::NativeEmbed* nemb = core::native_embed();
        const core::WeightRef* wemb = nemb ? nullptr : m.wt->find("token_embd.weight");
        if (batched && nemb == nullptr &&
            (wemb == nullptr || wemb->codebook_iq4nl || wemb->ne0 != g.n_embd || wemb->group_elems <= 0 ||
             (wemb->code_bits != 2 && wemb->code_bits != 4 && wemb->code_bits != 8)))
            batched = false;
        for (int64_t t = 0; batched && t < T; ++t) {
            const int64_t tok = tokens[c0 + t];
            if ((embd_rows && embd_rows[p0 + t]) || tok < 0 || (wemb && tok >= wemb->ne1)) batched = false;
            else m.tok_host[(size_t) t] = (int32_t) tok;
        }
        if (batched) {
            if (cudaMemcpyAsync(m.tok_dev, m.tok_host.data(), (size_t) T * sizeof(int32_t), cudaMemcpyHostToDevice,
                                m.cs) != cudaSuccess) {
                err = "prefill: the token id upload failed";
                return false;
            }
            if (nemb) {
                nemb->gather_dev(m.tok_dev, T, m.emb, m.cs);
            } else {
                const auto* codes = (const uint8_t*) wemb->data;
                const auto* scales = (const float*) (codes + wemb->codes_bytes);
                const auto* offsets = wemb->has_offset ? (const float*) (codes + wemb->codes_bytes + wemb->scales_bytes)
                                                       : nullptr;
                strata::kernels::embedding_gather_dev(codes, scales, offsets, m.tok_dev, (int) T, wemb->ne0,
                                                      wemb->code_bits, wemb->code_bias, wemb->group_elems,
                                                      (uint64_t) (wemb->ne0 / (8 / wemb->code_bits)),
                                                      (uint64_t) (wemb->ne0 / wemb->group_elems), m.emb, m.cs);
            }
        }
        for (int64_t t = 0; hand_in_ == nullptr && !batched && t < T; ++t) {
            const float* row = embd_rows ? embd_rows[p0 + t] : nullptr;
            if (row) {
                if (cudaMemcpyAsync(m.emb + t * N, row, (size_t) N * 4, cudaMemcpyHostToDevice, m.cs) != cudaSuccess) {
                    err = "prefill: the image embedding upload failed";
                    return false;
                }
            } else if (!core::embed_row(*m.wt, g, tokens[c0 + t], m.emb + t * N, m.cs, err)) {
                return false;
            }
        }
        if (hand_in_ == nullptr) gr_broadcast(m.emb, m.R, T, m.cs);
        // ---- the PLE rows of the whole chunk, one batched SSD request on a thread (see ple_gather).  A later chunk's
        // were read ahead during the chunk before; the first chunk's are read beside layer 0 - they are needed from
        // layer 1 on, and reading them here first left the GPU idle for the whole read (as Strata does since its
        // measurement: ~0.4 s of a 32K prompt).  The same rows, uploaded in the same order on the compute stream.
        if (ple_on && !ple_next.valid())
            ple_next = std::async(std::launch::async, [&ple_gather, &ple_next_err, c0, b = ple_buf] {
                return ple_gather(c0, b, ple_next_err);
            });
        bool ple_pending = ple_on;
        // the chunk's rows onto the device just before layer 1 reads them, and the next chunk's read started
        auto ple_land = [&]() -> bool {
            if (!ple_pending) return true;
            ple_pending = false;
            const auto tp = Clock::now();
            if (!ple_next.get()) {
                err = ple_next_err;
                return false;
            }
            cudaMemcpyAsync(m.ple_emb, m.ple_emb_host[ple_buf], (size_t) T * N * 4, cudaMemcpyHostToDevice, m.cs);
            cudaEventRecord(m.ple_copied[ple_buf], m.cs);
            if (c0 + step < n) {
                cudaEventSynchronize(m.ple_copied[ple_buf ^ 1]);   // the other buffer's upload (a chunk ago) is done
                ple_next = std::async(std::launch::async, [&ple_gather, &ple_next_err, c1 = c0 + step, b = ple_buf ^ 1] {
                    return ple_gather(c1, b, ple_next_err);
                });
            }
            ple_buf ^= 1;
            stats_.ms_ple += ms_since(tp);
            return true;
        };
        // MANTISSA_PLE_BESIDE=0: the rows land before layer 0, as before (the A/B)
        static const bool ple_beside = [] { const char* v = std::getenv("MANTISSA_PLE_BESIDE"); return v == nullptr || v[0] != '0'; }();
        if (!ple_beside && !ple_land()) return false;
        for (int64_t t = 0; t < T; ++t) { prev[0] = prev[1]; prev[1] = (int32_t) tokens[c0 + t]; }
        // ---- the QSA step records of every position in the chunk
        for (int64_t t = 0; t < T; ++t) strata::kernels::qsa_step_fill(m.steps_host.data() + t * strata::kernels::kStepCount, p0 + t, s);
        cudaMemcpyAsync(m.steps_dev, m.steps_host.data(), (size_t) T * strata::kernels::kStepCount * 4,
                        cudaMemcpyHostToDevice, m.cs);

        int64_t qsa_index = 0, gdn_index = 0;
        for (int64_t l = 0; l < LB; ++l) (core::is_qsa_layer(g, l) ? qsa_index : gdn_index) += 1;
        // step 3: this chunk's stream - every non-resident expert of every layer, layer by layer in id order (entry
        // k lands in ring slot k % ring); a copy is issued once the entry `ring` before it is consumed (its slot's
        // `used` event recorded), so the copy stream never waits on an event that is not queued yet
        const strata::kernels::cpu::ExpertLayout& lay0 = strata::kernels::cpu::expert_layout();
        const bool stream_all = m.ring > STAGE && T >= STREAM_ALL_MIN && m.src != nullptr;
        // the CPU lane beside the GPU in a chunk that copies its experts after the routing (set_cpu_pool)
        static const bool share_env = [] {   // (MANTISSA_PREFILL_CPU=0: the GPU alone)
            const char* v = std::getenv("MANTISSA_PREFILL_CPU");
            return v == nullptr || v[0] != '0';
        }();
        cpu_share::Limits share_lim;
        share_lim.rows_layer = std::min<int64_t>(share_lim.rows_layer, T * K);
        const bool share_on = cpu_pool_ != nullptr && cpu_pool_->workers() > 1 && share_env && !stream_all && lay0.native &&
                              m.src != nullptr && LB == 0 && LE == g.n_layers && m.share_ready(T, share_lim.rows_layer);
        struct StreamEntry { int32_t l, e; const uint8_t* blob; int job; int32_t grp = 0; };
        std::vector<StreamEntry> seq;
        std::vector<size_t> seq_start;
        size_t issued = 0, consumed = 0;
        // D-5's issuer thread (below); the direct groups need it (their waits are on the host side of the thread)
        static const bool issuer_on = [] {
            const char* v = std::getenv("MANTISSA_PREFILL_ISSUER");
            return v == nullptr || std::atoi(v) != 0;
        }();
        // the direct groups: group G = (l - LB) * dg_groups + e / dg_size, in buffer G % dg_n; dg_end[G] is one past
        // its last streamed entry (0: none - a group of resident experts only)
        const bool dg = stream_all && m.dg_n > 0 && issuer_on;
        const int64_t dg_groups = dg ? (m.g->n_expert + m.dg_size - 1) / m.dg_size : 0;
        std::vector<size_t> dg_end(dg ? (size_t) ((LE - LB) * dg_groups) : 0, 0);
        bool dg_live0[RING_MAX] = {};   // the buffers' state at this chunk's start, for the issuer thread
        if (dg != m.last_dg) {
            // the slots and the groups share the ring's block and its events: a chunk that switches between them (a
            // prompt's short last chunk) starts once the previous chunk's copies and products are done with it
            if (cudaStreamSynchronize(m.cs) != cudaSuccess || cudaStreamSynchronize(m.copy) != cudaSuccess) {
                err = "prefill: the stream failed";
                return false;
            }
            for (int i = 0; i < RING_MAX; ++i) m.stage_live[i] = m.dg_live[i] = false;
            m.last_dg = dg;
        }
        if (dg) {
            for (int i = 0; i < m.dg_n; ++i) dg_live0[i] = m.dg_live[i];
            // the tails after each buffer's last expert (MMQ_TAIL): what MMQ may read past a group, finite
            for (int i = 0; i < m.dg_n; ++i) {
                uint8_t* b = m.ring_block + (size_t) i * m.dg_stride;
                cudaMemsetAsync(b + (size_t) m.dg_size * mmq_plan().gu_max, 0, MMQ_TAIL, m.cs);
                cudaMemsetAsync(b + m.dg_gu_bytes + (size_t) m.dg_size * mmq_plan().d_max, 0, MMQ_TAIL, m.cs);
            }
        }
        if (stream_all) {
            seq_start.assign((size_t) g.n_layers + 1, 0);
            std::vector<Stager::Job> js;
            for (int64_t l = LB; l < LE; ++l) {
                seq_start[(size_t) l] = seq.size();
                for (int32_t e = 0; e < m.g->n_expert; ++e) {
                    if (m.host_res && m.cache && m.host_res[(size_t) l * m.g->n_expert + e] >= 0) continue;
                    // (an expert a staging source assembles on demand has no lasting pointer: the stager copies it)
                    const bool lasting = m.src->stable(l, e);
                    const uint8_t* b = lasting ? m.src->blob(l, e) : nullptr;
                    if (lasting && !b) { err = "prefill: expert source has no blob"; return false; }
                    int job = -1;
                    if (!lasting || !m.src->pinned(l, e)) {
                        job = (int) js.size();
                        js.push_back({b, (size_t) lay0.blob_bytes(l), (int32_t) l, e});
                    }
                    const int32_t grp = dg ? (int32_t) ((l - LB) * dg_groups + e / m.dg_size) : 0;
                    seq.push_back({(int32_t) l, e, b, job, grp});
                    if (dg) dg_end[(size_t) grp] = seq.size();
                }
            }
            for (int64_t l = LE; l <= g.n_layers; ++l) seq_start[(size_t) l] = seq.size();
            m.stager->start(std::move(js));
        }
        struct StagerDone {
            Stager* st;
            ~StagerDone() { if (st) st->finish(); }
        } chunk_stager_done{stream_all ? m.stager.get() : nullptr};
        auto issue_until = [&](size_t limit) {
            limit = std::min(limit, seq.size());
            while (issued < limit) {
                const StreamEntry& en = seq[issued];
                const int sl = (int) (issued % (size_t) m.ring);
                const auto th = Clock::now();
                const size_t bytes = (size_t) lay0.blob_bytes(en.l);
                if (m.stage_live[sl]) cudaStreamWaitEvent(m.copy, m.used[sl], 0);
                if (en.job < 0) {
                    cudaMemcpyAsync(m.stage_dev[sl], en.blob, bytes, cudaMemcpyHostToDevice, m.copy);
                    ++stats_.experts_dma;
                } else {
                    const uint8_t* hb = m.stager->wait(en.job);
                    cudaMemcpyAsync(m.stage_dev[sl], hb, bytes, cudaMemcpyHostToDevice, m.copy);
                    m.stager->issued_one(en.job, m.copy);
                }
                cudaEventRecord(m.copied[sl], m.copy);
                m.stage_live[sl] = true;
                stats_.ms_experts_host += ms_since(th);
                ++stats_.experts_streamed;
                ++issued;
            }
        };
        // D-5: the stream is issued by its own host thread, so the thread launching the layers' kernels never waits
        // behind a host copy of an unpinned blob (that wait left the GPU idle: the 'wait copy' / 'dequant' time of the
        // i-quant prompts).  The same copies in the same order into the same slots, and a slot is refilled only once
        // the compute stream has recorded that it is done with it: the same results.  MANTISSA_PREFILL_ISSUER=0: inline.
        std::atomic<size_t> a_issued{0}, a_consumed{0};
        std::atomic<int64_t> a_groups{0};   // the direct groups the products have released (their `used` recorded)
        std::atomic<bool> a_stop{false};
        double iss_ms = 0;
        int64_t iss_streamed = 0, iss_dma = 0;
        std::thread issuer;
        struct IssuerJoin {
            std::atomic<bool>* stop;
            std::thread* t;
            ~IssuerJoin() { if (t->joinable()) { stop->store(true); t->join(); } }
        } issuer_join{&a_stop, &issuer};
        const bool threaded_issue = stream_all && issuer_on;
        if (dg) {
            // the direct groups' copies: group G's experts into buffer G % dg_n once the products released group
            // G - dg_n there (its `used` event is recorded before a_groups passes it), gate/up and down each to its
            // place; `copied` marks the group's last copy
            issuer = std::thread([&] {
                const core::OnDevice od(m.device);
                int64_t open_grp = -1;
                for (size_t idx = 0; idx < seq.size(); ++idx) {
                    const StreamEntry& en = seq[idx];
                    const int64_t G = en.grp;
                    const int buf = (int) (G % m.dg_n);
                    if (G != open_grp) {
                        while (G >= a_groups.load(std::memory_order_acquire) + m.dg_n) {
                            if (a_stop.load(std::memory_order_acquire)) return;
                            std::this_thread::yield();
                        }
                        if (G >= m.dg_n || dg_live0[buf]) cudaStreamWaitEvent(m.copy, m.used[buf], 0);
                        open_grp = G;
                    }
                    const auto th = Clock::now();
                    const auto& f = lay0.fmt[(size_t) en.l];
                    const size_t q = (size_t) (en.e % m.dg_size);
                    uint8_t* gb = m.ring_block + (size_t) buf * m.dg_stride;
                    const uint8_t* from = en.blob;
                    if (en.job >= 0) from = m.stager->wait(en.job);
                    else ++iss_dma;
                    cudaMemcpyAsync(gb + q * f.down_off, from, f.down_off, cudaMemcpyHostToDevice, m.copy);
                    cudaMemcpyAsync(gb + m.dg_gu_bytes + q * (f.bytes - f.down_off), from + f.down_off,
                                    f.bytes - f.down_off, cudaMemcpyHostToDevice, m.copy);
                    if (en.job >= 0) m.stager->issued_one(en.job, m.copy);
                    if (idx + 1 == dg_end[(size_t) G]) cudaEventRecord(m.copied[buf], m.copy);
                    iss_ms += ms_since(th);
                    ++iss_streamed;
                    a_issued.store(idx + 1, std::memory_order_release);
                }
            });
        } else if (threaded_issue) {
            issuer = std::thread([&] {
                const core::OnDevice od(m.device);
                for (size_t idx = 0; idx < seq.size(); ++idx) {
                    while (idx >= a_consumed.load(std::memory_order_acquire) + (size_t) m.ring) {
                        if (a_stop.load(std::memory_order_acquire)) return;
                        std::this_thread::yield();
                    }
                    const StreamEntry& en = seq[idx];
                    const int sl = (int) (idx % (size_t) m.ring);
                    const auto th = Clock::now();
                    const size_t bytes = (size_t) lay0.blob_bytes(en.l);
                    if (m.stage_live[sl]) cudaStreamWaitEvent(m.copy, m.used[sl], 0);
                    if (en.job < 0) {
                        cudaMemcpyAsync(m.stage_dev[sl], en.blob, bytes, cudaMemcpyHostToDevice, m.copy);
                        ++iss_dma;
                    } else {
                        const uint8_t* hb = m.stager->wait(en.job);
                        cudaMemcpyAsync(m.stage_dev[sl], hb, bytes, cudaMemcpyHostToDevice, m.copy);
                        m.stager->issued_one(en.job, m.copy);
                    }
                    cudaEventRecord(m.copied[sl], m.copy);
                    m.stage_live[sl] = true;
                    iss_ms += ms_since(th);
                    ++iss_streamed;
                    a_issued.store(idx + 1, std::memory_order_release);
                }
            });
        } else if (stream_all) {
            issue_until((size_t) m.ring);   // layer 0's first experts, behind the embedding and the PLE
        }
        // the consumer's side: entry k's copy is on the copy stream (the thread issued it), then k is given back
        auto wait_issued = [&](size_t k) {
            if (!threaded_issue) return;
            while (a_issued.load(std::memory_order_acquire) <= k) std::this_thread::yield();
        };
        auto give_back = [&](size_t upto) {
            if (threaded_issue) a_consumed.store(upto, std::memory_order_release);
            else issue_until(upto + (size_t) m.ring);
        };
        host_setup_ms += ms_since(tsetup);
        bool normed = false;   // F-2: the previous half's write already normed R for this half (grs, xn16)
        for (int64_t l = LB; l < LE; ++l) {
            core::progress_beat();   // the serve watchdog: a prompt chunk of 8192 tokens is still moving
            const core::LayerView v(*m.wt, l);
            // ---- the PLE block at layer 1, token by token (its conv reads the previous tokens' rows)
            if (l == 1 && ple_on && !ple_land()) return false;
            if (l == 1 && ple_on && ple_batch) {
                // the whole chunk at once, in sub-batches carved from the idle scratch region: the key and value
                // projections as GEMMs (a token at a time they re-read ~52 MB of BF16 key per token on the IQ
                // files), the rest with the per-token kernels' arithmetic (native_ple_postops_batch)
                pt.mark(kPfPle, cs);
                const auto tp = Clock::now();
                const strata::kernels::PleWeights& pw = ss.ple.w;
                const int64_t HD = D;   // hc_dim: the PLE key's width
                const uint64_t per_token = (uint64_t) (3 * HD + N + 4) * 4 + (uint64_t) N * 2 + 4096;
                const int64_t SB = std::min<int64_t>(T, (int64_t) (m.region_bytes / per_token));
                for (int64_t s0 = 0; s0 < T; s0 += SB) {
                    const int64_t nb = std::min(SB, T - s0);
                    uint8_t* q = m.region;
                    auto carve_f = [&](size_t n) { float* p = (float*) q; q += (n * 4 + 255) & ~(size_t) 255; return p; };
                    float* key = carve_f((size_t) nb * HD);
                    float* qn = carve_f((size_t) nb * HD);
                    float* gated = carve_f((size_t) nb * HD);
                    float* val = carve_f((size_t) nb * N);
                    float* gate = carve_f((size_t) nb * 4);
                    uint16_t* e16 = (uint16_t*) carve_f((size_t) nb * N / 2);
                    const float* emb = m.ple_emb + s0 * N;
                    if (pw.key_bf16 != nullptr) {
                        to_bf16(emb, e16, nb * N, m.cs);
                        m.gemm.bf16(e16, pw.key_bf16, key, nb, HD, N);
                    } else {
                        to_f16(emb, e16, nb * N, m.cs);
                        m.gemm.native(e16, pw.key_native_type, pw.key_native_data, key, nb, HD, N);
                        to_bf16(emb, e16, nb * N, m.cs);
                    }
                    m.gemm.bf16(e16, pw.value_bf16, val, nb, N, N);
                    try {
                        strata::kernels::native_ple_postops_batch(key, m.R + s0 * D, val, ss.ple.hist, pw, qn, gated,
                                                                  gate, (int) nb, m.cs);
                    } catch (const std::exception& e) { err = std::string("prefill PLE: ") + e.what(); return false; }
                }
                stats_.ms_ple += ms_since(tp);
            } else if (l == 1 && ple_on) {
                pt.mark(kPfPle, cs);
                const auto tp = Clock::now();
                for (int64_t t = 0; t < T; ++t) {
                    strata::kernels::PleOut po;
                    po.normalized = m.ple_norm;
                    po.result = m.R + t * D;
                    try {
                        strata::kernels::ple_block(m.ple_emb + t * N, m.R + t * D, ss.ple.hist, ss.ple.w, po,
                                                   ss.ple.scratch, m.cs);
                    } catch (const std::exception& e) { err = std::string("prefill PLE: ") + e.what(); return false; }
                    strata::kernels::ple_history_advance(ss.ple.hist, m.ple_norm, m.cs);
                }
                stats_.ms_ple += ms_since(tp);
            }
            for (int half = 0; half < 2; ++half) {
                // ---- the hyper-connection read of this half
                const char* pre = half == 0 ? "hc_attn_" : "hc_ffn_";
                const std::string sn = std::string(pre) + "norm.weight", sd = std::string(pre) + "down.weight",
                                  su = std::string(pre) + "up.weight", si = std::string(pre) + "inject.weight";
                const core::WeightRef *wn = need(v, sn.c_str(), err), *wd = need(v, sd.c_str(), err),
                                      *wu = need(v, su.c_str(), err), *wi = need(v, si.c_str(), err);
                if (!wn || !wd || !wu || !wi) return false;
                pt.mark(kPfHc, cs);
                if (gr_unfused()) gr_norm(m.R, (const float*) wn->data, EPS, m.xn, m.xn16, T, m.cs);
                else if (!normed) gr_norm_rs(m.R, (const float*) wn->data, EPS, m.grs, m.xn16, T, m.cs);
                normed = false;
                pt.mark(kPfHcDown, cs);
                // (the down and inject products stay on BF16 cuBLAS: on MMQ, from the BF16 rows, they were 78 ms slower at
                // 21K on the 8 GB laptop - 256 and 8 output rows over 8,192 columns keep few of its tiles busy)
                if (!hc_proj(m.gemm, wd, m.xn16, m.lo, T, sd, err)) return false;
                gr_silu(m.lo, m.lo16, T, m.cs);
                pt.mark(kPfHcUp, cs);
                // the FP32 `mixed` has readers only in the MoE half (its activations) and at a --dflash2 tap
                bool tap_here = false;
                if (half == 0 && df_taps_ != nullptr && !df_output_)
                    for (size_t k = 0; k < df_targets_.size(); ++k) tap_here = tap_here || (int64_t) df_targets_[k] + 1 == l;
                bool upmixed = false;
                if (hc_upmix() && !gr_unfused() && T >= hc_upmix_min_t() && wu->ne0 == LR && wu->ne1 == D) {
                    // the up weight in BF16: the pack's copy, or (MANTISSA_HC_NATIVE) the GGUF's Q8_0 blocks dequantized
                    // into the GEMM scratch as hc_proj does, the same values
                    const uint16_t* wu16 = nullptr;
                    if (!core::hc_q8(wu)) {
                        if (wu->kind == core::WeightKind::Bf16InF32 && wu->data) wu16 = (const uint16_t*) wu->data;
                    } else if (D * LR <= m.gemm.scratch_elems()) {
                        strata::kernels::dequant_bf16(wu->native_type, wu->native_data, 0, D, LR, m.gemm.scratch(), m.cs);
                        wu16 = m.gemm.scratch();
                    }
                    if (wu16 != nullptr)
                        upmixed = gr_upmix(m.lo16, wu16, m.R, m.grs, (const float*) wn->data,
                                           half == 1 || tap_here ? m.mixed : nullptr, m.mixed_bf, m.mixed_h, T, m.cs);
                }
                if (!upmixed && !hc_proj(m.gemm, wu, m.lo16, m.gated, T, su, err)) return false;
                pt.mark(kPfHcInj, cs);
                if (!hc_proj(m.gemm, wi, m.xn16, m.inj, T, si, err)) return false;
                pt.mark(kPfHcMix, cs);
                if (upmixed) {
                } else if (gr_unfused()) {
                    gr_mix(m.xn, m.gated, m.mixed, m.mixed_bf, T, m.cs, m.mixed_h);
                } else {
                    gr_mix_r(m.R, m.grs, (const float*) wn->data, m.gated, m.mixed, m.mixed_bf, T, m.cs, m.mixed_h);
                }
                if (tap_here)   // --dflash2: the chunk's last rows of a target layer's tap
                    for (size_t k = 0; k < df_targets_.size(); ++k)
                        if ((int64_t) df_targets_[k] + 1 == l) {
                            const int64_t nt = std::min<int64_t>(T, df_rows_);
                            cudaMemcpy2DAsync(df_taps_ + k * N, (size_t) df_ld_ * 4, m.mixed + (T - nt) * N, (size_t) N * 4,
                                              (size_t) N * 4, (size_t) nt, cudaMemcpyDeviceToDevice, m.cs);
                        }

                if (half == 0 && !core::is_qsa_layer(g, l)) {
                    // ======================= GDN =======================
                    const core::WeightRef *wqkv = need(v, "attn_qkv.weight", err), *wg = need(v, "attn_gate.weight", err),
                                          *wo = need(v, "ssm_out.weight", err), *wa = need(v, "ssm_alpha.weight", err),
                                          *wb = need(v, "ssm_beta.weight", err), *wc = need(v, "ssm_conv1d.weight", err),
                                          *wnm = need(v, "ssm_norm.weight", err), *wdt = need(v, "ssm_dt.bias", err),
                                          *wsa = need(v, "ssm_a", err);
                    if (!wqkv || !wg || !wo || !wa || !wb || !wc || !wnm || !wdt || !wsa) return false;
                    pt.mark(kPfGdn, cs);
                    float* state = ss.gdn_state + (size_t) gdn_index * gdn_floats;
                    float* conv = state + (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
                    if (!nproj(m.mixed_h, T, {{wqkv, m.qkv}, {wg, m.z}}, v, {"attn_qkv.weight", "attn_gate.weight"}))
                        return false;
                    if (!bf16_proj(m.gemm, wa, m.mixed_bf, m.ab, T, v.name("ssm_alpha.weight"), err, 2 * HV)) return false;
                    if (!bf16_proj(m.gemm, wb, m.mixed_bf, m.ab + HV, T, v.name("ssm_beta.weight"), err, 2 * HV)) return false;
                    pt.mark(kPfGdnConv, cs);   // "gdn" is the projections in; the rest on their own lines
                    gdn_gates(m.ab, (const float*) wdt->data, (const float*) wsa->data, m.gate, m.beta, T, m.cs);
                    gdn_conv(conv, m.qkv, (const float*) wc->data, m.hbuf, T, EPS, m.cs);
                    pt.mark(kPfGdnRec, cs);
                    gdn_recurrence(state, m.hbuf, m.gate, m.beta, m.z, (const float*) wnm->data, EPS, m.y, m.y_h, T, m.cs);
                    pt.mark(kPfGdnOut, cs);
                    if (!nproj(m.y_h, T, {{wo, m.bo}}, v, {"ssm_out.weight"})) return false;
                    ++gdn_index;
                } else if (half == 0) {
                    // ======================= QSA =======================
                    const core::QsaState& st = ss.qsa_states[qsa_index];
                    const core::WeightRef *wq = need(v, "attn_q.weight", err), *wk = need(v, "attn_k.weight", err),
                                          *wv = need(v, "attn_v.weight", err), *wo = need(v, "attn_output.weight", err),
                                          *wik = need(v, "indexer.k_proj.weight", err),
                                          *wiq = need(v, "indexer.q_proj.weight", err),
                                          *wqn = need(v, "attn_q_norm.weight", err), *wkn = need(v, "attn_k_norm.weight", err),
                                          *wiqn = need(v, "indexer.q_norm.weight", err),
                                          *wikn = need(v, "indexer.k_norm.weight", err);
                    if (!wq || !wk || !wv || !wo || !wik || !wiq || !wqn || !wkn || !wiqn || !wikn) return false;
                    pt.mark(kPfQsa, cs);
                    // (attn_k / attn_v are BF16 in GSQ-RCO: the FP16 path; attn_q on its own to MMQ)
                    if (!nproj(m.mixed_h, T, {{wk, m.Kc}, {wv, m.Vc}}, v, {"attn_k.weight", "attn_v.weight"})) return false;
                    if (!nproj(m.mixed_h, T, {{wq, m.Qf}}, v, {"attn_q.weight"})) return false;
                    if (!bf16_proj(m.gemm, wik, m.mixed_bf, m.idx_raw, T, v.name("indexer.k_proj.weight"), err)) return false;
                    if (!bf16_proj(m.gemm, wiq, m.mixed_bf, m.q_idx, T, v.name("indexer.q_proj.weight"), err)) return false;
                    rms_rows(m.Kc, (const float*) wkn->data, T * 2, 256, 256, EPS, m.cs);
                    rope(m.Kc, T, 2, 256, 512, p0, (float) strata::kernels::qsa_freq_base(), m.cs);
                    // KV streaming: this layer's cells [0, p0) come in from the host copy to the staging pool, and the
                    // chunk's cells go to the host copy, the staging pool, and the VRAM slots of resident blocks
                    const bool staged = st.kv_mode == 1;
                    if (staged) {
                        pt.mark(kPfKvStage, cs);
                        strata::kernels::kv_stage_from_host(pools_of(m.stage, m.ident_table, st.kv_nvfp4), st.host,
                                                            core::qsa_kv_format(st),
                                                            (p0 + s.page_size - 1) / s.page_size, s, m.cs);
                        pt.mark(kPfQsa, cs);
                    }
                    if (st.kv_hybrid) {   // K8V4: K INT8 unrotated, V rotated Q4_0 (only V and the output rotate)
                        strata::kernels::fwht256_inplace_cuda(m.Vc, T * 2, m.cs);
                        kv_append(m.Kc, m.Kc, T, p0, st.page_table, s.page_size, nullptr, nullptr,
                                  st.k_q, st.k_q, st.k_scale, st.k_scale, m.cs, nullptr,   // mode 0: no host mirror
                                  staged ? &m.stage : nullptr);
                        strata::kernels::kv_append_q4(st.v_q4, st.v_q4, st.page_table, p0, T, m.Vc, m.Vc, s, m.cs,
                                                      nullptr, staged ? &m.stage : nullptr);
                    } else if (st.kv_q4) {   // Q4_0 KV (kv_q4.hpp): rotated K and V, the queries below too, the output back
                        if (st.kv_rotate) {   // (NVFP4, kv_nvfp4.hpp: unrotated unless MANTISSA_KV_NVFP4_ROTATE=1)
                            strata::kernels::fwht256_inplace_cuda(m.Kc, T * 2, m.cs);
                            strata::kernels::fwht256_inplace_cuda(m.Vc, T * 2, m.cs);
                        }
                        if (st.kv_nvfp4)
                            strata::kernels::kv_append_nvfp4(st.k_q4, st.v_q4, st.page_table, p0, T, m.Kc, m.Vc, s, m.cs,
                                                             &st.host, staged ? &m.stage : nullptr);
                        else
                            strata::kernels::kv_append_q4(st.k_q4, st.v_q4, st.page_table, p0, T, m.Kc, m.Vc, s, m.cs,
                                                          &st.host, staged ? &m.stage : nullptr);
                    } else {
                        kv_append(m.Kc, m.Vc, T, p0, st.page_table, s.page_size, st.kv_int8 ? nullptr : st.k_pool,
                                  st.kv_int8 ? nullptr : st.v_pool, st.k_q, st.v_q, st.k_scale, st.v_scale, m.cs,
                                  &st.host, staged ? &m.stage : nullptr);
                    }
                    split_q(m.Qf, m.q, T, m.cs);
                    rms_rows(m.q, (const float*) wqn->data, T * QH, 256, 256, EPS, m.cs);
                    rope(m.q, T, QH, 256, QA, p0, (float) strata::kernels::qsa_freq_base(), m.cs);
                    if (st.kv_rotate) strata::kernels::fwht256_inplace_cuda(m.q, T * QH, m.cs);
                    rms_rows(m.q_idx, (const float*) wiqn->data, T * 4, 128, 128, EPS, m.cs);
                    rope(m.q_idx, T, 4, 128, 512, p0, (float) strata::kernels::qsa_freq_base(), m.cs);
                    // the indexer appends, token by token; then scores + selection for many queries at once:
                    // a query reads completed blocks (final once completed) and `dead` for its own tail block
                    const strata::kernels::QsaIndexerBuffers ib{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos};
                    pt.mark(kPfQsaIdx, cs);
                    // C-2: the chunk's appends in three launches instead of one per token (the same end state:
                    // the queries below read it only after the whole chunk is appended). MANTISSA_INDEXER_PER_TOKEN=1: the old
                    try {
                        static const bool per_token = std::getenv("MANTISSA_INDEXER_PER_TOKEN") != nullptr;
                        if (!per_token) {
                            strata::kernels::native_qsa_indexer_append_batch(m.idx_raw, T, p0, 0, (const float*) wikn->data,
                                                                             EPS, ib, s, st.max_cells,
                                                                             (float) strata::kernels::qsa_freq_base(), m.cs);
                        }
                        for (int64_t t = 0; per_token && t < T; ++t) {
                            const int32_t* step_t = m.steps_dev + t * strata::kernels::kStepCount;
                            strata::kernels::native_qsa_indexer_append(m.idx_raw + t * 128, step_t + strata::kernels::kStepPos, 0,
                                                                       (const float*) wikn->data, EPS, ib, s, st.max_cells,
                                                                       (float) strata::kernels::qsa_freq_base(), m.cs);
                        }
                    } catch (const std::exception& e) { err = std::string("prefill indexer: ") + e.what(); return false; }
                    pt.mark(kPfQsaSel, cs);
                    for (int64_t t0 = 0; t0 < T; t0 += m.sel_batch) {
                        const int64_t nb = std::min(m.sel_batch, T - t0);
                        const int32_t* steps0 = m.steps_dev + t0 * strata::kernels::kStepCount;
                        // C-1: the grid reaches the batch's last query's n_bid (they rise with the position)
                        const int64_t active = (int64_t) m.steps_host[(size_t) ((t0 + nb - 1) * strata::kernels::kStepCount +
                                                                                strata::kernels::kStepNBid)] + 1;
                        // the scores on tensor cores (3xTF32: FP32-level, not bitwise); MANTISSA_SELECT_OLD=1: the warp kernel
                        static const bool old_sel = std::getenv("MANTISSA_SELECT_OLD") != nullptr;
                        if (old_sel || !strata::kernels::qsa_block_scores_tc(st.idx_pooled, st.idx_dead, m.q_idx + t0 * 512,
                                                                             steps0, nb, m.max_blocks, s, m.sel_scores,
                                                                             m.cs, active))
                            strata::kernels::qsa_block_scores(st.idx_pooled, st.idx_dead, m.q_idx + t0 * 512, steps0, nb,
                                                              m.max_blocks, s, m.sel_scores, m.cs, active);
                        strata::kernels::qsa_block_topk(m.sel_scores, steps0, nb, m.max_blocks, m.cap, s,
                                                        m.sel_ids + t0 * m.cap, m.cs);
                    }
                    // MANTISSA_SEL_OVERLAP (debug, D-1's question): how much do neighbouring queries' selections share?
                    // Per tile of 16 queries: the union of their selected cells against the sum of their widths.
                    if (static const bool ovl = std::getenv("MANTISSA_SEL_OVERLAP") != nullptr; ovl && qsa_index == 0) {
                        std::vector<int32_t> ids((size_t) (T * m.cap));
                        cudaMemcpyAsync(ids.data(), m.sel_ids, ids.size() * 4, cudaMemcpyDeviceToHost, m.cs);
                        cudaStreamSynchronize(m.cs);
                        double sum_w = 0, sum_u = 0;
                        for (int64_t t0 = 0; t0 + 16 <= T; t0 += 16) {
                            std::vector<int32_t> u;
                            for (int64_t t = t0; t < t0 + 16; ++t) {
                                const int64_t w = m.steps_host[(size_t) (t * strata::kernels::kStepCount + strata::kernels::kStepWidth)];
                                sum_w += (double) w;
                                u.insert(u.end(), ids.begin() + t * m.cap, ids.begin() + t * m.cap + w);
                            }
                            std::sort(u.begin(), u.end());
                            sum_u += (double) (std::unique(u.begin(), u.end()) - u.begin());
                        }
                        std::fprintf(stderr, "mantissa prefill: selection overlap at %lld: 16-query tiles read %.1f%% of the "
                                             "cells one query at a time does\n", (long long) p0, sum_w > 0 ? 100.0 * sum_u / sum_w : 0.0);
                    }
                    // MANTISSA_IDX_FP16_CHECK: would FP16 pooled indexer keys select the same cells? (the KV-streaming
                    // design's last question). Every query is selected again from the pooled keys and `dead` rounded
                    // to fp16 (exactly what an fp16 store reads back); the agreement with the fp32 selection is
                    // printed cumulatively after each chunk's last QSA layer. Debug: syncs per layer.
                    if (static const bool f16chk = std::getenv("MANTISSA_IDX_FP16_CHECK") != nullptr; f16chk) {
                        static float *pooled16 = nullptr, *dead16 = nullptr;
                        static int32_t* ids16 = nullptr;
                        static double shared = 0, cells = 0;
                        static long long queries = 0, same = 0, sel_queries = 0;
                        const int64_t rows = st.idx_pooled_rows;
                        if (pooled16 == nullptr &&
                            (cudaMalloc((void**) &pooled16, (size_t) rows * s.idx_dim * 4) != cudaSuccess ||
                             cudaMalloc((void**) &dead16, (size_t) s.idx_dim * 4) != cudaSuccess ||
                             cudaMalloc((void**) &ids16, (size_t) (m.T * m.cap) * 4) != cudaSuccess)) {
                            err = "MANTISSA_IDX_FP16_CHECK: no room for its buffers";
                            return false;
                        }
                        round_f16(st.idx_pooled, pooled16, rows * s.idx_dim, m.cs);
                        round_f16(st.idx_dead, dead16, s.idx_dim, m.cs);
                        for (int64_t t0 = 0; t0 < T; t0 += m.sel_batch) {
                            const int64_t nb = std::min(m.sel_batch, T - t0);
                            const int32_t* steps0 = m.steps_dev + t0 * strata::kernels::kStepCount;
                            strata::kernels::qsa_block_scores(pooled16, dead16, m.q_idx + t0 * 512, steps0, nb,
                                                              m.max_blocks, s, m.sel_scores, m.cs);
                            strata::kernels::qsa_block_topk(m.sel_scores, steps0, nb, m.max_blocks, m.cap, s,
                                                            ids16 + t0 * m.cap, m.cs);
                        }
                        std::vector<int32_t> a((size_t) (T * m.cap)), b((size_t) (T * m.cap));
                        cudaMemcpyAsync(a.data(), m.sel_ids, a.size() * 4, cudaMemcpyDeviceToHost, m.cs);
                        cudaMemcpyAsync(b.data(), ids16, b.size() * 4, cudaMemcpyDeviceToHost, m.cs);
                        cudaStreamSynchronize(m.cs);
                        for (int64_t t = 0; t < T; ++t) {
                            const int64_t w = m.steps_host[(size_t) (t * strata::kernels::kStepCount + strata::kernels::kStepWidth)];
                            const int32_t *x = a.data() + t * m.cap, *y = b.data() + t * m.cap;
                            int64_t i = 0, j = 0, c = 0;
                            while (i < w && j < w) {
                                if (x[i] == y[j]) { ++c; ++i; ++j; } else if (x[i] < y[j]) ++i; else ++j;
                            }
                            ++queries;
                            same += c == w;
                            if (p0 + t + 1 > m.cap) { ++sel_queries; shared += (double) c; cells += (double) w; }
                        }
                        if (qsa_index + 1 == g.n_qsa_layers())
                            std::fprintf(stderr, "mantissa prefill: FP16 indexer keys: %lld of %lld selections identical; "
                                                 "where the selection is sparse, %.4f%% of cells shared (%lld queries)\n",
                                         same, queries, cells > 0 ? 100.0 * shared / cells : 100.0, sel_queries);
                    }
                    // MANTISSA_QSA_DUMP=<file>: append every QSA layer's selected cells for the prompt's last
                    // MANTISSA_QSA_DUMP_LAST (4096) positions - records of int32 {qsa layer, pos0, T, cap} + T*cap cells,
                    // for tools/qsa_locality.py (how local the sparse attention's reads are: the KV-streaming question)
                    if (static const char* dump = std::getenv("MANTISSA_QSA_DUMP"); dump != nullptr) {
                        static const long long last = std::getenv("MANTISSA_QSA_DUMP_LAST")
                                                          ? std::atoll(std::getenv("MANTISSA_QSA_DUMP_LAST")) : 4096;
                        if (p0 + T > pos0 + n - last) {
                            std::vector<int32_t> h((size_t) (T * m.cap));
                            cudaMemcpyAsync(h.data(), m.sel_ids, h.size() * 4, cudaMemcpyDeviceToHost, m.cs);
                            cudaStreamSynchronize(m.cs);
                            if (std::FILE* f = std::fopen(dump, "ab")) {
                                const int32_t hdr[4] = {(int32_t) qsa_index, (int32_t) p0, (int32_t) T, (int32_t) m.cap};
                                std::fwrite(hdr, 4, 4, f);
                                std::fwrite(h.data(), 4, h.size(), f);
                                std::fclose(f);
                            }
                        }
                    }
                    const strata::kernels::QsaAttnPools pools = staged ? pools_of(m.stage, m.ident_table, st.kv_nvfp4)
                                                                       : core::qsa_attn_pools(st);
                    pt.mark(kPfQsaAttn, cs);
                    // perf-review D-1: the whole chunk on tensor cores, one block per (query, KV head), FP32-level
                    // accuracy but not bitwise (qsa_prompt_attn.hpp). Q4_0 KV, or MANTISSA_PROMPT_ATTN_OLD=1: the
                    // decode kernel, 32 queries at a time (K8V4 runs the tensor kernel's mode 3: INT8 K,
                    // V dequantized from its q4_0 blocks to fp16 at gather)
                    static const bool old_attn = std::getenv("MANTISSA_PROMPT_ATTN_OLD") != nullptr;
                    if (old_attn || !strata::kernels::qsa_prompt_attn_batch(m.q, pools, m.sel_ids, m.steps_dev, m.cap, s,
                                                                            m.attn, T, m.cs))
                        for (int64_t t0 = 0; t0 < T; t0 += m.attn_batch) {
                            const int64_t nb = std::min(m.attn_batch, T - t0);
                            strata::kernels::qsa_decode_attn_batch(m.q + t0 * QA, pools, m.sel_ids + t0 * m.cap,
                                                                   m.steps_dev + t0 * strata::kernels::kStepCount, m.cap,
                                                                   s, m.attn_scratch, m.attn + t0 * QA, nb, m.cs);
                        }
                    if (st.kv_rotate || st.kv_hybrid) strata::kernels::fwht256_inplace_cuda(m.attn, T * QH, m.cs);
                    pt.mark(kPfQsa, cs);
                    gate_attn(m.attn, m.Qf, m.attn_h, T, m.cs);
                    if (!nproj(m.attn_h, T, {{wo, m.bo}}, v, {"attn_output.weight"})) return false;
                    ++qsa_index;
                } else {
                    // ======================= MoE =======================
                    const core::WeightRef *wr = need(v, "ffn_gate_inp.weight", err),
                                          *wgi = need(v, "ffn_gate_inp_shexp.weight", err),
                                          *wsg = need(v, "ffn_gate_shexp.weight", err),
                                          *wsu = need(v, "ffn_up_shexp.weight", err),
                                          *wsd = need(v, "ffn_down_shexp.weight", err);
                    if (!wr || !wgi || !wsg || !wsu || !wsd) return false;
                    // the lane's copy of the experts' input leaves on the copy stream while the router and the shared
                    // expert run; it takes experts only where the layer has some outside the VRAM
                    Impl::Share& sh = m.share;
                    const int32_t* res_l = m.host_res && m.cache ? m.host_res + (size_t) l * m.g->n_expert : nullptr;
                    const bool share_l = share_on && (res_l == nullptr || std::any_of(res_l, res_l + m.g->n_expert,
                                                                                      [](int32_t slot) { return slot < 0; }));
                    if (share_l) {
                        cudaEventRecord(sh.x_ready, m.cs);
                        cudaStreamWaitEvent(m.copy, sh.x_ready, 0);
                        cudaMemcpyAsync(sh.x, m.mixed, (size_t) (T * N) * sizeof(float), cudaMemcpyDeviceToHost, m.copy);
                        cudaEventRecord(sh.x_done, m.copy);
                        cudaStreamQuery(m.copy);   // (submitted now, not at the next wait)
                    }
                    pt.mark(kPfRouter, cs);
                    if (!bf16_proj(m.gemm, wr, m.mixed_bf, m.logits, T, v.name("ffn_gate_inp.weight"), err)) return false;
                    route(m.logits, m.ids, m.w, T, m.g->n_expert, K, m.cs);
                    if (counting) {
                        const int64_t w = std::min<int64_t>(T, core::tier::kPromptTokens);
                        cudaMemcpyAsync(m.picks_host + (size_t) l * picks_row, m.ids + (size_t) ((T - w) * K), (size_t) (w * K) * 4,
                                        cudaMemcpyDeviceToHost, m.cs);
                    }
                    if (core::picks::file() != nullptr) {
                        std::vector<int32_t> h((size_t) (T * K));
                        cudaMemcpyAsync(h.data(), m.ids, h.size() * 4, cudaMemcpyDeviceToHost, m.cs);
                        cudaStreamSynchronize(m.cs);
                        core::picks::ids(1, (int32_t) l, (int32_t) T, h.data(), h.size());
                    }
                    // the shared expert and its scalar gate
                    // the shared expert stays on the FP16 path: its 512-row products measured no faster on MMQ
                    if (!native_proj(m.gemm, wsg, m.mixed_h, m.sgate, T, v.name("ffn_gate_shexp.weight"), err)) return false;
                    if (!native_proj(m.gemm, wsu, m.mixed_h, m.sup, T, v.name("ffn_up_shexp.weight"), err)) return false;
                    swiglu_pair(m.sgate, m.sup, m.sh_h, T, m.cs);
                    if (!native_proj(m.gemm, wsd, m.sh_h, m.shared, T, v.name("ffn_down_shexp.weight"), err)) return false;
                    if (wgi->kind != core::WeightKind::Bf16InF32) { err = "prefill: shared gate is not BF16"; return false; }
                    m.gemm.bf16(m.mixed_bf, (const uint16_t*) wgi->data, m.sg, T, 1, N);
                    // the routed experts: the layer's formats and route
                    std::vector<int32_t> order;
                    const strata::kernels::cpu::ExpertLayout& lay = strata::kernels::cpu::expert_layout();
                    const bool use_mmq = mmq_plan().any && mmq_plan().layer[(size_t) l];
                    const int mmq_gt = lay.native ? mmq_type(lay.fmt[(size_t) l].gu_type) : 42;
                    const int mmq_dt = lay.native ? mmq_type(lay.fmt[(size_t) l].d_type) : 42;
                    // Gyro's experts are stored rotated: their inputs are rotated too, the layer's here (every later read of
                    // `mixed` is a routed expert's), H before each down product
                    const float* gu_signs = lay.native ? strata::kernels::rotation_signs(lay.fmt[(size_t) l].gu_signs, N) : nullptr;
                    const float* d_signs = lay.native ? strata::kernels::rotation_signs(lay.fmt[(size_t) l].d_signs, FF) : nullptr;
                    if (gu_signs != nullptr) {
                        if (share_l) cudaStreamWaitEvent(m.cs, sh.x_done, 0);   // (the lane rotates its own copy)
                        strata::kernels::rotate128(m.mixed, gu_signs, (int) N, (int) T, m.cs);
                    }
                    // Strata's fused int8 kernels (fused_experts.hpp) for a layer they cover, on the streamed walk only (every
                    // non-resident expert of the layer comes through the ring in id order, so each expert's place is known before the
                    // routing): the grouping on the GPU (no host sync), the activations to int8 once per token, then launches over the
                    // experts in id order, each with at most a third of the ring streamed so the next batch's blobs arrive while one
                    // computes.  The MMQ buffers hold its own data: the int8 activations in Xq, the int8 H in H, the tables in GU.
                    const bool fused_l = stream_all && !dg && m.Xq != nullptr && fused_layer(l);
                    if (fused_l) {
#if defined(STRATA_PREFILL_FUSED)
                        pt.mark(kPfGather, cs);
                        mfused::quantize_act(m.mixed, T, N, m.Xq, m.cs);
                        mfused::group(m.ids, T * K, (int) K, (int) m.g->n_expert, m.GU, m.slot_dev, m.src_dev, m.cs);
                        const auto& f = lay.fmt[(size_t) l];
                        const mfused::Geom ng{f.gu_type, f.d_type, f.gu_row, f.d_row, f.up_off, f.down_off};
                        mfused::rotate_down(d_signs);
                        const size_t per = (size_t) std::max(1, m.ring / 3);
                        size_t k = seq_start[(size_t) l];
                        const size_t kend = seq_start[(size_t) l + 1];
                        for (int32_t e = 0; e < m.g->n_expert;) {
                            mfused::Batch b;
                            b.e0 = e;
                            const size_t k0 = k;
                            for (; e < m.g->n_expert && e - b.e0 < mfused::kMaxBatch; ++e) {
                                if (k < kend && seq[k].e == e) {
                                    if (k - k0 == per) break;
                                    b.blob[e - b.e0] = m.stage_dev[k % (size_t) m.ring];
                                    ++k;
                                } else {                  // not streamed: resident (the walk streams all others)
                                    b.blob[e - b.e0] = (const uint8_t*) m.cache->device_slot(m.host_res[(size_t) l * m.g->n_expert + e]);
                                    ++stats_.experts_resident;
                                }
                            }
                            b.e1 = e;
                            if (k > k0) {
                                // one copy stream, in order: the batch's last blob covers the others
                                pt.mark(kPfWaitCopy, cs);
                                wait_issued(k - 1);
                                cudaStreamWaitEvent(m.cs, m.copied[(k - 1) % (size_t) m.ring], 0);
                            }
                            pt.mark(kPfGemmGU, cs);
                            mfused::experts(b, ng, (int) m.g->n_expert, T * K, m.GU, m.Xq, m.src_dev, m.H, m.Dm, m.cs);
                            for (size_t kk = k0; kk < k; ++kk) cudaEventRecord(m.used[kk % (size_t) m.ring], m.cs);
                            if (k > k0) {
                                consumed = k;
                                give_back(consumed);
                            }
                        }
                        mfused::rotate_down(nullptr);
#endif
                    } else {
                        // group the (token, k) pairs by expert on the host
                        pt.mark(kPfHostGroup, cs);
                        // (the sync below also orders this layer's writes of slot/src/bounds after the previous
                        // layer's kernels that read them)
                        const bool grp_mapped = m.grp_host != nullptr;
                        int32_t* ids_h = grp_mapped ? m.grp_host : m.ids_host.data();
                        int32_t* slot_h = grp_mapped ? m.grp_host + m.grp_tk : m.slot_host.data();
                        int32_t* src_h = grp_mapped ? m.grp_host + 2 * m.grp_tk : m.src_host.data();
                        if (grp_mapped) copy_i32(m.grp_dev, m.ids, T * K, m.cs);
                        else cudaMemcpyAsync(m.ids_host.data(), m.ids, (size_t) T * K * 4, cudaMemcpyDeviceToHost, m.cs);
                        cudaStreamSynchronize(m.cs);
                        pt.fold();
                        std::fill(m.cnt.begin(), m.cnt.end(), 0);
                        for (int64_t i = 0; i < T * K; ++i) {
                            const int32_t e = ids_h[(size_t) i];
                            if (e < 0 || e >= m.g->n_expert) { err = "prefill: routed id out of range"; return false; }
                            ++m.cnt[(size_t) e];
                        }
                        // the lane's experts: the missing ones with the fewest rows, up to where both sides end together
                        double lane_units = 0;
                        const double blob_mb = (double) lay.blob_bytes(l) / 1e6;
                        const int lane_fmt = lay.native ? lay.fmt[(size_t) l].gu_type * 1000 + lay.fmt[(size_t) l].d_type : 0;
                        sh.on.assign((size_t) m.g->n_expert, 0);
                        if (share_l) {
                            float gms = 0;
                            if (sh.timed > 0 && cudaEventElapsedTime(&gms, sh.t0, sh.t1) == cudaSuccess) {
                                sh.meter.gpu(gms, sh.timed, sh.timed_mb);
                                sh.gpu_ms += gms;
                                sh.gpu_n += sh.timed;
                            }
                            sh.timed = 0;
                            std::vector<cpu_share::Missing> miss;
                            for (int32_t e = 0; e < m.g->n_expert; ++e)
                                if (m.cnt[(size_t) e] > 0 && (res_l == nullptr || res_l[e] < 0))
                                    miss.push_back({e, m.cnt[(size_t) e], m.src->stable(l, e)});
                            const int64_t n_miss = (int64_t) miss.size();
                            const std::vector<int32_t> lane = cpu_share::pick(std::move(miss), sh.meter.rates(lane_fmt, blob_mb), share_lim);
                            sh.blob.assign((size_t) m.g->n_expert, nullptr);
                            for (int32_t e : lane) {
                                const uint8_t* b = m.src->blob(l, e);
                                if (b == nullptr) { err = "prefill: expert source has no blob"; return false; }
                                sh.on[(size_t) e] = 1;
                                sh.blob[(size_t) e] = b;
                                lane_units += cpu_share::units(m.cnt[(size_t) e]);
                            }
                            stats_.experts_cpu += (int64_t) lane.size();
                            sh.cpu_n += (int64_t) lane.size();
                            sh.timed = n_miss - (int64_t) lane.size();
                            sh.timed_mb = blob_mb;
                        }
                        // the rows in expert order: the GPU's first, then the lane's
                        int32_t rows_gpu = 0;
                        for (int lane = 0, at = 0; lane < 2; ++lane) {
                            for (int64_t e = 0; e < m.g->n_expert; ++e)
                                if (sh.on[(size_t) e] == lane) { m.off[(size_t) e] = at; at += m.cnt[(size_t) e]; }
                            if (lane == 0) rows_gpu = at;
                        }
                        m.off[(size_t) m.g->n_expert] = (int32_t) (T * K);
                        std::vector<int32_t> fill(m.off.begin(), m.off.end() - 1);
                        for (int64_t i = 0; i < T * K; ++i) {
                            const int32_t e = ids_h[(size_t) i];
                            const int32_t p = fill[(size_t) e]++;
                            slot_h[(size_t) i] = p;
                            src_h[(size_t) p] = (int32_t) (i / K);
                        }
                        if (grp_mapped) {
                            copy_i32(m.slot_dev, m.grp_dev + m.grp_tk, T * K, m.cs);
                            copy_i32(m.src_dev, m.grp_dev + 2 * m.grp_tk, T * K, m.cs);
                        } else {
                            cudaMemcpyAsync(m.slot_dev, m.slot_host.data(), (size_t) T * K * 4, cudaMemcpyHostToDevice, m.cs);
                            cudaMemcpyAsync(m.src_dev, m.src_host.data(), (size_t) T * K * 4, cudaMemcpyHostToDevice, m.cs);
                        }
                        // the experts, in id order: resident ones from VRAM, the others through the staging ring
                        for (int32_t e = 0; e < m.g->n_expert; ++e)
                            if (m.cnt[(size_t) e] > 0 && !sh.on[(size_t) e]) order.push_back(e);
                        // the lane starts now, on its own thread; `lane_done` waits for it on every way out
                        const int64_t rows_lane = T * K - rows_gpu;
                        struct LaneDone {
                            cpu_share::Helper* h;
                            ~LaneDone() { if (h) h->wait(); }
                        } lane_done{rows_lane > 0 ? &sh.helper : nullptr};
                        if (rows_lane > 0)
                            sh.helper.start([this, &m, &sh, &f = lay.fmt[(size_t) l], src_h, rows_gpu] {
                                const core::OnDevice od(m.device);
                                if (cudaEventSynchronize(sh.x_done) != cudaSuccess) strata::prefill::fail("the copy of the experts' input failed");
                                m.lane_experts(*cpu_pool_, f, src_h, rows_gpu);
                            });
                        if (sh.timed > 0) cudaEventRecord(sh.t0, m.cs);
                        const bool use_wmma = use_mmq && wmma_buffers();
                        const size_t mmq_gub = use_mmq ? mmq::matrix_bytes(mmq_gt, 2 * FF, N) : 0;
                        const size_t mmq_db = use_mmq ? mmq::matrix_bytes(mmq_dt, N, FF) : 0;
                        pt.mark(kPfGather, cs);
                        if (dg && use_mmq) {
                            // the direct groups: the activations as q8_1 rows in expert order, then group by group (ids
                            // [G0, G0 + dg_size)): the group's copies waited for, its resident experts gathered from the
                            // cache into their places, the products over its rows - the experts the routing left without
                            // rows have none, and MMQ gives them no tile
                            mmq::quantize(m.mixed, m.src_dev, m.Xq, mmq_gt, N, N, T * K, m.cs);
                            const int64_t ne = m.g->n_expert, gs = m.dg_size;
                            // bounds: the layer's absolute row offsets (ne + 1: gate/up reads the layer's rows), then per
                            // group its rows relative to its first (down reads the group's own quantized H)
                            m.bounds_host.assign((size_t) (ne + 1 + dg_groups * (gs + 1)), 0);
                            for (int64_t e = 0; e <= ne; ++e) m.bounds_host[(size_t) e] = m.off[(size_t) e];
                            for (int64_t gi = 0; gi < dg_groups; ++gi)
                                for (int64_t i = 0; i <= gs; ++i)
                                    m.bounds_host[(size_t) (ne + 1 + gi * (gs + 1) + i)] =
                                        m.off[(size_t) std::min(ne, gi * gs + i)] - m.off[(size_t) (gi * gs)];
                            if (grp_mapped) {
                                int32_t* bh = m.grp_host + 3 * m.grp_tk;
                                std::memcpy(bh, m.bounds_host.data(), m.bounds_host.size() * 4);
                                copy_i32(m.bounds_dev, m.grp_dev + 3 * m.grp_tk, (int64_t) m.bounds_host.size(), m.cs);
                            } else {
                                cudaMemcpyAsync(m.bounds_dev, m.bounds_host.data(), m.bounds_host.size() * 4,
                                                cudaMemcpyHostToDevice, m.cs);
                            }
                            for (int64_t gi = 0; gi < dg_groups; ++gi) {
                                const int64_t G = (l - LB) * dg_groups + gi, e0 = gi * gs, e1 = std::min(ne, e0 + gs);
                                const int buf = (int) (G % m.dg_n);
                                uint8_t* gb = m.ring_block + (size_t) buf * m.dg_stride;
                                const int64_t r0 = m.off[(size_t) e0], nr = m.off[(size_t) e1] - r0;
                                pt.mark(kPfWaitCopy, cs);
                                if (dg_end[(size_t) G] > 0) {
                                    const size_t last = dg_end[(size_t) G] - 1;
                                    while (a_issued.load(std::memory_order_acquire) <= last) std::this_thread::yield();
                                    cudaStreamWaitEvent(m.cs, m.copied[buf], 0);
                                }
                                if (nr > 0) {
                                    pt.mark(kPfDequant, cs);
                                    int64_t maxr = 0, n_used = 0;
                                    std::vector<int> grp_rows;
                                    for (int64_t e = e0; e < e1; ++e) {
                                        const int32_t c = m.cnt[(size_t) e];
                                        if (c == 0) continue;
                                        maxr = std::max<int64_t>(maxr, c);
                                        grp_rows.push_back(c);
                                        n_used = e - e0 + 1;
                                        const int32_t slot = m.host_res && m.cache ? m.host_res[(size_t) l * ne + e] : -1;
                                        if (slot < 0) continue;   // (streamed: already in its place)
                                        ++stats_.experts_resident;
                                        const auto& f = lay.fmt[(size_t) l];
                                        const uint8_t* bd = (const uint8_t*) m.cache->device_slot(slot);
                                        mmq::gather_native(bd, bd + f.up_off, mmq_gub / 2, bd + f.down_off, mmq_db,
                                                           gb + (size_t) (e - e0) * mmq_gub,
                                                           gb + m.dg_gu_bytes + (size_t) (e - e0) * mmq_db, m.cs);
                                    }
                                    const int tile = tile_of(grp_rows.data(), (int) grp_rows.size());
                                    pt.mark(kPfGemmGU, cs);
                                    mmq::Product gu;
                                    gu.w = gb; gu.type = mmq_gt; gu.w_rows = 2 * FF; gu.w_cols = N; gu.expert_bytes = mmq_gub;
                                    gu.n = (int) n_used; gu.xq = m.Xq; gu.bounds = m.bounds_dev + e0; gu.ids = m.ids_identity;
                                    gu.total_rows = T * K; gu.max_rows = maxr; gu.tile_rows = tile; gu.dst = m.GU; gu.ld_dst = 2 * FF;
                                    m.mmq_ctx->run(gu, m.cs);
                                    mmq::swiglu(m.GU + r0 * 2 * FF, m.H + r0 * FF, nr, FF, false, m.cs);
                                    pt.mark(kPfGemmD, cs);
                                    mmq::quantize(m.H + r0 * FF, nullptr, m.Hq, mmq_dt, FF, FF, nr, m.cs);
                                    mmq::Product dn;
                                    dn.w = gb + m.dg_gu_bytes; dn.type = mmq_dt; dn.w_rows = N; dn.w_cols = FF;
                                    dn.expert_bytes = mmq_db; dn.n = (int) n_used;
                                    dn.xq = m.Hq; dn.bounds = m.bounds_dev + ne + 1 + gi * (gs + 1);
                                    dn.ids = m.ids_identity; dn.total_rows = nr; dn.max_rows = maxr; dn.tile_rows = tile; dn.dst = m.Dm + r0 * N;
                                    dn.ld_dst = N;
                                    m.mmq_ctx->run(dn, m.cs);
                                }
                                cudaEventRecord(m.used[buf], m.cs);
                                m.dg_live[buf] = true;
                                a_groups.store(G + 1, std::memory_order_release);
                            }
                        } else {
                            if (use_mmq) {
                                // step 2b: the layer's activations as q8_1 rows in expert order, straight from `mixed`
                                // (the WMMA path keeps them FP16 - mixed_h read through src - and skips this)
                                if (!use_wmma) mmq::quantize(m.mixed, m.src_dev, m.Xq, mmq_gt, N, N, T * K, m.cs);
                                // each group's rows: absolute bounds (gate/up reads the layer's rows), relative ones (down
                                // reads the group's own quantized H)
                                const size_t n = order.size(), ng = (n + MMQ_GROUP - 1) / MMQ_GROUP;
                                m.bounds_host.resize(n + 1 + ng * (MMQ_GROUP + 1));
                                for (size_t j = 0; j < n; ++j) m.bounds_host[j] = m.off[(size_t) order[j]];
                                m.bounds_host[n] = rows_gpu;
                                for (size_t g = 0; g < ng; ++g)
                                    for (size_t i = 0; i <= MMQ_GROUP; ++i)
                                        m.bounds_host[n + 1 + g * (MMQ_GROUP + 1) + i] =
                                            m.bounds_host[std::min(n, g * MMQ_GROUP + i)] - m.bounds_host[g * MMQ_GROUP];
                                if (grp_mapped) {
                                    int32_t* bh = m.grp_host + 3 * m.grp_tk;
                                    std::memcpy(bh, m.bounds_host.data(), m.bounds_host.size() * 4);
                                    copy_i32(m.bounds_dev, m.grp_dev + 3 * m.grp_tk, (int64_t) m.bounds_host.size(), m.cs);
                                } else {
                                    cudaMemcpyAsync(m.bounds_dev, m.bounds_host.data(), m.bounds_host.size() * 4,
                                                    cudaMemcpyHostToDevice, m.cs);
                                }
                            }
                            // Stage ahead: the copy stream moves blobs host -> device while the compute stream works.
                            int stage_next = 0;
                            std::vector<int> stage_of(order.size(), -1);
                            // the unpinned ones are copied to pinned buffers by the stager's threads, in this order
                            std::vector<int> job_of(order.size(), -1);
                            if (!stream_all) {
                                std::vector<Stager::Job> js;
                                for (size_t j = 0; j < order.size(); ++j) {
                                    const int32_t e = order[j];
                                    if (m.host_res && m.cache && m.host_res[(size_t) l * m.g->n_expert + e] >= 0) continue;
                                    if (m.src->pinned(l, e)) continue;
                                    const bool lasting = m.src->stable(l, e);
                                    const uint8_t* b = lasting ? m.src->blob(l, e) : nullptr;
                                    if (lasting && !b) { err = "prefill: expert source has no blob"; return false; }
                                    job_of[j] = (int) js.size();
                                    js.push_back({b, (size_t) lay.blob_bytes(l), (int32_t) l, e});
                                }
                                m.stager->start(std::move(js));
                            }
                            StagerDone stager_done{stream_all ? nullptr : m.stager.get()};
                            auto stage_one = [&](size_t j) -> bool {
                                const int32_t e = order[j];
                                const bool resident = m.host_res && m.cache && m.host_res[(size_t) l * m.g->n_expert + e] >= 0;
                                if (resident) return true;
                                const int sl = stage_next;
                                stage_next = (stage_next + 1) % STAGE;
                                const auto th = Clock::now();
                                const bool direct = m.src->pinned(l, e);   // (only a pinned blob is read here)
                                const uint8_t* b = direct ? m.src->blob(l, e) : nullptr;
                                if (direct && !b) { err = "prefill: expert source has no blob"; return false; }
                                if (direct) {
                                    // DMA straight from the page-locked arena: the copy stream only waits for the slot
                                    if (m.stage_live[sl]) cudaStreamWaitEvent(m.copy, m.used[sl], 0);
                                    cudaMemcpyAsync(m.stage_dev[sl], b, (size_t) lay.blob_bytes(l), cudaMemcpyHostToDevice, m.copy);
                                    ++stats_.experts_dma;
                                } else {
                                    // copied to a pinned buffer by the stager (waits only if it is behind), then DMA
                                    const uint8_t* hb = m.stager->wait(job_of[j]);
                                    if (m.stage_live[sl]) cudaStreamWaitEvent(m.copy, m.used[sl], 0);
                                    cudaMemcpyAsync(m.stage_dev[sl], hb, (size_t) lay.blob_bytes(l), cudaMemcpyHostToDevice, m.copy);
                                    m.stager->issued_one(job_of[j], m.copy);
                                }
                                cudaEventRecord(m.copied[sl], m.copy);
                                m.stage_live[sl] = true;
                                stage_of[j] = sl;
                                stats_.ms_experts_host += ms_since(th);
                                ++stats_.experts_streamed;
                                return true;
                            };
                            // one expert's products from its blob on the device; `slot` (a ring slot, or -1 for a resident
                            // expert) is released once the blob is read
                            auto compute = [&](size_t j, const uint8_t* blob_dev, int slot) -> bool {
                                const int32_t e = order[j];
                                pt.mark(kPfDequant, cs);
                                if (use_mmq) {
                                    // gather the expert into its group slot (GGUF blocks, unchanged or converted)
                                    const size_t q = j % MMQ_GROUP;
                                    if (lay.native) {
                                        const auto& f = lay.fmt[(size_t) l];
                                        uint8_t *gu_at = m.grp_gu + q * mmq_gub, *d_at = m.grp_d + q * mmq_db;
                                        if (mmq_gt == f.gu_type && mmq_dt == f.d_type) {
                                            mmq::gather_native(blob_dev, blob_dev + f.up_off, mmq_gub / 2, blob_dev + f.down_off,
                                                               mmq_db, gu_at, d_at, m.cs);
                                        } else {   // a trellis matrix as Q8_0, another as it is
                                            const auto put = [&](int type, const uint8_t* from, uint8_t* to, size_t bytes) {
                                                if (strata::kernels::tq_supported(type)) strata::kernels::tq_to_q8_0(type, from, to, N * FF, m.cs);
                                                else cudaMemcpyAsync(to, from, bytes, cudaMemcpyDeviceToDevice, m.cs);
                                            };
                                            put(f.gu_type, blob_dev, gu_at, mmq_gub / 2);
                                            put(f.u_type, blob_dev + f.up_off, gu_at + mmq_gub / 2, mmq_gub / 2);
                                            put(f.d_type, blob_dev + f.down_off, d_at, mmq_db);
                                        }
                                    } else {
                                        mmq::gather_strata_q2(blob_dev, m.grp_gu + q * mmq_gub, m.grp_d + q * mmq_db, m.cs);
                                    }
                                    if (slot >= 0) cudaEventRecord(m.used[slot], m.cs);
                                    if (q + 1 < MMQ_GROUP && j + 1 < order.size()) return true;
                                    // the group's products: gate/up, swiglu, the group's H to q8_1, down
                                    const size_t j0 = j - q, g = j0 / MMQ_GROUP, n = order.size();
                                    const int ngx = (int) (q + 1);
                                    const int64_t r0 = m.bounds_host[j0], nr = m.bounds_host[j + 1] - r0;
                                    int64_t maxr = 0;
                                    int grp_rows[MMQ_GROUP];
                                    for (size_t i = j0; i <= j; ++i) {
                                        grp_rows[i - j0] = m.cnt[(size_t) order[i]];
                                        maxr = std::max<int64_t>(maxr, grp_rows[i - j0]);
                                    }
                                    const int tile = tile_of(grp_rows, ngx);
                                    pt.mark(kPfGemmGU, cs);
                                    if (use_wmma) {
                                        // the Volta tensor-core grouped GEMM: FP16 activations read through `src` (no q8_1
                                        // row tables, no zeroed tail - the kernel reads each expert's rows by its bounds),
                                        // H kept FP16 in the xn16 view.  The launcher rejects a shape its tiles do not
                                        // cover, which would be a gate bug: the formats are checked by wmma_buffers().
                                        auto* h16 = reinterpret_cast<uint16_t*>(m.H);
                                        if (!strata::kernels::gemm_iq_f16_grouped(mmq_gt, m.grp_gu, mmq_gub, 2 * FF, N,
                                                m.mixed_h, N, m.bounds_dev + j0, ngx, (int) maxr, m.GU, 2 * FF, m.cs,
                                                m.src_dev, nullptr, false)) {
                                            err = "prefill: grouped WMMA rejected the gate/up shape"; return false;
                                        }
                                        swiglu_split(m.GU + r0 * 2 * FF, h16 + r0 * FF, nr, m.cs);
                                        pt.mark(kPfGemmD, cs);
                                        if (!strata::kernels::gemm_iq_f16_grouped(mmq_dt, m.grp_d, mmq_db, N, FF,
                                                h16 + r0 * FF, FF, m.bounds_dev + n + 1 + g * (MMQ_GROUP + 1), ngx,
                                                (int) maxr, m.Dm + r0 * N, N, m.cs, nullptr, nullptr, true)) {
                                            err = "prefill: grouped WMMA rejected the down shape"; return false;
                                        }
                                        return true;
                                    }
                                    // the zeroed tail after the group's last expert (see MMQ_TAIL)
                                    cudaMemsetAsync(m.grp_gu + (size_t) ngx * mmq_gub, 0, MMQ_TAIL, m.cs);
                                    cudaMemsetAsync(m.grp_d + (size_t) ngx * mmq_db, 0, MMQ_TAIL, m.cs);
                                    mmq::Product gu;
                                    gu.w = m.grp_gu; gu.type = mmq_gt; gu.w_rows = 2 * FF; gu.w_cols = N; gu.expert_bytes = mmq_gub;
                                    gu.n = ngx; gu.xq = m.Xq; gu.bounds = m.bounds_dev + j0; gu.ids = m.ids_identity;
                                    gu.total_rows = T * K; gu.max_rows = maxr; gu.tile_rows = tile; gu.dst = m.GU; gu.ld_dst = 2 * FF;
                                    m.mmq_ctx->run(gu, m.cs);
                                    mmq::swiglu(m.GU + r0 * 2 * FF, m.H + r0 * FF, nr, FF, !lay.native, m.cs);
                                    if (d_signs != nullptr) strata::kernels::rotate128(m.H + r0 * FF, d_signs, (int) FF, (int) nr, m.cs);
                                    pt.mark(kPfGemmD, cs);
                                    mmq::quantize(m.H + r0 * FF, nullptr, m.Hq, mmq_dt, FF, FF, nr, m.cs);
                                    mmq::Product dn;
                                    dn.w = m.grp_d; dn.type = mmq_dt; dn.w_rows = N; dn.w_cols = FF; dn.expert_bytes = mmq_db;
                                    dn.n = ngx; dn.xq = m.Hq; dn.bounds = m.bounds_dev + n + 1 + g * (MMQ_GROUP + 1);
                                    dn.ids = m.ids_identity; dn.total_rows = nr; dn.max_rows = maxr; dn.tile_rows = tile; dn.dst = m.Dm + r0 * N;
                                    dn.ld_dst = N;
                                    m.mmq_ctx->run(dn, m.cs);
                                    return true;
                                }
                                const int q = (int) (j % DQ);
                                if (lay.native) {
                                    // plan v0.3 P6: a native pack's layer, dequantized by llama.cpp's own formulas
                                    const auto& f = lay.fmt[(size_t) l];
                                    if (f.mixed())
                                        strata::kernels::iq_dequant_gu_f16_mixed(f.gu_type, f.u_type, blob_dev, blob_dev + f.up_off,
                                                                                 f.n_ff, f.n_embd, m.dq_gu[q], m.cs);
                                    else
                                        strata::kernels::iq_dequant_gu_f16(f.gu_type, blob_dev, blob_dev + f.up_off, f.n_ff, f.n_embd,
                                                                           m.dq_gu[q], m.cs);
                                    strata::kernels::iq_dequant_f16(f.d_type, blob_dev + f.down_off, f.n_embd * f.n_ff, m.dq_d[q], m.cs);
                                } else {
                                    blob_dequant_f16(blob_dev, m.dq_gu[q], m.dq_d[q], m.cs);
                                }
                                if (slot >= 0) cudaEventRecord(m.used[slot], m.cs);
                                const int64_t o0 = m.off[(size_t) e], ne = m.cnt[(size_t) e];
                                pt.mark(kPfGemmGU, cs);
                                // the expert's rows only (ne <= T: a token routes to an expert once), in Xs, GU and Hh
                                // from their start - the stream orders the experts, so each reuses them
                                gather_rows16(m.mixed_h, m.src_dev + o0, m.Xs, ne, N, m.cs);
                                m.gemm.f16(m.Xs, m.dq_gu[q], m.GU, ne, 2 * FF, N);
                                swiglu_interleaved(m.GU, m.Hh, ne, m.cs);
                                pt.mark(kPfGemmD, cs);
                                m.gemm.f16(m.Hh, m.dq_d[q], m.Dm + o0 * N, ne, N, FF);
                                return true;
                            };
                            if (!stream_all) {
                                size_t staged = 0;
                                const size_t lookahead = STAGE - 1;
                                for (size_t j = 0; j < order.size(); ++j) {
                                    while (staged < order.size() && staged <= j + lookahead) {
                                        if (!stage_one(staged)) return false;
                                        ++staged;
                                    }
                                    const int32_t e = order[j];
                                    if (stage_of[j] < 0) {
                                        ++stats_.experts_resident;
                                        if (!compute(j, m.cache->device_slot(m.host_res[(size_t) l * m.g->n_expert + e]), -1)) return false;
                                    } else {
                                        pt.mark(kPfWaitCopy, cs);
                                        cudaStreamWaitEvent(m.cs, m.copied[stage_of[j]], 0);
                                        if (!compute(j, m.stage_dev[stage_of[j]], stage_of[j])) return false;
                                    }
                                }
                            } else {
                                // the streamed walk: this layer's entries [k, kend) in id order; an entry the routing did not
                                // pick only gives its slot back
                                size_t k = seq_start[(size_t) l];
                                const size_t kend = seq_start[(size_t) l + 1];
                                auto release_to = [&](int32_t e_stop) {
                                    while (k < kend && seq[k].e < e_stop) {
                                        cudaEventRecord(m.used[k % (size_t) m.ring], m.cs);
                                        consumed = ++k;
                                        give_back(consumed);
                                    }
                                };
                                for (size_t j = 0; j < order.size(); ++j) {
                                    const int32_t e = order[j];
                                    release_to(e);
                                    if (k < kend && seq[k].e == e) {
                                        const int sl = (int) (k % (size_t) m.ring);
                                        pt.mark(kPfWaitCopy, cs);
                                        wait_issued(k);
                                        cudaStreamWaitEvent(m.cs, m.copied[sl], 0);
                                        if (!compute(j, m.stage_dev[sl], sl)) return false;
                                        consumed = ++k;
                                        give_back(consumed);
                                    } else {
                                        ++stats_.experts_resident;
                                        if (!compute(j, m.cache->device_slot(m.host_res[(size_t) l * m.g->n_expert + e]), -1)) return false;
                                    }
                                }
                                release_to(m.g->n_expert);
                            }
                        }
                        if (sh.timed > 0) cudaEventRecord(sh.t1, m.cs);
                        if (rows_lane > 0) {
                            // the lane's rows, after the GPU's in Dm: the combine weighs them as any other
                            cudaStreamQuery(m.cs);   // (what is queued runs while this thread waits)
                            const double lane_ms = sh.helper.wait();
                            if (lane_ms < 0) { err = "prefill: the CPU's experts: " + sh.helper.error(); return false; }
                            sh.meter.cpu(lane_fmt, lane_ms, lane_units, blob_mb);
                            stats_.ms_experts_cpu += lane_ms;
                            sh.cpu_ms += lane_ms;
                            cudaMemcpyAsync(m.Dm + (size_t) rows_gpu * N, sh.rows, (size_t) (rows_lane * N) * sizeof(float),
                                            cudaMemcpyHostToDevice, m.copy);
                            cudaEventRecord(sh.rows_done, m.copy);
                            cudaStreamWaitEvent(m.cs, sh.rows_done, 0);
                        }
                    }
                    pt.mark(kPfCombine, cs);
                    moe_combine(m.Dm, m.slot_dev, m.w, m.shared, m.sg, m.bo, T, K, m.cs);
                    // debug: MANTISSA_DBG_NAN=1 reports the first layer of a chunk whose MoE produced non-finite values
                    if (static const bool dbg = std::getenv("MANTISSA_DBG_NAN") != nullptr; dbg) {
                        cudaStreamSynchronize(m.cs);
                        auto bad = [&](const float* d, int64_t n) {
                            std::vector<float> h((size_t) n);
                            cudaMemcpy(h.data(), d, (size_t) n * 4, cudaMemcpyDeviceToHost);
                            int64_t c = 0;
                            for (float v : h) c += !std::isfinite(v);
                            return c;
                        };
                        // (GU and H as sized; a fused layer keeps its grouping tables in GU and int8 rows in H, the
                        // fallback one expert's rows in GU)
                        const int64_t bgu = fused_layer(l) ? 0 : bad(m.GU, (int64_t) std::min(m.gu_floats, (size_t) (T * K * 2 * FF))),
                                      bdm = bad(m.Dm, T * K * N), bbo = bad(m.bo, T * N);
                        // H holds FP32 rows only on MMQ's unfused route (the fused kernels keep int8 there, the FP16
                        // fallback does not use it, and under WMMA it is an FP16 view of xn16): elsewhere it reports garbage
                        const int64_t bh = (m.H && use_mmq && !wmma_buffers() && !fused_layer(l))
                                               ? bad(m.H, (int64_t) std::min(m.h_floats, (size_t) (T * K * FF))) : -1;
                        static int64_t reported = -1;
                        if ((bgu || bdm || bbo || bh > 0) && reported != stats_.chunks) {
                            reported = stats_.chunks;
                            std::fprintf(stderr, "mantissa dbg: layer %lld (mmq %d, types %d/%d, %zu experts): non-finite GU %lld "
                                         "H %lld Dm %lld bo %lld of T %lld\n", (long long) l, (int) use_mmq, mmq_gt, mmq_dt,
                                         order.size(), (long long) bgu, (long long) bh, (long long) bdm, (long long) bbo,
                                         (long long) T);
                        }
                    }
                }
                // ---- the hyper-connection write of this half; F-2: fused with the next half's norm when nothing else
                // touches R in between (not the stage's last half, not before the PLE block of layer 1, not under a
                // control vector)
                pt.mark(kPfHcWrite, cs);
                const int64_t nl = half == 0 ? l : l + 1;
                const bool fuse = !gr_unfused() && nl < LE && !(half == 1 && nl == 1 && ple_on) &&
                                  !(half == 1 && strata::kernels::cvec().covers(l));
                const core::WeightRef* wnn = nullptr;
                if (fuse) {
                    const core::LayerView vn(*m.wt, nl);
                    wnn = need(vn, half == 0 ? "hc_ffn_norm.weight" : "hc_attn_norm.weight", err);
                    if (!wnn) return false;
                }
                if (wnn) {
                    gr_write_norm_rs(m.R, m.bo, m.inj, HC, (const float*) wnn->data, EPS, m.grs, m.xn16, T, m.cs);
                    normed = true;
                } else {
                    gr_write(m.R, m.bo, m.inj, HC, T, m.cs);
                }
                if (half == 1 && strata::kernels::cvec().covers(l))   // --control-vector-scaled
                    strata::kernels::cvec_apply(m.R, l, T, D, nullptr, 0, nullptr, 0, false, m.cs);
                if (half == 1 && df_taps_ != nullptr && df_output_)   // --dflash2, output taps: this layer's completed output
                    for (size_t k = 0; k < df_targets_.size(); ++k)
                        if ((int64_t) df_targets_[k] == l) {
                            const int64_t nt = std::min<int64_t>(T, df_rows_);
                            strata::kernels::dflash2::tap_mean(m.R + (T - nt) * D, D, nullptr, 0, nullptr, 0, df_taps_ + k * N,
                                                               df_ld_, (int) nt, N, (int) HC, m.cs);
                        }
            }
        }
        if (issuer.joinable()) {
            issuer.join();
            stats_.ms_experts_host += iss_ms;
            stats_.experts_streamed += iss_streamed;
            stats_.experts_dma += iss_dma;
        }
        stats_.tokens += T;
        pt.mark(kPfChunkEnd, cs);
        if (next_ != nullptr) {
            // the rows to the host buffer the next stage read two chunks ago (it has finished: waited below)
            float* h = m.hand[hand_buf];
            if (cudaMemcpyAsync(h, m.R, (size_t) T * D * 4, cudaMemcpyDeviceToHost, m.cs) != cudaSuccess ||
                cudaStreamSynchronize(m.cs) != cudaSuccess) {
                err = std::string("prefill: the layer split's hand-off: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            // this stage's state is at the chunk's end now (synced) and moves on with the next chunk below
            if (on_stage_chunk && !on_stage_chunk(p0 + T, err)) return false;
            if (next_run.valid() && !next_run.get()) { err = next_err; return false; }
            next_->hand_in_ = h;
            next_run = std::async(std::launch::async, [this, tokens, c0, T, p0, &next_err] {
                return next_->run(tokens + c0, T, p0, next_err);
            });
            hand_buf ^= 1;
            continue;   // the last stage reports the chunk (on_chunk)
        }
        if (const char* dump = std::getenv("MANTISSA_PREFILL_DUMP_R")) {   // debug: the final residuals, every 64th
            cudaStreamSynchronize(m.cs);                                  // position (A/B quality of this path)
            if (std::FILE* f = std::fopen(dump, c0 == 0 ? "wb" : "ab")) {
                std::vector<float> row((size_t) D);
                for (int64_t t = (64 - p0 % 64) % 64; t < T; t += 64) {
                    cudaMemcpy(row.data(), m.R + t * D, (size_t) D * 4, cudaMemcpyDeviceToHost);
                    const int64_t pos = p0 + t;
                    std::fwrite(&pos, sizeof pos, 1, f);
                    std::fwrite(row.data(), 4, row.size(), f);
                }
                std::fclose(f);
            }
        }
        if (on_chunk || on_stage_chunk || counting) {
            const auto toc = Clock::now();
            if (cudaStreamSynchronize(m.cs) != cudaSuccess) {
                err = std::string("prefill: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            const auto toc2 = Clock::now();
            if (counting) {
                picks_.chunk(T);
                for (int64_t l = 0; l < g.n_layers; ++l) picks_.layer(l, (int) g.n_expert, m.picks_host + (size_t) l * picks_row, K);
            }
            if (on_stage_chunk && !on_stage_chunk(p0 + T, err)) return false;
            if (on_chunk && !on_chunk(m.R, T, p0, err)) return false;
            host_sync_ms += std::chrono::duration<double, std::milli>(toc2 - toc).count();
            host_chunk_ms += ms_since(toc2);
        }
    }
    if (hand_in_ == nullptr && !drain_pipe(err)) return false;   // the first stage waits for the whole chain
    ss.ple_prev[0] = prev[0];
    ss.ple_prev[1] = prev[1];
    if (std::getenv("MANTISSA_DBG_NAN") != nullptr) {   // debug: the state the prompt leaves for the token path
        cudaStreamSynchronize(m.cs);
        auto bad = [&](const float* d, int64_t n) {
            std::vector<float> h((size_t) n);
            cudaMemcpy(h.data(), d, (size_t) n * 4, cudaMemcpyDeviceToHost);
            int64_t c = 0;
            double mx = 0;
            for (float v : h) { c += !std::isfinite(v); if (std::isfinite(v)) mx = std::max(mx, (double) std::fabs(v)); }
            std::fprintf(stderr, " %lld non-finite (max |x| %.3g)", (long long) c, mx);
        };
        const int64_t last = (n - 1) % step;
        std::fprintf(stderr, "mantissa dbg: prompt end: last residual row");
        bad(m.R + last * D, D);
        if (ss.ple.ready()) { std::fprintf(stderr, "; PLE history"); bad(ss.ple.hist, (int64_t) strata::kernels::NG_HIST * D); }
        std::fprintf(stderr, "; GDN state 0");
        bad(ss.gdn_state, 64 * 1024);
        std::fprintf(stderr, "\n");
    }
    if (cudaStreamSynchronize(m.cs) != cudaSuccess) {
        err = std::string("prefill: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    // (PR #121) an expert copy that failed on the copy stream surfaces here, not in the next request
    if (const cudaError_t cst = cudaStreamSynchronize(m.copy); cst != cudaSuccess) {
        err = std::string("prefill: expert copy stream: ") + cudaGetErrorString(cst);
        return false;
    }
    stats_.ms_total += ms_since(t_start);
    if (pt.on) {
        pt.fold();
        double total = 0.0;
        for (double v : pt.ms) total += v;
        std::string line;
        char b[96];
        for (int i = 0; i < kPfCount; ++i) {
            if (pt.ms[i] <= 0.0) continue;
            std::snprintf(b, sizeof b, " %s %.0f (%.1f%%)", kPfNames[i], pt.ms[i], total > 0 ? 100.0 * pt.ms[i] / total : 0.0);
            line += b;
        }
        // (the stage's layers and when it ran, in ms on the process clock: stages that overlap show it)
        static const auto t_epoch = t_start;
        std::fprintf(stderr, "mantissa prefill timing: layers %lld-%lld at %.0f-%.0f ms, %lld tokens, GPU timeline %.0f ms, "
                             "wall %.0f ms, host staging %.0f ms:%s\n",
                     (long long) LB, (long long) LE,
                     std::chrono::duration<double, std::milli>(t_start - t_epoch).count(),
                     std::chrono::duration<double, std::milli>(Clock::now() - t_epoch).count(), (long long) n, total,
                     ms_since(t_start), stats_.ms_experts_host, line.c_str());
        std::fprintf(stderr, "mantissa prefill timing: host: chunk setup (PLE rows, the expert stream plan) %.0f ms, "
                             "waiting for each chunk %.0f ms, after each chunk (the draft layer, progress) %.0f ms, "
                             "PLE %.0f ms\n", host_setup_ms, host_sync_ms, host_chunk_ms, stats_.ms_ple);
        if (m.share.cpu_n > 0)
            std::fprintf(stderr, "mantissa prefill timing: the missing experts of short chunks: %lld on the GPU in %.0f ms, beside "
                                 "them %lld on the CPU in %.0f ms\n", (long long) m.share.gpu_n, m.share.gpu_ms,
                         (long long) m.share.cpu_n, m.share.cpu_ms);
    }
    if (std::getenv("MANTISSA_STATE_HASH_GDN") != nullptr) {   // debug: the GDN states as the prompt path leaves them
        cudaStreamSynchronize(m.cs);
        std::vector<uint8_t> b((size_t) gdn_floats * 4);
        std::string line;
        char h[8];
        for (int64_t i = 0; i < g.n_gdn_layers(); ++i) {
            cudaMemcpy(b.data(), ss.gdn_state + (size_t) i * gdn_floats, b.size(), cudaMemcpyDeviceToHost);
            uint64_t x = 1469598103934665603ull;
            for (uint8_t c : b) x = (x ^ c) * 1099511628211ull;
            std::snprintf(h, sizeof(h), "%04llx ", (unsigned long long) (x & 0xffff));
            line += h;
        }
        std::fprintf(stderr, "mantissa prefill: GDN_HASH %s\n", line.c_str());
    }
    return true;
}

}  // namespace strata::prefill
