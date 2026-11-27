// src/ik2/ik2_cpu.cpp - maya-ik2's CPU lane (the interface: ik2_cpu.hpp).
#include "ik2_cpu.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#endif
#if defined(_WIN32)
#define NOMINMAX
#include <windows.h>
#endif

namespace ik2::cpu {

#if defined(IK2_CPU_AVX2)
// ik2_cpu_avx2.cpp: the kernels for CPUs with AVX2 + FMA + F16C (compiled with AVX2 on, called only after has_avx2())
namespace avx2 {
void nvfp4_rows(const uint8_t* W, int K, int r0, int r1, const float* x, float* out, const float* scale);
void q8_0_rows(const uint8_t* W, int K, int r0, int r1, const float* x, float* out);
}
#endif

namespace {

bool has_avx512() {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw");
#else
    return false;   // (the AVX-512 kernels use GCC / Clang target attributes: not built with MSVC)
#endif
}

bool has_avx2() {
#if !defined(IK2_CPU_AVX2)
    return false;
#elif defined(_MSC_VER) && !defined(__clang__)
    int r[4];
    __cpuid(r, 0);
    if (r[0] < 7) return false;
    __cpuid(r, 1);
    const bool fma = r[2] & (1 << 12), osxsave = r[2] & (1 << 27), avx = r[2] & (1 << 28), f16c = r[2] & (1 << 29);
    if (!(fma && osxsave && avx && f16c)) return false;
    if ((_xgetbv(0) & 6) != 6) return false;   // the OS saves the YMM registers
    __cpuidex(r, 7, 0);
    return r[1] & (1 << 5);
#elif defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#else
    return false;
#endif
}

enum class Isa { none, avx2, avx512 };

Isa isa() {
    static const Isa v = has_avx512() ? Isa::avx512 : has_avx2() ? Isa::avx2 : Isa::none;
    return v;
}

}  // namespace

bool available() {
    return isa() != Isa::none;
}

namespace {
// The processors the lane's workers run on.  A hybrid laptop CPU (Core Ultra H) has, beside its performance and
// efficient cores, two low-power cores off the ring with no share of the L3: a worker there takes a batch's chunks at
// a fraction of the others' speed and holds its end.  So the workers stay on the processors that share the largest
// L3 (all of them on a CPU without such cores).  IK2_LANE_MASK: a hex mask of the processors instead (0: no mask).
// On a Core Ultra 9 285H: 42.9 GB/s with the default placement, 50.3 on the 14 cores of the ring.
// How an idle worker waits for the next batch (IK2_LANE_WAIT): "spin" (pause in a loop), or "umwait" - the core
// in C0.1 until the batch counter's line is written (WAITPKG: Tremont / Alder Lake and later).  Between two visits'
// batches the GPU runs for ~0.3 ms; spinning workers spend that time at full clock, power a laptop's GPU then lacks.
// umwait wakes in ~7 us, and a token at 64K took ~1 ms less (Core Ultra 9 285H, RTX 5070 Laptop).  0: spin, 1:
// umwait (C0.1).
int lane_wait() {
    static const int v = []() {
        const char* e = std::getenv("IK2_LANE_WAIT");
        if (e && !std::strcmp(e, "spin")) return 0;   // (the default: umwait where the CPU has it)
        int r[4];
#if defined(_MSC_VER) && !defined(__clang__)
        __cpuidex(r, 7, 0);
#else
        __cpuid_count(7, 0, r[0], r[1], r[2], r[3]);
#endif
        return (r[2] >> 5) & 1 ? 1 : 0;
    }();
    return v;
}

uint64_t lane_mask() {
    if (const char* m = std::getenv("IK2_LANE_MASK"); m && *m) return std::strtoull(m, nullptr, 16);
#if defined(_WIN32)
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationCache, nullptr, &len);
    std::vector<char> buf(len);
    if (!len || !GetLogicalProcessorInformationEx(RelationCache, (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX) buf.data(), &len))
        return 0;
    uint64_t best = 0;
    int best_n = 0, groups = 0;
    for (DWORD off = 0; off < len;) {
        auto* p = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX) (buf.data() + off);
        if (p->Cache.Level == 3 && p->Cache.GroupMask.Group == 0) {
            const uint64_t m = p->Cache.GroupMask.Mask;
            const int n = __popcnt64(m);
            ++groups;
            if (n > best_n) best = m, best_n = n;
        }
        off += p->Size;
    }
    // (one L3 that every processor shares: no mask needed)
    const DWORD np = GetActiveProcessorCount(0);
    const uint64_t all = np >= 64 ? ~0ull : (1ull << np) - 1;
    return groups && best != all ? best : 0;
#else
    return 0;
#endif
}
}  // namespace

Pool::Pool(int n) {
    for (int i = 0; i < n; ++i)
        th_.emplace_back([this]() {
#if defined(_WIN32)
            static const uint64_t mask = lane_mask();
            if (mask) SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR) mask);
#endif
            uint32_t seen = 0;   // the last batch this worker took part in
            for (;;) {
                std::function<void()> f;
                bool batch = false;
                // spin a while before sleeping: an expert's chunks come ~1 ms apart, a wake-up costs tens of us.  The
                // spin reads the counters only; the mutex is taken when there is a task to take (or to sleep)
                for (int spin = 0;; ++spin) {
                    if (gen_.load(std::memory_order_acquire) != seen) {
                        batch = true;
                        break;
                    }
                    if (queued_.load(std::memory_order_acquire) > 0 || stop_.load(std::memory_order_acquire)) {
                        std::lock_guard<std::mutex> lk(m_);
                        if (!q_.empty()) {
                            f = std::move(q_.front());
                            q_.pop_front();
                            queued_.fetch_sub(1, std::memory_order_relaxed);
                            break;
                        }
                        if (stop_) return;
                        continue;   // (another worker took it)
                    }
                    if (spin > 20000) {
                        std::unique_lock<std::mutex> lk(m_);
                        sleepers_.fetch_add(1);
                        cv_.wait(lk, [this, seen]() { return stop_ || !q_.empty() || gen_.load() != seen; });
                        sleepers_.fetch_sub(1);
                        if (gen_.load() != seen) {
                            batch = true;
                            break;
                        }
                        if (q_.empty()) return;   // (stopping)
                        f = std::move(q_.front());
                        q_.pop_front();
                        queued_.fetch_sub(1, std::memory_order_relaxed);
                        break;
                    }
                    if (lane_wait()) {
                        _umonitor((void*) &gen_);
                        if (gen_.load(std::memory_order_acquire) == seen && queued_.load(std::memory_order_acquire) == 0 &&
                            !stop_.load(std::memory_order_acquire))
                            _umwait(1, __rdtsc() + 100000);   // (C0.1; at most ~30 us, then the loop looks again)
                        spin += 3;   // (sleeping after ~as long as the spin would: its 20000 pauses ~ 5000 waits)
                    } else {
                        _mm_pause();
                    }
                }
                if (batch) {
                    seen = gen_.load(std::memory_order_acquire);
                    batch_work(seen);
                    continue;
                }
                f();
                if (pending_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                    std::lock_guard<std::mutex> lk(m_);   // (under the mutex: a waiter between its check and its sleep)
                    done_.notify_all();
                }
            }
        });
}
Pool::~Pool() {
    {
        std::lock_guard<std::mutex> lk(m_);
        stop_ = true;
    }
    cv_.notify_all();
    for (auto& t : th_) t.join();
}
void Pool::post(std::function<void()> f) {
    pending_.fetch_add(1, std::memory_order_acq_rel);   // (before the task is visible: wait() never sees 0 too early)
    {
        std::lock_guard<std::mutex> lk(m_);
        q_.push_back(std::move(f));
        queued_.fetch_add(1, std::memory_order_release);
    }
    cv_.notify_one();
}
void Pool::wait() {
    // a batch: the caller takes chunks too, then waits for the ones still being run
    if (const uint32_t g = gen_.load(std::memory_order_acquire); g && b_total_) {
        batch_work(g);
        while (done_chunks_.load(std::memory_order_acquire) < b_total_) _mm_pause();
        b_total_ = 0;
    }
    for (int spin = 0; spin < 200000; ++spin) {   // (the caller spins too: the work is short)
        if (pending_.load(std::memory_order_acquire) == 0) return;
        _mm_pause();
    }
    std::unique_lock<std::mutex> lk(m_);
    done_.wait(lk, [this]() { return pending_.load(std::memory_order_acquire) == 0; });
}

namespace {

// ggml_ue4m3_to_fp32 of every byte
struct ScaleTable {
    float v[256];
    ScaleTable() {
        for (int x = 0; x < 256; ++x) {
            if (x == 0 || x == 0x7F) {
                v[x] = 0.0f;
                continue;
            }
            const int e = (x >> 3) & 0xF, m = x & 7;
            v[x] = (e == 0 ? std::ldexp((float) m, -9) : std::ldexp(1.0f + (float) m / 8.0f, e - 7)) * 0.5f;
        }
    }
};
const ScaleTable g_scale;

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
// a 36-byte block: four UE4M3 scales, then 8 bytes a 16-value sub-block (value j < 8 the low nibble of byte j)
__attribute__((target("avx512f,avx512bw,avx512vl,fma")))
void nvfp4_rows_avx512(const uint8_t* W, int K, int r0, int r1, const float* x, float* out) {
    const __m128i tab = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i m4 = _mm_set1_epi8(0x0F);
    const int nb = K / 64;
    const size_t rb = (size_t) nb * 36;
    for (int r = r0; r < r1; ++r) {
        const uint8_t* b = W + (size_t) r * rb;
        __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
        const float* xp = x;
        for (int i = 0; i < nb; ++i, b += 36, xp += 64) {
#define IK2_SUB(sb, acc)                                                                       \
    {                                                                                          \
        const __m128i raw = _mm_loadl_epi64((const __m128i*) (b + 4 + (sb) * 8));             \
        const __m128i lo = _mm_and_si128(raw, m4);                                             \
        const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), m4);                          \
        const __m128i val = _mm_shuffle_epi8(tab, _mm_unpacklo_epi64(lo, hi));                 \
        const __m512 v = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(val));                        \
        const __m512 xs = _mm512_mul_ps(_mm512_loadu_ps(xp + (sb) * 16), _mm512_set1_ps(g_scale.v[b[sb]])); \
        acc = _mm512_fmadd_ps(v, xs, acc);                                                     \
    }
            IK2_SUB(0, acc0)
            IK2_SUB(1, acc1)
            IK2_SUB(2, acc0)
            IK2_SUB(3, acc1)
#undef IK2_SUB
        }
        out[r - r0] = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
    }
}
#endif

void nvfp4_rows_scalar(const uint8_t* W, int K, int r0, int r1, const float* x, float* out) {
    static const int kv[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    const int nb = K / 64;
    const size_t rb = (size_t) nb * 36;
    for (int r = r0; r < r1; ++r) {
        const uint8_t* b = W + (size_t) r * rb;
        double acc = 0.0;
        for (int i = 0; i < nb; ++i, b += 36)
            for (int sb = 0; sb < 4; ++sb) {
                float a = 0.0f;
                for (int j = 0; j < 8; ++j) {
                    const uint8_t by = b[4 + sb * 8 + j];
                    a += kv[by & 0xF] * x[i * 64 + sb * 16 + j] + kv[by >> 4] * x[i * 64 + sb * 16 + j + 8];
                }
                acc += (double) g_scale.v[b[sb]] * a;
            }
        out[r - r0] = (float) acc;
    }
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx512f,avx512bw,avx512vl,fma,f16c")))
void q8_0_rows_avx512(const uint8_t* W, int K, int r0, int r1, const float* x, float* out) {
    const int nb = K / 32;
    const size_t rb = (size_t) nb * 34;
    for (int r = r0; r < r1; ++r) {
        const uint8_t* b = W + (size_t) r * rb;
        __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
        const float* xp = x;
        for (int i = 0; i < nb; ++i, b += 34, xp += 32) {
            uint16_t h;
            std::memcpy(&h, b, 2);
            const __m512 d = _mm512_set1_ps(_cvtsh_ss(h));
            const __m512 v0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*) (b + 2))));
            const __m512 v1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*) (b + 18))));
            acc0 = _mm512_fmadd_ps(v0, _mm512_mul_ps(_mm512_loadu_ps(xp), d), acc0);
            acc1 = _mm512_fmadd_ps(v1, _mm512_mul_ps(_mm512_loadu_ps(xp + 16), d), acc1);
        }
        out[r - r0] = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
    }
}
#endif

float fp16_to_f32(uint16_t h) {
    const uint32_t s = (uint32_t) (h & 0x8000) << 16, e = (h >> 10) & 0x1F, m = h & 0x3FF;
    if (e == 0) return (s ? -1.0f : 1.0f) * std::ldexp((float) m, -24);
    if (e == 31) return m ? NAN : (s ? -INFINITY : INFINITY);
    const uint32_t bits = s | ((e + 112) << 23) | (m << 13);
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

void q8_0_rows_scalar(const uint8_t* W, int K, int r0, int r1, const float* x, float* out) {
    const int nb = K / 32;
    const size_t rb = (size_t) nb * 34;
    for (int r = r0; r < r1; ++r) {
        const uint8_t* b = W + (size_t) r * rb;
        double acc = 0.0;
        for (int i = 0; i < nb; ++i, b += 34) {
            uint16_t h;
            std::memcpy(&h, b, 2);
            float a = 0.0f;
            for (int j = 0; j < 32; ++j) a += (float) (int8_t) b[2 + j] * x[i * 32 + j];
            acc += (double) fp16_to_f32(h) * a;
        }
        out[r - r0] = (float) acc;
    }
}

}  // namespace

void q8_0_rows(const uint8_t* W, int K, int r0, int r1, const float* x, float* out) {
    const Isa v = isa();
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (v == Isa::avx512) {
        q8_0_rows_avx512(W, K, r0, r1, x, out);
        return;
    }
#endif
#if defined(IK2_CPU_AVX2)
    if (v == Isa::avx2) {
        avx2::q8_0_rows(W, K, r0, r1, x, out);
        return;
    }
#endif
    (void) v;
    q8_0_rows_scalar(W, K, r0, r1, x, out);
}

void nvfp4_rows(const uint8_t* W, int K, int r0, int r1, const float* x, float* out) {
    const Isa v = isa();
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (v == Isa::avx512) {
        nvfp4_rows_avx512(W, K, r0, r1, x, out);
        return;
    }
#endif
#if defined(IK2_CPU_AVX2)
    if (v == Isa::avx2) {
        avx2::nvfp4_rows(W, K, r0, r1, x, out, g_scale.v);
        return;
    }
#endif
    (void) v;
    nvfp4_rows_scalar(W, K, r0, r1, x, out);
}

const char* isa_name() {
    switch (isa()) {
        case Isa::avx512: return "avx512";
        case Isa::avx2: return "avx2";
        default: return "none";
    }
}

void force_scalar_for_test(const uint8_t* W, int K, int r0, int r1, const float* x, float* out, bool q8) {
    (q8 ? q8_0_rows_scalar : nvfp4_rows_scalar)(W, K, r0, r1, x, out);
}

void post_expert(Pool& pool, ExpertJob* job, int C, int F, float gcap, float ucap) {
    job->gu.resize((size_t) 2 * F);
    job->h.resize(F);
    const int n = std::max(1, pool.size());
    auto down = [&pool, job, C, F, n]() {
        for (int c = 0; c < n; ++c) {
            const int r0 = (int) ((long) C * c / n), r1 = (int) ((long) C * (c + 1) / n);
            pool.post([job, F, r0, r1]() {
                (job->q8 ? q8_0_rows : nvfp4_rows)(job->down, F, r0, r1, job->h.data(), job->y + r0);
            });
        }
    };
    job->left = n;   // the chunks of gate and up rows, each with its rows' activation
    for (int c = 0; c < n; ++c) {
        const int r0 = (int) ((long) F * c / n), r1 = (int) ((long) F * (c + 1) / n);
        pool.post([job, C, F, gcap, ucap, r0, r1, down]() {
            auto rows = job->q8 ? q8_0_rows : nvfp4_rows;
            float* g = job->gu.data();
            float* u = job->gu.data() + F;
            rows(job->gate, C, r0, r1, job->x, g + r0);
            rows(job->up, C, r0, r1, job->x, u + r0);
            for (int i = r0; i < r1; ++i) {
                const float gs = g[i] * job->sg, us = u[i] * job->su;
                job->h[i] = gcap * std::tanh(gs / gcap) * (1.0f / (1.0f + std::exp(-gs))) * ucap * std::tanh(us / ucap);
            }
            if (--job->left == 0) down();   // the last chunk: down's rows, which need all of h
        });
    }
}

namespace {
int env_int(const char* name, int dflt) {
    const char* v = std::getenv(name);
    return v && *v ? std::max(1, std::atoi(v)) : dflt;
}
}  // namespace

// The chunks: [0, n * per1) a job's rows1 gate and up rows (and their activation), job-major; then [n * per1, total)
// a job's rows2 down rows, which wait for the job's gate / up chunks (taken earlier, so mostly done by then).  Rows of
// ~80 KB a chunk: big enough that taking one costs nothing beside it, small enough that the efficient cores' slower
// chunks do not hold the batch's end.
void Pool::run_experts(ExpertJob* jobs, int n, int C, int F, float gcap, float ucap) {
    static const int rows1 = env_int("IK2_LANE_ROWS1", 32), rows2 = env_int("IK2_LANE_ROWS2", 64);
    if (n <= 0) return;
    if (n > kMaxJobs) std::abort();
    if (b_h_.size() < (size_t) kMaxJobs * F) b_h_.assign((size_t) kMaxJobs * F, 0.0f);
    b_jobs_ = jobs, b_n_ = n, b_C_ = C, b_F_ = F, b_gcap_ = gcap, b_ucap_ = ucap;
    b_rows1_ = rows1, b_rows2_ = rows2;
    b_per1_ = (F + rows1 - 1) / rows1, b_per2_ = (C + rows2 - 1) / rows2;
    b_total_ = n * (b_per1_ + b_per2_);
    for (int j = 0; j < n; ++j) left1_[j].store(b_per1_, std::memory_order_relaxed);
    done_chunks_.store(0, std::memory_order_relaxed);
    const uint32_t g = gen_.load(std::memory_order_relaxed) + 1;
    next_.store((uint64_t) g << 32, std::memory_order_release);
    gen_.store(g, std::memory_order_seq_cst);
    if (sleepers_.load() > 0) {
        std::lock_guard<std::mutex> lk(m_);
        cv_.notify_all();
    }
}

void Pool::batch_work(uint32_t gen) {
    const int total = b_total_, n = b_n_, C = b_C_, F = b_F_, per1 = b_per1_, per2 = b_per2_;
    const int rows1 = b_rows1_, rows2 = b_rows2_;
    const float gcap = b_gcap_, ucap = b_ucap_;
    ExpertJob* jobs = b_jobs_;
    float* hbuf = b_h_.data();
    float g[256], u[256];
    for (;;) {
        uint64_t v = next_.load(std::memory_order_acquire);
        int k;
        for (;;) {   // claim the next chunk of this batch (none: another batch's counter, or every chunk taken)
            if ((uint32_t) (v >> 32) != gen) return;
            k = (int) (uint32_t) v;
            if (k >= total) return;
            if (next_.compare_exchange_weak(v, v + 1, std::memory_order_acq_rel)) break;
        }
        if (k < n * per1) {
            const int j = k / per1, c = k % per1;
            ExpertJob* job = &jobs[j];
            const int r0 = c * rows1, r1 = std::min(F, r0 + rows1), m = r1 - r0;
            auto rows = job->q8 ? q8_0_rows : nvfp4_rows;
            for (int a = 0; a < m; a += 256) {   // (rows1 is small; the loop only guards a large IK2_LANE_ROWS1)
                const int b0 = r0 + a, b1 = std::min(r1, b0 + 256);
                rows(job->gate, C, b0, b1, job->x, g);
                rows(job->up, C, b0, b1, job->x, u);
                float* h = hbuf + (size_t) j * F;
                for (int i = b0; i < b1; ++i) {
                    const float gs = g[i - b0] * job->sg, us = u[i - b0] * job->su;
                    h[i] = gcap * std::tanh(gs / gcap) * (1.0f / (1.0f + std::exp(-gs))) * ucap * std::tanh(us / ucap);
                }
            }
            left1_[j].fetch_sub(1, std::memory_order_acq_rel);
        } else {
            const int k2 = k - n * per1, j = k2 / per2, c = k2 % per2;
            ExpertJob* job = &jobs[j];
            while (left1_[j].load(std::memory_order_acquire) > 0) _mm_pause();
            const int r0 = c * rows2, r1 = std::min(C, r0 + rows2);
            (job->q8 ? q8_0_rows : nvfp4_rows)(job->down, F, r0, r1, hbuf + (size_t) j * F, job->y + r0);
        }
        done_chunks_.fetch_add(1, std::memory_order_acq_rel);
    }
}

}  // namespace ik2::cpu
