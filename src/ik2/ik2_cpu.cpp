// src/ik2/ik2_cpu.cpp - mantissa-ik2's CPU lane (the interface: ik2_cpu.hpp).
#include "ik2_cpu.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#endif

namespace ik2::cpu {

#if defined(IK2_CPU_AVX2)
// ik2_cpu_avx2.cpp: the kernels for CPUs with AVX2 + FMA + F16C (compiled with AVX2 on, called only after has_avx2())
namespace avx2 {
void nvfp4_rows(const uint8_t* W, int K, int r0, int r1, const float* x, float* out, const float* scale);
void q8_0_rows(const uint8_t* W, int K, int r0, int r1, const float* x, float* out);
// the NVFP4 rows on an activation of 16 bits, that activation, and h from the gate and up rows' sums
void nvfp4_act(const float* x, int K, Act64* q);
void nvfp4_rows_i16(const uint8_t* W, int K, int r0, int r1, const Act64* q, float* out);
void glu(const float* g, const float* u, int n, float sg, float su, float gcap, float ucap, float* h);
bool i16_vnni();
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

// A wait on chunks another thread of the lane holds: a short spin, then the core given away every kYieldEvery spins.
// With more threads ready than cores - a build or another program busy beside the engine, or more workers than the
// CPU has cores - the thread holding the chunk may be the one the OS put aside, and a waiter that only spins keeps it
// from running on its core until the scheduler's slice ends (milliseconds, every token's every visit).
constexpr uint32_t kYieldEvery = 1024;   // (~30-100 us of _mm_pause: a chunk's rows take ~10-50 us)
inline void relax(uint32_t& spin) {
    if (++spin % kYieldEvery) _mm_pause();
    else std::this_thread::yield();
}

}  // namespace

bool available() {
    return isa() != Isa::none;
}

Pool::Pool(int n) {
    for (int i = 0; i < n; ++i)
        th_.emplace_back([this]() {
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
                    _mm_pause();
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
        for (uint32_t spin = 0; done_chunks_.load(std::memory_order_acquire) < b_total_;) relax(spin);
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

bool lane_i16() {
#if defined(IK2_CPU_AVX2)
    static const bool on = [] {
        const char* v = std::getenv("IK2_LANE_I16");
        if (v && *v) return std::atoi(v) != 0 && has_avx2();
        return has_avx2();   // (faster than the AVX-512 F32 rows too: 11.5 -> 22 GB/s, 4 cores of a Sapphire Rapids)
    }();
    return on;
#else
    return false;
#endif
}

const char* isa_name() {
#if defined(IK2_CPU_AVX2)
    if (lane_i16()) return avx2::i16_vnni() ? "avx2 vnni int16" : "avx2 int16";
#endif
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
#if defined(IK2_CPU_AVX2)
    if (lane_i16()) {   // the jobs' activations in 16 bits, here: ~1 us each, and a token's experts share theirs
        const size_t cb = (size_t) C / 64, fb = (size_t) F / 64;
        if (b_xq_.size() < kMaxJobs * cb) b_xq_.resize(kMaxJobs * cb);
        if (b_hq_.size() < kMaxJobs * fb) b_hq_.resize(kMaxJobs * fb);
        for (int j = 0; j < n; ++j) {
            b_xq_of_[j] = nullptr;
            if (jobs[j].q8) continue;
            for (int i = j - 1; i >= 0 && !b_xq_of_[j]; --i)
                if (jobs[i].x == jobs[j].x) b_xq_of_[j] = b_xq_of_[i];
            if (b_xq_of_[j]) continue;
            Act64* q = b_xq_.data() + (size_t) j * cb;
            avx2::nvfp4_act(jobs[j].x, C, q);
            b_xq_of_[j] = q;
        }
    }
#endif
    for (int j = 0; j < n; ++j) left1_[j].store(b_per1_ + 1, std::memory_order_relaxed);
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
#if defined(IK2_CPU_AVX2)
    const bool i16 = lane_i16();
    Act64* hq = b_hq_.data();
#endif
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
#if defined(IK2_CPU_AVX2)
                if (i16 && !job->q8) {
                    avx2::nvfp4_rows_i16(job->gate, C, b0, b1, b_xq_of_[j], g);
                    avx2::nvfp4_rows_i16(job->up, C, b0, b1, b_xq_of_[j], u);
                    avx2::glu(g, u, b1 - b0, job->sg, job->su, gcap, ucap, hbuf + (size_t) j * F + b0);
                    continue;
                }
#endif
                rows(job->gate, C, b0, b1, job->x, g);
                rows(job->up, C, b0, b1, job->x, u);
                float* h = hbuf + (size_t) j * F;
                for (int i = b0; i < b1; ++i) {
                    const float gs = g[i - b0] * job->sg, us = u[i - b0] * job->su;
                    h[i] = gcap * std::tanh(gs / gcap) * (1.0f / (1.0f + std::exp(-gs))) * ucap * std::tanh(us / ucap);
                }
            }
            if (left1_[j].fetch_sub(1, std::memory_order_acq_rel) == 2) {   // the last one: h is whole
#if defined(IK2_CPU_AVX2)
                if (i16 && !job->q8) avx2::nvfp4_act(hbuf + (size_t) j * F, F, hq + (size_t) j * (F / 64));
#endif
                left1_[j].store(0, std::memory_order_release);
            }
        } else {
            const int k2 = k - n * per1, j = k2 / per2, c = k2 % per2;
            ExpertJob* job = &jobs[j];
            for (uint32_t spin = 0; left1_[j].load(std::memory_order_acquire) > 0;) relax(spin);
            const int r0 = c * rows2, r1 = std::min(C, r0 + rows2);
#if defined(IK2_CPU_AVX2)
            if (i16 && !job->q8) avx2::nvfp4_rows_i16(job->down, F, r0, r1, hq + (size_t) j * (F / 64), job->y + r0);
            else
#endif
                (job->q8 ? q8_0_rows : nvfp4_rows)(job->down, F, r0, r1, hbuf + (size_t) j * F, job->y + r0);
        }
        done_chunks_.fetch_add(1, std::memory_order_acq_rel);
    }
}

}  // namespace ik2::cpu
