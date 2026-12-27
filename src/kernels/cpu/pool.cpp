// src/kernels/cpu/pool.cpp - P2.S3: the CPU expert pool.  Read pool.hpp first; it explains the protocol.
#include "strata/kernels/cpu/pool.hpp"
#include "strata/core/progress.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"

#include <algorithm>
#include <cmath>
#include <chrono>
#include "strata/platform/cpu_relax.hpp"
#include "strata/platform/cpu_rest.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <pthread.h>
#include <sched.h>
#endif

namespace strata::kernels::cpu {

namespace {
/// Hybrid CPUs whose OS reports some cores outside every L3 (a Core Ultra's low-power E-cores on the SoC tile): how
/// many cores ARE in an L3 - physical_cores() puts them first - else -1.  The pool's default leaves the others out.
std::atomic<int> g_l3_cores{-1};
constexpr uint64_t pack_head(uint32_t epoch, uint32_t n, uint32_t i) {
    return ((uint64_t) epoch << 32) | ((uint64_t) n << 16) | (uint64_t) i;
}
}  // namespace

std::vector<int> physical_cores(bool skip_first) {
    std::vector<int> cores;
#if defined(_WIN32)
    // Ask the OS rather than assuming a layout.  `hardware_concurrency()` returns LOGICAL processors, and on
    // every SMT machine half of them are siblings - pinning one worker to each of the first N would put two
    // workers on each physical core and halve the bandwidth the expert kernel is bound by.
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    if (len == 0) {
        for (unsigned i = 0; i < std::thread::hardware_concurrency(); ++i) cores.push_back((int) i);
    } else {
        std::vector<char> buf(len);
        if (GetLogicalProcessorInformationEx(RelationProcessorCore,
                                             (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX) buf.data(), &len)) {
            // Hybrid CPUs (Intel 12th gen and later, Core Ultra): the fastest cores first, so `--pool-workers N`
            // takes the P-cores rather than the first N in the OS's numbering, and the low-power E-cores of a Core
            // Ultra's SoC tile (no L3 of the compute tile: a fraction of its memory bandwidth) last - a pool phase
            // waits for its slowest worker.  Order: in an L3 first, then EfficiencyClass (higher = faster), then
            // the OS's number.  (The review of the Qwen4 port: the 285H's 6 P + 8 E + 2 LP E cores.)
            struct C { int cpu; int eff; bool l3; };
            std::vector<C> found;
            const char* p = buf.data();
            const char* end = p + len;
            while (p < end) {
                const auto* e = (const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*) p;
                if (e->Relationship == RelationProcessorCore) {
                    const GROUP_AFFINITY& g = e->Processor.GroupMask[0];
                    for (int bit = 0; bit < 64; ++bit)
                        if (g.Mask & (1ull << bit)) {
                            found.push_back({(int) (g.Group * 64 + bit), (int) e->Processor.EfficiencyClass, false});
                            break;
                        }
                }
                p += e->Size;
            }
            DWORD clen = 0;
            GetLogicalProcessorInformationEx(RelationCache, nullptr, &clen);
            std::vector<char> cbuf(clen);
            bool any_l3 = false;
            if (clen > 0 && GetLogicalProcessorInformationEx(RelationCache,
                                                             (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX) cbuf.data(), &clen)) {
                for (const char* q = cbuf.data(); q < cbuf.data() + clen;) {
                    const auto* e = (const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*) q;
                    if (e->Relationship == RelationCache && e->Cache.Level == 3) {
                        any_l3 = true;
                        const GROUP_AFFINITY& g = e->Cache.GroupMask;
                        for (C& c : found)
                            if (c.cpu / 64 == (int) g.Group && ((g.Mask >> (c.cpu % 64)) & 1)) c.l3 = true;
                    }
                    q += e->Size;
                }
            }
            if (!any_l3) for (C& c : found) c.l3 = true;   // (no L3 reported at all: do not demote every core)
            const int in_l3 = (int) std::count_if(found.begin(), found.end(), [](const C& c) { return c.l3; });
            g_l3_cores.store(in_l3 < (int) found.size() ? in_l3 : -1);
            std::stable_sort(found.begin(), found.end(), [](const C& a, const C& b) {
                if (a.l3 != b.l3) return a.l3;
                if (a.eff != b.eff) return a.eff > b.eff;
                return a.cpu < b.cpu;
            });
            for (const C& c : found) cores.push_back(c.cpu);
        }
    }
#else
    // The logical CPUs this process may run on, ONE PER PHYSICAL CORE (issue #40): SMT siblings share a core's
    // load/store bandwidth, so a worker on each would put two workers on one core, as the Windows branch above
    // explains.  sysfs names each CPU's (package, core); the first allowed CPU of each pair is kept, so a taskset
    // that leaves out the first sibling still gets its core.  Without sysfs every allowed CPU counts, as before.
    auto topo = [](int cpu, const char* what) -> long {
        char path[96];
        std::snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/topology/%s", cpu, what);
        long v = -1;
        if (std::FILE* f = std::fopen(path, "r")) {
            if (std::fscanf(f, "%ld", &v) != 1) v = -1;
            std::fclose(f);
        }
        return v;
    };
    std::vector<int> allowed;
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof set, &set) == 0) {
        for (int i = 0; i < CPU_SETSIZE; ++i)
            if (CPU_ISSET(i, &set)) allowed.push_back(i);
    } else {
        for (unsigned i = 0; i < std::thread::hardware_concurrency(); ++i) allowed.push_back((int) i);
    }
    std::vector<std::pair<long, long>> seen;
    for (int cpu : allowed) {
        const long pkg = topo(cpu, "physical_package_id"), core = topo(cpu, "core_id");
        if (pkg >= 0 && core >= 0) {
            const std::pair<long, long> key{pkg, core};
            if (std::find(seen.begin(), seen.end(), key) != seen.end()) continue;   // an SMT sibling
            seen.push_back(key);
        }
        cores.push_back(cpu);
    }
#endif
    if (skip_first && !cores.empty()) cores.erase(cores.begin());
    return cores;
}

namespace {

// a worker is tied to its one core
void pin_this_thread(int core) {
    if (core < 0) return;
#if defined(_WIN32)
    SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR) 1 << (core & 63));
#else
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(core, &set);
    pthread_setaffinity_np(pthread_self(), sizeof set, &set);
#endif
}

}  // namespace

long long pin_current_thread(int core) {
    if (core < 0) return -1;
#if defined(_WIN32)
    // `SetThreadAffinityMask` RETURNS the previous mask, or 0 on failure - so 0 doubles as the error, which is
    // why the caller must not treat it as a restorable value.
    const DWORD_PTR prev = SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR) 1 << (core & 63));
    return prev == 0 ? -1 : (long long) prev;
#else
    cpu_set_t prev;
    CPU_ZERO(&prev);
    if (pthread_getaffinity_np(pthread_self(), sizeof prev, &prev) != 0) return -1;
    unsigned long mask = 0;
    for (int i = 0; i < CPU_SETSIZE && i < 64; ++i)
        if (CPU_ISSET(i, &prev)) mask |= 1ul << i;
    pin_this_thread(core);
    return (long long) mask;
#endif
}

void restore_thread_affinity(long long previous) {
    if (previous <= 0) return;
#if defined(_WIN32)
    SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR) previous);
#else
    cpu_set_t set;
    CPU_ZERO(&set);
    for (int i = 0; i < 64; ++i)
        if ((previous >> i) & 1) CPU_SET(i, &set);
    pthread_setaffinity_np(pthread_self(), sizeof set, &set);
#endif
}

namespace {
std::atomic<const ExpertPool*> g_diag_pool{nullptr};
void diag_active_pool(std::FILE* f) {
    if (const ExpertPool* p = g_diag_pool.load()) p->diag(f);
}
int64_t now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}
int64_t now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}
// MANTISSA_POOL_PARK_WAIT: whether a phase waits for every worker to park again before it returns and before the
// next one is published.  ON by default (=0 turns it off).  Without it the protocol is still safe: every claim
// carries its batch's epoch (issue #29), so a worker on its way back to the park can only fail its claim, and
// `wait_done` already proves every job of the phase has finished (pool_split_test checks it bit for bit).  But
// the field test on a Core Ultra 9 285H (2026-12-05, Qwen4 35B-A3B, 3 runs each) found no decode gain without the
// wait and prompts ~2% slower in 3 runs of 3, so the default stays the measured one.  The tail trace below showed
// where that CPU's time goes instead: tasks held mid-way (4.6 s) over the work itself (2.1 s), on the E-core
// workers - see kTasksPerThread.
bool park_wait() {
    static const bool v = [] { const char* e = std::getenv("MANTISSA_POOL_PARK_WAIT"); return !(e && e[0] == '0'); }();
    return v;
}
// Each row-split phase is cut into this many tasks per thread.  A thread that is slow (an E-core, or preempted) holds
// its task's rows to the end, so smaller tasks let the fast threads take more of the phase; too small and the claims
// cost more than they save.
constexpr int kTasksPerThread = 3;
// The fused batch's: Basalt's AVX-2 value (its quarter-size tail parts keep the claims few enough).
constexpr int kFusedTasksPerThread = 8;
// MANTISSA_POOL_TAIL=1: where a slow pool phase lost its time (the GPU waits on the slowest task of every layer's
// phase).  Each task's thread, start and end are recorded; every 4096 phases one line gives the phase time's
// percentiles and, for the phases over 100 us, whether the slowest thread was held MID-TASK (its task ran more
// than 4x the phase's median task: preempted or stalled while it held rows) or STARTED LATE (its first claim came
// over 50 us after the publish: a late wake-up), and which threads those were.
bool tail_trace() {
    static const bool v = [] { const char* e = std::getenv("MANTISSA_POOL_TAIL"); return e && e[0] == '1'; }();
    return v;
}
// MANTISSA_POOL_RESCUE (a trial): after how many us a running part is done again by an idle thread; 0 never
int rescue_us() {
    static const int v = [] { const char* e = std::getenv("MANTISSA_POOL_RESCUE"); return e ? std::atoi(e) : 0; }();
    return v;
}
}  // namespace

void ExpertPool::diag(std::FILE* f) const {
    const uint64_t h = head_.load();
    std::fprintf(f, "  expert pool: epoch %u, batch epoch %u: %u of %u jobs claimed, %u done; %u of %d workers parked, "
                    "%u sleeping; mode %d\n", epoch_.load(), (uint32_t) (h >> 32), (uint32_t) h & 0xffffu,
                 (uint32_t) (h >> 16) & 0xffffu, done_.load(), parked_.load(), n_, sleepers_.load(), mode_);
    std::fprintf(f, "  expert pool threads:");
    for (int i = 0; i < n_; ++i) {
        const int32_t s = wstate_[(size_t) i].load();
        if (s == kParked) std::fprintf(f, " w%d=parked", i);
        else if (s == kSleeping) std::fprintf(f, " w%d=sleeping", i);
        else if (s == kBetween) std::fprintf(f, " w%d=draining", i);
        else std::fprintf(f, " w%d=job%d", i, s);
    }
    const int32_t hs = hstate_.load();
    const char* hn = hs == kIdle ? "idle" : hs == kWaitParked ? "waiting for the workers to park"
                   : hs == kWaitDone ? "waiting for the jobs to finish" : "running a job";
    std::fprintf(f, "; host %s", hn);
    if (hs >= 0) std::fprintf(f, " %d", hs);
    std::fprintf(f, " for %lld ms\n", (long long) (now_ms() - hstate_ms_.load()));
}

ExpertPool::ExpertPool(int n_workers, bool pin, bool host_works) : host_works_(host_works) {
    if (const char* e = std::getenv("MANTISSA_POOL_SPIN_US"))   // a test knob; see kSpinBeforeSleep
        spin_before_sleep_ = std::chrono::microseconds((std::max)(0, std::atoi(e)));
    const std::vector<int> cores = physical_cores(true);
    n_ = n_workers > 0 ? n_workers : (int) cores.size();
    // The default on a hybrid CPU with cores outside the L3 (the 285H: 6 P + 8 E in it, 2 LP E-cores on the SoC
    // tile): the L3's cores less the host's and five left to the OS and the GPU driver - a pool phase waits for its
    // slowest worker, and 13 workers (every L3 core) decode slower.  It was "less two" (12 workers on the 285H) until
    // the field test of the 8 GB laptop: with 12 workers the E-cores ran at 90% while decoding and an ordinary thread
    // woke up to 18-22 ms late at p99 (40 ms at worst; typing lagged), with 8 at 1 ms (4 ms at worst, as idle), for
    // 59 tok/s instead of 61 and the same prompt speed.  At least the L3's cores less one, up to 4, on a small CPU.
    // --pool-workers keeps its own count.
    if (n_workers <= 0 && g_l3_cores.load() > 0) {
        const int l3 = g_l3_cores.load();
        n_ = (std::min)(n_, (std::max)({1, (std::min)(4, l3 - 1), l3 - 6}));
    }
    if (n_ < 1) n_ = 1;
    scratch_.resize((size_t) n_);
    wstate_.reset(new std::atomic<int32_t>[(size_t) n_]);
    for (int i = 0; i < n_; ++i) wstate_[(size_t) i].store(kParked);
    hstate_ms_.store(now_ms());
    g_diag_pool.store(this);
    strata::core::diag_pool_fn().store(&diag_active_pool);
    split_.resize((size_t) kMaxSplit);
    split_multi_.resize((size_t) kMaxSplitMulti);
    parts_.reset(new Part[(size_t) kMaxRescue]);
    fused_.reset(new FusedExpert[(size_t) kMaxSplitMulti]);
    threads_.reserve((size_t) n_);
    for (int i = 0; i < n_; ++i) {
        const int core = pin ? (i < (int) cores.size() ? cores[(size_t) i] : -1) : -1;
        threads_.emplace_back([this, i, core] {
            pin_this_thread(core);
            worker(i);
        });
    }
}

ExpertPool::~ExpertPool() {
    const ExpertPool* self = this;
    g_diag_pool.compare_exchange_strong(self, nullptr);
    stop_.store(true, std::memory_order_release);
    // Bump the epoch so a PARKED worker notices the stop flag rather than sleeping through it.
    publish();
    for (auto& t : threads_) t.join();
}

void ExpertPool::publish() {
    // Both sides are seq_cst, and that is the whole lost-wakeup argument: a worker going to sleep does
    // `sleepers_++` and then reads `epoch_`, the host does `epoch_++` and then reads `sleepers_`.  In one total
    // order at least one of them sees the other's write - the worker sees the new epoch and does not sleep, or
    // the host sees the sleeper and notifies under the mutex the worker holds until it is inside `wait`.
    // On x86 the fetch_add is a locked xadd either way, so this costs the token path nothing.
    epoch_.fetch_add(1, std::memory_order_seq_cst);
    if (sleepers_.load(std::memory_order_seq_cst) != 0) {
        std::lock_guard<std::mutex> lk(sleep_mu_);
        sleep_cv_.notify_all();
    }
}

void ExpertPool::worker(int id) {
    uint32_t seen = 0;
    // ARRIVE at the park before the first wait, so `parked_ == n_` is true from construction.  Counting only
    // on the RETURN from a drain leaves `parked_` at 0 until each worker has finished one batch, and the first
    // `run()` - which waits for `parked_ == n_` before publishing - then deadlocks.  It deadlocks on the very
    // first call, which is the good case; a version that deadlocked on the second would be far worse.
    parked_.fetch_add(1, std::memory_order_acq_rel);
    for (;;) {
        // Park: wait for work.  A rest until `epoch_` is written (cpu_rest.hpp), or `_mm_pause` rather than a bare
        // spin because it yields the pipeline to the sibling hyperthread; `epoch_` is bumped once per LAYER, not once per expert, so most of these
        // iterations are spent here with nothing to do.
        //
        // **AND NOTHING ELSE HAPPENS IN HERE.**  This loop used to do `pauses_.fetch_add(1)` on every iteration
        // - a locked read-modify-write, five workers against one cache line - so the workers spent their wait
        // invalidating each other's caches and the very line the host writes to publish work.  The counter was
        // diagnostic and nothing branched on it.  See the note on the atomics in pool.hpp.
        //
        // After `kSpinBeforeSleep` with no work the worker sleeps instead (issue #4).  The clock is read once
        // every 1024 pauses, so the spin itself is unchanged.
        const auto parked_at = std::chrono::steady_clock::now();
        uint32_t spins = 0;
        while (epoch_.load(std::memory_order_acquire) == seen) {
            if (stop_.load(std::memory_order_relaxed)) return;
            spins += strata_cpu_wait(&epoch_, seen);
            if ((spins & 1023u) != 0) continue;
            if (std::chrono::steady_clock::now() - parked_at < spin_before_sleep_) continue;
            std::unique_lock<std::mutex> lk(sleep_mu_);
            wstate_[(size_t) id].store(kSleeping, std::memory_order_relaxed);
            sleepers_.fetch_add(1, std::memory_order_seq_cst);
            sleep_cv_.wait(lk, [&] {
                return epoch_.load(std::memory_order_seq_cst) != seen || stop_.load(std::memory_order_relaxed);
            });
            sleepers_.fetch_sub(1, std::memory_order_relaxed);
            wstate_[(size_t) id].store(kParked, std::memory_order_relaxed);
        }
        if (stop_.load(std::memory_order_acquire)) return;
        // acquire: the batch this epoch published (`head`, and the description before it) is visible from here
        seen = epoch_.load(std::memory_order_acquire);
        parked_.fetch_sub(1, std::memory_order_acq_rel);   // leaving the park

        // Drain: one claim per iteration, so a slow worker takes fewer experts and a fast one takes more.
        // Every job is the same size (all experts are 1,382,400 bytes), so there is nothing to schedule.  Only
        // this epoch's jobs: if the host has already moved on, the claims fail and the worker parks again.
        wstate_[(size_t) id].store(kBetween, std::memory_order_relaxed);
        drain(id, scratch_[(size_t) id], seen);
        wstate_[(size_t) id].store(kParked, std::memory_order_relaxed);
        parked_.fetch_add(1, std::memory_order_acq_rel);   // back at the park
    }
}

int ExpertPool::claim(uint32_t epoch) {
    uint64_t h = head_.load(std::memory_order_acquire);
    for (;;) {
        if ((uint32_t) (h >> 32) != epoch) return -1;               // not the batch this thread woke for
        const uint32_t n = (uint32_t) (h >> 16) & 0xffffu, i = (uint32_t) h & 0xffffu;
        if (i >= n) return -1;                                       // exhausted
        if (head_.compare_exchange_weak(h, h + 1, std::memory_order_acq_rel, std::memory_order_acquire))
            return (int) i;
    }
}

uint32_t ExpertPool::begin_batch(int n) {
    if (n < 0 || n > 0xffff) {
        std::fprintf(stderr, "mantissa: expert pool batch of %d jobs is out of range\n", n);
        std::abort();
    }
    // Every job of the previous batch has completed (`wait_done`), and a claim of it can no longer succeed, so
    // nothing adds to `done` until this batch's first claim - which the release below orders after the reset.
    done_.store(0, std::memory_order_relaxed);
    const uint32_t e = epoch_.load(std::memory_order_relaxed) + 1;   // only the host bumps the epoch
    head_.store(pack_head(e, (uint32_t) n, 0), std::memory_order_release);
    publish();
    return e;
}

void ExpertPool::wait_parked(const char* what) {
    hstate_.store(kWaitParked, std::memory_order_relaxed);
    hstate_ms_.store(now_ms(), std::memory_order_relaxed);
    uint32_t spins = 0;
    std::chrono::steady_clock::time_point t0{};
    for (uint32_t in; (in = parked_.load(std::memory_order_acquire)) != (uint32_t) n_;) {
        spins += strata_cpu_wait(&parked_, in);
        if ((spins & 1023u) != 0) continue;
        const auto now = std::chrono::steady_clock::now();
        if (spins == 1024u) t0 = now;
        else if (now - t0 > kStall) {
            std::fprintf(stderr, "mantissa: the CPU expert pool stalled %s (%u of %d workers parked) - stopping the engine "
                                 "so the server can start it again (issue #29)\n",
                         what, parked_.load(), n_);
            std::fflush(stderr);
            std::abort();
        }
    }
}

void ExpertPool::wait_done(int n) {
    hstate_.store(kWaitDone, std::memory_order_relaxed);
    hstate_ms_.store(now_ms(), std::memory_order_relaxed);
    uint32_t spins = 0, seen = 0;
    std::chrono::steady_clock::time_point t0{};
    for (;;) {
        const uint32_t d = done_.load(std::memory_order_acquire);
        if (d >= (uint32_t) n) return;                                // `>=`: never a wait that an overshoot outlives
        spins += strata_cpu_wait(&done_, d);
        if ((spins & 1023u) != 0) continue;
        const auto now = std::chrono::steady_clock::now();
        if (spins == 1024u || d != seen) { t0 = now; seen = d; }     // progress restarts the clock
        else if (now - t0 > kStall) {
            std::fprintf(stderr, "mantissa: the CPU expert pool stalled: %u of %d jobs done, %u of %d workers parked - "
                                 "stopping the engine so the server can start it again (issue #29)\n",
                         d, n, parked_.load(), n_);
            std::fflush(stderr);
            std::abort();
        }
    }
}

void ExpertPool::rescue_part(const Batch& b, int i, int id, bool helper) {
    const uint64_t running = (uint64_t) b.epoch << 2 | 1;
    const bool gu = i < b.n * b.pg;
    const int k = gu ? i : i - b.n * b.pg, parts = gu ? b.pg : b.pd, e = k / parts, part = k % parts;
    const int rows = (int) (gu ? b.f->n_ff : b.f->n_embd), r0 = part_row(part, parts, rows), r1 = part_row(part + 1, parts, rows);
    const ExpertJobMulti j = mjobs_[e];
    // (a helper: if the batch still runs, what was just copied is its own)
    std::atomic_thread_fence(std::memory_order_acquire);
    if (helper && (epoch_.load(std::memory_order_acquire) != b.epoch || done_.load(std::memory_order_acquire) >= (uint32_t) (b.n * (b.pg + b.pd)))) return;
    FusedExpert& fe = fused_[(size_t) e];
    SplitBufMulti& sb = split_multi_[(size_t) e];
    Part& p = parts_[(size_t) i];
    if (!gu && fe.ready.load(std::memory_order_acquire) == 0) {
        prefetch_until_ready(e, j.blob + b.f->down_off + (size_t) r0 * b.f->d_row, (size_t) (r1 - r0) * b.f->d_row);
        while (fe.ready.load(std::memory_order_acquire) == 0) {
            if (epoch_.load(std::memory_order_acquire) != b.epoch) return;
            if (!rescue_help(b, e * b.pg, (e + 1) * b.pg, id)) strata_cpu_pause();
        }
    }
    const int64_t t0 = now_ns();
    if (!helper) {
        p.start.store(t0, std::memory_order_relaxed);
        p.state.store(running, std::memory_order_release);
    }
    alignas(64) thread_local float out[MAXT][H];
    float* o[MAXT];
    for (int t = 0; t < j.nt; ++t) o[t] = out[t];
    if (gu) native_gu_rows(*b.f, j.blob, j.nact, j.nt, o, r0, r1);
    else {
        const void* hq[MAXT];
        for (int t = 0; t < j.nt; ++t) hq[t] = sb.hq[t];
        native_down_rows(*b.f, j.blob, hq, j.nt, o, r0, r1);
    }
    uint64_t want = running;
    if (!p.state.compare_exchange_strong(want, running + 1, std::memory_order_acq_rel)) return;   // the other one was first
    // the batch cannot end before this part's `done`, so its buffers are its own from here on
    for (int t = 0; t < j.nt; ++t) std::memcpy((gu ? sb.ff[t] : j.out[t]) + r0, o[t] + r0, (size_t) (r1 - r0) * sizeof(float));
    if (gu && fe.gu_left.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        for (int t = 0; t < j.nt; ++t) native_quant_h(*b.f, sb.ff[t], sb.hq[t]);
        fe.ready.store(1, std::memory_order_release);
    }
    if (helper) rescued_.fetch_add(1, std::memory_order_relaxed);
    if (tail_trace() && i < kTraceMax) { tr_start_[i] = t0; tr_who_[i] = id; tr_end_[i] = now_ns(); }
    done_.fetch_add(1, std::memory_order_release);
}

// One part of [lo, hi) that has run too long, done again; false where there is none.
bool ExpertPool::rescue_help(const Batch& b, int lo, int hi, int id) {
    const uint64_t running = (uint64_t) b.epoch << 2 | 1;
    const int64_t late = now_ns() - (int64_t) rescue_us() * 1000;
    for (int i = lo; i < hi; ++i) {
        Part& p = parts_[(size_t) i];
        if (p.state.load(std::memory_order_acquire) != running || p.start.load(std::memory_order_relaxed) > late) continue;
        uint32_t was = p.helper.load(std::memory_order_relaxed);
        if (was == b.epoch || !p.helper.compare_exchange_strong(was, b.epoch, std::memory_order_acq_rel)) continue;
        rescue_part(b, i, id, true);
        return true;
    }
    return false;
}

void ExpertPool::rescue_drain(int id, uint32_t epoch) {
    // (what the host wrote before it published this epoch: whole, if a claim of it succeeds)
    const Batch b{epoch, nfmt_, fused_n_, fused_gu_parts_, fused_d_parts_};
    const uint64_t head = head_.load(std::memory_order_acquire);
    if ((uint32_t) (head >> 32) != epoch) return;
    const uint32_t n = (uint32_t) (head >> 16) & 0xffffu;
    for (int i; (i = claim(epoch)) >= 0;) {
        if (id >= 0) wstate_[(size_t) id].store(i, std::memory_order_relaxed);
        else { hstate_.store(i, std::memory_order_relaxed); hstate_ms_.store(now_ms(), std::memory_order_relaxed); }
        rescue_part(b, i, id, false);
    }
    // nothing left to claim: until the batch is over, a part that takes too long is done here as well
    while (epoch_.load(std::memory_order_acquire) == epoch && done_.load(std::memory_order_acquire) < n)
        if (!rescue_help(b, 0, (int) n, id))
            for (int k = 0; k < 8; ++k) strata_cpu_pause();
}

void ExpertPool::drain(int id, ExpertScratch& scratch, uint32_t epoch) {
    (void) id;
    if (mode_ == 10) return rescue_drain(id, epoch);
    for (;;) {
        const int ci = claim(epoch);
        if (ci < 0) break;
        const uint32_t i = (uint32_t) ci;
        const bool tr = tail_trace() && i < (uint32_t) kTraceMax;
        if (tr) { tr_start_[i] = now_ns(); tr_who_[i] = id; }
        if (id >= 0) wstate_[(size_t) id].store(ci, std::memory_order_relaxed);
        else { hstate_.store(ci, std::memory_order_relaxed); hstate_ms_.store(now_ms(), std::memory_order_relaxed); }
        if (mode_ == 0) {
            const ExpertJob& j = jobs_[i];
            s2_expert_vnni_q(j.blob, *j.act, j.out, scratch);
        } else if (mode_ == 1) {
            const int e = (int) i / parts_a_, part = (int) i % parts_a_;
            const int r0 = FF * part / parts_a_, r1 = FF * (part + 1) / parts_a_;
            s2_expert_gu_rows(jobs_[e].blob, *jobs_[e].act, split_[(size_t) e].ff, r0, r1);
        } else if (mode_ == 2) {
            const int e = (int) i / parts_b_, part = (int) i % parts_b_;
            const int r0 = H * part / parts_b_, r1 = H * (part + 1) / parts_b_;
            s2_expert_down_rows(jobs_[e].blob, split_[(size_t) e].a2, jobs_[e].out, r0, r1);
        } else if (mode_ == 8) {
            // the fused batch: every gate/up part (all claimed before any down part), then the down parts
            const int n = fused_n_, pg = fused_gu_parts_, pd = fused_d_parts_;
            if ((int) i < n * pg) {
                const int e = (int) i / pg, part = (int) i % pg;
                native_gu_range(e, part_row(part, pg, (int) nfmt_->n_ff), part_row(part + 1, pg, (int) nfmt_->n_ff));
                FusedExpert& fe = fused_[(size_t) e];
                if (fe.gu_left.fetch_sub(1, std::memory_order_acq_rel) == 1) {   // the expert's last gate/up part
                    native_quantize(e);
                    fe.ready.store(1, std::memory_order_release);
                }
            } else {
                const int k = (int) i - n * pg, e = k / pd, part = k % pd;
                const int r0 = part_row(part, pd, (int) nfmt_->n_embd), r1 = part_row(part + 1, pd, (int) nfmt_->n_embd);
                // every gate/up part was claimed before this one, so this waits only for parts already running; the
                // wait would leave the memory bus idle, so it first reads this part's down rows into the cache
                if (fused_[(size_t) e].ready.load(std::memory_order_acquire) == 0) {
                    prefetch_until_ready(e, mjobs_[e].blob + nfmt_->down_off + (size_t) r0 * nfmt_->d_row,
                                         (size_t) (r1 - r0) * nfmt_->d_row);
                    wait_ready(e);
                }
                native_down_range(e, r0, r1);
            }
        } else if (mode_ == 9) {
            item_fn_(item_ctx_, (int) i);
        } else {
            // plan v0.3 P6: an equal range of the phase's rows across ALL its experts (a range may span two)
            const int per = mode_ == 3 ? FF : H;
            const int64_t g0 = mrows_ * (int64_t) i / mtasks_, g1 = mrows_ * (int64_t) (i + 1) / mtasks_;
            for (int64_t r = g0; r < g1;) {
                const int e = (int) (r / per), r0 = (int) (r % per);
                const int r1 = (int) std::min<int64_t>(per, r0 + (g1 - r));
                SplitBufMulti& sb = split_multi_[(size_t) e];
                if (mode_ == 3) {
                    float* ff[MAXT];
                    for (int t = 0; t < mjobs_[e].nt; ++t) ff[t] = sb.ff[t];
                    s2_expert_gu_rows_multi(mjobs_[e].blob, mjobs_[e].act, mjobs_[e].nt, ff, r0, r1);
                } else {
                    const ActQ* a2[MAXT];
                    for (int t = 0; t < mjobs_[e].nt; ++t) a2[t] = &sb.a2[t];
                    s2_expert_down_rows_multi(mjobs_[e].blob, a2, mjobs_[e].nt, mjobs_[e].out, r0, r1);
                }
                r += r1 - r0;
            }
        }
        if (tr) tr_end_[i] = now_ns();
        done_.fetch_add(1, std::memory_order_release);
    }
}

void ExpertPool::native_gu_range(int e, int r0, int r1) {
    SplitBufMulti& sb = split_multi_[(size_t) e];
    const ExpertJobMulti& j = mjobs_[e];
    if (nfmt_->gu_type == 42 && q2_own_kernels()) {
        // a native Q2_0 pack: gate and up rows on the Q2_0 kernels, then SwiGLU
        thread_local float gbuf[MAXT][FF], ubuf[MAXT][FF];
        float* gp[MAXT];
        float* up[MAXT];
        for (int t = 0; t < j.nt; ++t) { gp[t] = gbuf[t]; up[t] = ubuf[t]; }
        const int nbk = (int) (nfmt_->n_embd / 64);
        q2_rows_any(j.blob, nfmt_->gu_row, nbk, j.act, j.nt, gp, r0, r1);
        q2_rows_any(j.blob + nfmt_->up_off, nfmt_->gu_row, nbk, j.act, j.nt, up, r0, r1);
        for (int t = 0; t < j.nt; ++t)
            for (int r = r0; r < r1; ++r)
                sb.ff[t][r] = (gbuf[t][r] / (1.f + std::exp(-gbuf[t][r]))) * ubuf[t][r];
        return;
    }
    float* ff[MAXT];
    for (int t = 0; t < j.nt; ++t) ff[t] = sb.ff[t];
    native_gu_rows(*nfmt_, j.blob, j.nact, j.nt, ff, r0, r1);
}

void ExpertPool::native_quantize(int e) {
    SplitBufMulti& sb = split_multi_[(size_t) e];
    for (int t = 0; t < mjobs_[e].nt; ++t)
        if (nfmt_->d_type == 42 && q2_own_kernels()) act_quant_any(sb.ff[t], (int) nfmt_->n_ff, sb.a2[t]);
        else native_quant_h(*nfmt_, sb.ff[t], sb.hq[t]);
}

void ExpertPool::native_down_range(int e, int r0, int r1) {
    SplitBufMulti& sb = split_multi_[(size_t) e];
    const ExpertJobMulti& j = mjobs_[e];
    if (nfmt_->d_type == 42 && q2_own_kernels()) {
        // Q2_0 down (most IQ layers): the AVX-512 kernel, ggml-cpu has only a scalar one on x86
        const ActQ* a2[MAXT];
        for (int t = 0; t < j.nt; ++t) a2[t] = &sb.a2[t];
        q2_rows_any(j.blob + nfmt_->down_off, nfmt_->d_row, (int) (nfmt_->n_ff / 64), a2, j.nt, j.out, r0, r1);
        return;
    }
    const void* hq[MAXT];
    for (int t = 0; t < j.nt; ++t) hq[t] = sb.hq[t];
    native_down_rows(*nfmt_, j.blob, hq, j.nt, j.out, r0, r1);
}

int ExpertPool::part_row(int part, int parts, int rows) const {
    // the last fused_tail_ parts are a quarter of the others: the threads that finish early pick up short parts, so
    // the wait for the slowest one before an expert's down rows, and at the end of the layer, is a quarter of a part
    const int small = (std::min)(fused_tail_, parts / 2), big = parts - small;
    const int64_t units = 4 * (int64_t) (std::min)(part, big) + (std::max)(0, part - big);
    return (int) ((int64_t) rows * units / (4 * (int64_t) big + small));
}

void ExpertPool::prefetch_until_ready(int e, const uint8_t* p, size_t bytes) {
    // into the cache by a load a line (a software prefetch is a hint a core drops when its miss queue is full),
    // checking every 4 KB whether the wait is already over
    uint64_t acc = 0;
    for (size_t o = 0; o < bytes; o += 64) {
        acc += *(const volatile uint64_t*) (p + o);
        if ((o & 4095) == 4032 && fused_[(size_t) e].ready.load(std::memory_order_relaxed) != 0) break;
    }
    warm_sink_.fetch_add(acc, std::memory_order_relaxed);
}

void ExpertPool::wait_ready(int e) {
    uint32_t spins = 0;
    std::chrono::steady_clock::time_point t0{};
    while (fused_[(size_t) e].ready.load(std::memory_order_acquire) == 0) {
        strata_cpu_pause();
        if ((++spins & 1023u) != 0) continue;
        const auto now = std::chrono::steady_clock::now();
        if (spins == 1024u) t0 = now;
        else if (now - t0 > kStall) {
            std::fprintf(stderr, "mantissa: the CPU expert pool stalled: the gate/up rows of expert %d of the batch did "
                                 "not finish (%u of %d tasks done) - stopping the engine so the server can start it "
                                 "again\n", e, done_.load(), njobs_);
            std::fflush(stderr);
            std::abort();
        }
    }
}

void ExpertPool::tail_note(int n, int64_t t_pub, int64_t t_end) {
    // (host thread only, after wait_done: every task's record happened before its `done`)
    const int m = (std::min)(n, kTraceMax);
    const double us = (double) (t_end - t_pub) / 1000.0;
    tr_hist_[us < 25 ? 0 : us < 50 ? 1 : us < 100 ? 2 : us < 200 ? 3 : us < 500 ? 4 : us < 1000 ? 5 : 6] += 1;
    tr_sum_us_ += us;
    ++tr_phases_;
    {
        int64_t first[64], last[64], busy[64] = {};
        int tasks[64] = {};
        for (int i = 0; i < m; ++i) {
            const int w = tr_who_[i] < 0 ? 0 : 1 + (std::min)(tr_who_[i], 62);
            if (tasks[w]++ == 0) { first[w] = tr_start_[i]; last[w] = tr_end_[i]; }
            first[w] = (std::min)(first[w], tr_start_[i]);
            last[w] = (std::max)(last[w], tr_end_[i]);
            busy[w] += tr_end_[i] - tr_start_[i];
        }
        for (int w = 0; w < 64; ++w) {
            if (tasks[w] == 0) continue;
            TailWho& b = tr_by_[w];
            b.late_us += (double) (first[w] - t_pub) / 1000.0;
            b.busy_us += (double) busy[w] / 1000.0;
            b.idle_us += (double) (t_end - last[w]) / 1000.0;
            b.tasks += tasks[w];
            ++b.phases;
        }
    }
    if (us >= 100.0 && m > 0) {
        int slow = 0;
        std::vector<int64_t> dur((size_t) m);
        for (int i = 0; i < m; ++i) {
            dur[(size_t) i] = tr_end_[i] - tr_start_[i];
            if (tr_end_[i] > tr_end_[slow]) slow = i;
        }
        std::vector<int64_t> sorted = dur;
        std::nth_element(sorted.begin(), sorted.begin() + m / 2, sorted.end());
        const int64_t med = sorted[(size_t) m / 2];
        const int who = tr_who_[slow];
        int64_t first = INT64_MAX;   // the slow thread's first claim of the phase
        for (int i = 0; i < m; ++i) if (tr_who_[i] == who) first = (std::min)(first, tr_start_[i]);
        int kind = 2;
        if (dur[(size_t) slow] > 4 * (std::max<int64_t>)(med, 1000)) kind = 0;
        else if (first - t_pub > 50000) kind = 1;
        tr_kind_[kind] += 1;
        tr_kind_us_[kind] += us;
        const int slot = who < 0 ? 0 : 1 + (std::min)(who, 62);
        tr_thread_[slot] += 1;
    }
    if (tr_phases_ % 4096 != 0) return;
    std::string th;
    for (int i = 0; i < 64; ++i)
        if (tr_thread_[i] > 0) {
            char b[40];
            if (i == 0) std::snprintf(b, sizeof b, " host:%lld", tr_thread_[i]);
            else std::snprintf(b, sizeof b, " w%d:%lld", i - 1, tr_thread_[i]);
            th += b;
        }
    std::fprintf(stderr, "mantissa pool tail: %lld phases, mean %.1f us; <25us %lld, 25-50 %lld, 50-100 %lld, 100-200 %lld, "
                         "200-500 %lld, 0.5-1ms %lld, >1ms %lld; over 100 us: held mid-task %lld (%.1f ms), started late %lld "
                         "(%.1f ms), evenly long (the work itself) %lld (%.1f ms); slowest thread:%s\n",
                 (long long) tr_phases_, tr_sum_us_ / (double) tr_phases_, tr_hist_[0], tr_hist_[1], tr_hist_[2], tr_hist_[3],
                 tr_hist_[4], tr_hist_[5], tr_hist_[6], tr_kind_[0], tr_kind_us_[0] / 1000.0, tr_kind_[1],
                 tr_kind_us_[1] / 1000.0, tr_kind_[2], tr_kind_us_[2] / 1000.0, th.c_str());
    std::string by;
    for (int w = 0; w < 64; ++w) {
        const TailWho& b = tr_by_[w];
        if (b.phases == 0) continue;
        char l[160];
        std::snprintf(l, sizeof l, "%s %s%d in %lld: first %.1f, busy %.1f (%.1f tasks of %.2f), early %.1f", w == 0 ? "" : ";", w == 0 ? "host" : "w",
                      w == 0 ? 0 : w - 1, b.phases, b.late_us / (double) b.phases, b.busy_us / (double) b.phases,
                      (double) b.tasks / (double) b.phases, b.busy_us / (double) b.tasks, b.idle_us / (double) b.phases);
        by += l;
    }
    std::fprintf(stderr, "mantissa pool threads (us a phase; %lld parts done again):%s\n", rescued_.load(), by.c_str());
    std::fflush(stderr);
}

void ExpertPool::run_phase(int mode, int n_tasks) {
    const bool park = park_wait() && mode != 10;   // (a worker the system holds is not waited for there)
    if (park) wait_parked("before a phase");
    mode_ = mode;
    njobs_ = n_tasks;
    const int64_t t_pub = tail_trace() ? now_ns() : 0;
    const uint32_t e = begin_batch(n_tasks);
    if (host_works_) drain(-1, host_scratch_, e);
    wait_done(n_tasks);
    if (tail_trace()) tail_note(n_tasks, t_pub, now_ns());
    if (park) wait_parked("after a phase");
    hstate_.store(kIdle, std::memory_order_relaxed);
    hstate_ms_.store(now_ms(), std::memory_order_relaxed);
}

void ExpertPool::run_items(int n, void (*fn)(void* ctx, int i), void* ctx) {
    if (n <= 0) return;
    item_fn_ = fn;
    item_ctx_ = ctx;
    run_phase(9, n);
    mode_ = 0;
}

void ExpertPool::run_split(ExpertJob* jobs, int n) {
    if (n <= 0) return;
    if (n > kMaxSplit || n_ == 1) { run(jobs, n); return; }
    const auto t0 = std::chrono::steady_clock::now();
    jobs_ = jobs;
    const int threads = n_ + (host_works_ ? 1 : 0);
    // about three tasks per thread in each phase, so the tail is short
    parts_a_ = (std::max)(1, (3 * threads + n - 1) / n);
    parts_b_ = parts_a_;
    run_phase(1, n * parts_a_);
    for (int e = 0; e < n; ++e) act_quant_q8_1(split_[(size_t) e].ff, FF, split_[(size_t) e].a2);
    run_phase(2, n * parts_b_);
    mode_ = 0;
    ms_drain_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void ExpertPool::run_split_multi(ExpertJobMulti* jobs, int n) {
    if (n <= 0) return;
    if (n > kMaxSplitMulti) {   // one token at a time through the single-token path
        std::vector<ExpertJob> single;
        for (int e = 0; e < n; ++e)
            for (int t = 0; t < jobs[e].nt; ++t) {
                ExpertJob j;
                j.blob = jobs[e].blob;
                j.act = jobs[e].act[t];
                j.out = jobs[e].out[t];
                single.push_back(j);
            }
        for (size_t i = 0; i < single.size(); i += kMaxSplit)
            run_split(single.data() + i, (int) (std::min)((size_t) kMaxSplit, single.size() - i));
        return;
    }
    const auto t0 = std::chrono::steady_clock::now();
    mjobs_ = jobs;
    const int threads = n_ + (host_works_ ? 1 : 0);
    mtasks_ = kTasksPerThread * threads;
    mrows_ = (int64_t) n * FF;
    run_phase(3, mtasks_);
    const auto t1 = std::chrono::steady_clock::now();
    for (int e = 0; e < n; ++e)
        for (int t = 0; t < jobs[e].nt; ++t)
            act_quant_q8_1(split_multi_[(size_t) e].ff[t], FF, split_multi_[(size_t) e].a2[t]);
    const auto t2 = std::chrono::steady_clock::now();
    mrows_ = (int64_t) n * H;
    run_phase(4, mtasks_);
    const auto t3 = std::chrono::steady_clock::now();
    ms_multi_gu += std::chrono::duration<double, std::milli>(t1 - t0).count();
    ms_multi_q += std::chrono::duration<double, std::milli>(t2 - t1).count();
    ms_multi_down += std::chrono::duration<double, std::milli>(t3 - t2).count();
    multi_bytes += (int64_t) n * (int64_t) BLOB;
    mode_ = 0;
    ms_drain_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void ExpertPool::run_split_multi_native(const NativeFmt& f, ExpertJobMulti* jobs, int n) {
    if (n <= 0) return;
    const auto t0 = std::chrono::steady_clock::now();
    const int threads = n_ + (host_works_ ? 1 : 0);
    // more distinct experts than buffers: run them in batches
    for (int b0 = 0; b0 < n; b0 += kMaxSplitMulti) {
        const int nb = (std::min)(kMaxSplitMulti, n - b0);
        mjobs_ = jobs + b0;
        nfmt_ = &f;
        // one batch for the layer; the parts follow the two projections' shares of the bytes, and the batch's time is
        // shared out the same way (the steps overlap, so they are not timed apart)
        const double gu_share = (double) f.down_off / (double) f.bytes;
        constexpr int tpt = kFusedTasksPerThread;
        fused_n_ = nb;
        fused_tail_ = threads;
        fused_gu_parts_ = (std::min)((int) f.n_ff, (std::max)(1, (int) std::lround(tpt * threads * gu_share / nb)));
        fused_d_parts_ = (std::min)((int) f.n_embd,
                                    (std::max)(1, (int) std::lround(tpt * threads * (1.0 - gu_share) / nb)));
        for (int e = 0; e < nb; ++e) {
            fused_[(size_t) e].gu_left.store(fused_gu_parts_, std::memory_order_relaxed);
            fused_[(size_t) e].ready.store(0, std::memory_order_relaxed);
        }
        const auto a = std::chrono::steady_clock::now();
        const int tasks = nb * (fused_gu_parts_ + fused_d_parts_);
        const bool rescue = rescue_us() > 0 && tasks <= kMaxRescue && nb <= 12 && !((f.gu_type == 42 || f.d_type == 42) && q2_own_kernels());
        run_phase(rescue ? 10 : 8, tasks);   // (begin_batch's release publishes the counters above)
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count();
        ms_multi_gu += ms * gu_share;
        ms_multi_down += ms * (1.0 - gu_share);
    }
    multi_bytes += (int64_t) n * (int64_t) f.bytes;
    mode_ = 0;
    ms_drain_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void ExpertPool::run(ExpertJob* jobs, int n) {
    if (n <= 0) return;
    if (n_ == 1) {   // no workers: run inline, so a single-core machine still produces a token
        for (int i = 0; i < n; ++i) s2_expert_vnni_q(jobs[i].blob, *jobs[i].act, jobs[i].out, scratch_[0]);
        return;
    }
    // Wait for every worker to be parked BEFORE touching the batch, so the publish below is the only thing
    // that can move a worker into the drain loop.
    //
    // THE THREE PHASES ARE TIMED SEPARATELY.  They were one number, which cannot distinguish a pool that is
    // slow at the WORK from one that is slow at the SYNCHRONISATION - and those need opposite fixes.
    const auto t_a = std::chrono::steady_clock::now();
    wait_parked("before a batch");
    const auto t_b = std::chrono::steady_clock::now();
    jobs_ = jobs;
    njobs_ = n;
    mode_ = 0;
    const uint32_t e = begin_batch(n);   // done, then head (release), then the epoch: the batch is described first

    // ---- **THE HOST DRAINS TOO (R2.2), INSTEAD OF SPINNING ON `done_`.**
    //
    // The loop below used to be `while (done_ != n) strata_cpu_pause();`.  The host is pinned to core 0 - the core
    // `physical_cores(true)` deliberately keeps the five workers off - so for the whole drain that core was
    // idle while five cores did six cores' worth of work.  Measured before the change: 33.7 GB/s against
    // 5/6 x 44.14 = 36.8 for five workers and 44.14 for six.
    //
    // The host claims through the SAME `head_` counter, so this is not a second scheduler and nothing about
    // the ordering changes: `head_` is a single `fetch_add`, every job is the same size, and a thread that
    // arrives late simply claims nothing.  `done_` is still the completion signal and the host still waits for
    // it - what changed is only that the host arrives at that wait having done a share of the work.
    //
    // The host's `done_.fetch_add` is a release for the same reason a worker's is: `j.out` is read by the
    // device after `run()` returns, so the write must be published, not merely performed.
    if (host_works_) {
        for (;;) {
            const int ci = claim(e);
            if (ci < 0) break;
            hstate_.store(ci, std::memory_order_relaxed);
            hstate_ms_.store(now_ms(), std::memory_order_relaxed);
            const ExpertJob& j = jobs_[ci];
            s2_expert_vnni_q(j.blob, *j.act, j.out, host_scratch_);
            done_.fetch_add(1, std::memory_order_release);
        }
    }

    wait_done(n);
    // And park again, so the next `run` starts from a known state.  See the header for why `done` alone is
    // not enough.
    const auto t_c = std::chrono::steady_clock::now();
    wait_parked("after a batch");
    hstate_.store(kIdle, std::memory_order_relaxed);
    hstate_ms_.store(now_ms(), std::memory_order_relaxed);
    const auto t_d = std::chrono::steady_clock::now();

    ms_wait_park_ += std::chrono::duration<double, std::milli>(t_b - t_a).count();
    ms_drain_ += std::chrono::duration<double, std::milli>(t_c - t_b).count();
    ms_repark_ += std::chrono::duration<double, std::milli>(t_d - t_c).count();
}

}  // namespace strata::kernels::cpu
