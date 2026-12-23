// src/ik2/ik2_cpu.hpp - mantissa-ik2's CPU lane: a routed expert that is not in VRAM computed where it is, in host
// memory, while the GPU runs the experts it holds - instead of waiting for the expert's 18 MB over PCIe.
// NVFP4 and Q8_0 experts (AVX2 or AVX-512; the weights read as they are stored), a few worker threads sharing an
// expert's rows.  The arithmetic is ref/inkling2.py's in F32, or with NVFP4 rows on an activation rounded to 16 bits a
// 64-value block (lane_i16(): ~5e-5 from the F32 sums, where the device's FP16 activation is ~2e-4 from them).
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace ik2::cpu {

/// Whether this CPU (and OS) runs the AVX-512 kernels, or (with ik2_cpu_avx2.cpp built in) the AVX2 ones.
bool available();
/// Which kernels the lane uses: "avx512", "avx2" or "none".
const char* isa_name();
/// The scalar reference kernels, for tests that compare them with the vector ones.
void force_scalar_for_test(const uint8_t* W, int K, int r0, int r1, const float* x, float* out, bool q8);

/// 64 values of an activation rounded to 16 bits for nvfp4_rows_i16 (ik2_cpu_avx2.cpp): v = 256 hi + lo, in the order of
/// a weight block's nibbles; sum12: 12 x the sum of v over each of the rows' eight lanes; value = v x dx.
struct alignas(64) Act64 {
    int8_t hi[64], lo[64];
    int32_t sum12[8];
    float dx;
};

struct ExpertJob;

/// Whether run_experts takes the NVFP4 rows with the 16-bit activation: on every CPU with AVX2 (IK2_LANE_I16=0 keeps the
/// F32 rows).
bool lane_i16();

/// Worker threads taking tasks in order; wait(): until every task posted so far (and the ones they posted) is done.
class Pool {
public:
    explicit Pool(int n);
    ~Pool();
    void post(std::function<void()> f);
    void wait();
    int size() const { return (int) th_.size(); }
    /// A call's CPU experts at once: every job's gate and up rows, then each job's down rows, in chunks of rows the
    /// workers - and wait()'s caller - take from one counter (no task queue, no lock, nothing allocated).  The same
    /// rows' sums as post_expert's, to the bit - or, with lane_i16(), within ~5e-5 of them.  Returns at once; done when
    /// wait() returns.  At most kMaxJobs jobs.
    static constexpr int kMaxJobs = 64;
    void run_experts(ExpertJob* jobs, int n, int C, int F, float gcap, float ucap);

private:
    void batch_work(uint32_t gen);   // take and run the batch's chunks while they last (gen: the batch seen)
    std::vector<std::thread> th_;
    std::deque<std::function<void()>> q_;
    std::mutex m_;
    std::condition_variable cv_, done_;
    // (idle workers and wait() spin on these counters, not on the mutex: a dozen threads locking it in a loop made
    //  the lane slower with more threads - 18 GB/s with 5 workers, 5 GB/s with 13, on a Core Ultra 9 285H)
    std::atomic<int> queued_{0};    // tasks in q_
    std::atomic<int> pending_{0};   // tasks posted and not finished
    std::atomic<bool> stop_{false};
    // the batch (run_experts): its description, written before gen_ moves on
    ExpertJob* b_jobs_ = nullptr;
    int b_n_ = 0, b_C_ = 0, b_F_ = 0, b_per1_ = 0, b_per2_ = 0, b_rows1_ = 0, b_rows2_ = 0, b_total_ = 0;
    float b_gcap_ = 0, b_ucap_ = 0;
    std::vector<float> b_h_;                          // [kMaxJobs][F]: each job's activation
    std::vector<Act64> b_xq_, b_hq_;                  // lane_i16(): the jobs' x and h in 16 bits, [kMaxJobs][C or F / 64]
    const Act64* b_xq_of_[kMaxJobs] = {};             // a job's x in b_xq_ (jobs of the same x share it)
    std::atomic<uint32_t> gen_{0};                    // the batch's number (0: none yet)
    std::atomic<uint64_t> next_{0};                   // (gen << 32) | the next chunk
    std::atomic<int> done_chunks_{0};                 // chunks finished
    std::atomic<int> left1_[kMaxJobs] = {};           // a job's gate / up chunks not finished, + 1 until h is ready
    std::atomic<int> sleepers_{0};
};

/// out[r - r0] = W[r] . x for rows r0 .. r1 - 1 of an NVFP4 matrix (rows of K values, K % 64 == 0).
void nvfp4_rows(const uint8_t* W, int K, int r0, int r1, const float* x, float* out);
/// The same for a Q8_0 matrix (ggml's 34-byte blocks: an FP16 scale, then 32 int8 values; K % 32 == 0).
void q8_0_rows(const uint8_t* W, int K, int r0, int r1, const float* x, float* out);

/// One NVFP4 expert: gate, up [F][C] and down [C][F] blocks, x [C]; y [C] = down . h, h = gcap tanh(g / gcap)
/// sigmoid(g) ucap tanh(u / ucap), g = (gate . x) sg, u = (up . x) su - the raw sums of down (its scale is the
/// caller's).  The rows shared by the pool's threads; done when pool.wait() returns.  job must live until then.
struct ExpertJob {
    const uint8_t *gate = nullptr, *up = nullptr, *down = nullptr;
    const float* x = nullptr;
    float sg = 1.0f, su = 1.0f;
    bool q8 = false;   // the three matrices are Q8_0 instead of NVFP4
    float* y = nullptr;
    std::vector<float> gu, h;
    std::atomic<int> left{0};
};
void post_expert(Pool& pool, ExpertJob* job, int C, int F, float gcap, float ucap);

}  // namespace ik2::cpu
