// include/strata/moe/cpu_lane.hpp - the CPU lane: a routed expert that is not in the VRAM cache computed by the CPU from
// host memory (RAM reads at 50+ GB/s where PCIe 4.0 x8 moves ~13), while the GPU runs the cached ones.  mantissa-gemma4's
// first, now also mantissa-nemochonk's.
//
// The activations are quantized to int8 in blocks of 32 (a float scale and the block's float sum each), the weights
// read as the GGUF stores them: AVX2 integer dots for Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_NL and IQ4_XS
// (Gemma 4's experts in unsloth's quants) and Gyro's trellis types, and with G4_ROW4 the CPU expert lane's 4-row kernels for Q2_K, Q3_K, IQ1_S,
// IQ2_XXS, IQ2_XS, IQ2_S and IQ3_XXS; any other type through its dequantizer (slower).
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace strata::moe::cpu {

/// Whether this CPU runs the AVX2 kernels (AVX2, FMA, F16C); without them the lane is off.
bool available();

/// A hybrid CPU's fastest cores (Windows: those of the highest EfficiencyClass, a Core Ultra's P-cores); 0 where all
/// cores are alike or it can't be told.
int perf_cores();
/// The lane's threads when none are asked for: half the processors.  On a hybrid CPU each fast core and half the others that
/// share the L3 with it: the same half where a fast core counts as two processors, more where it is one (a Core Ultra 9
/// 285H's 6 + 8 / 2 = 10 instead of 8).
int lane_threads();

/// The PC's RAM in bytes, 0 when it can't be read.
uint64_t ram_bytes();
/// What of it other programs and this one could take now (the file cache included), 0 when it can't be read.
uint64_t free_ram_bytes();
/// What of it can still be promised to a program (Windows: RAM and page file, less what every program asked for), 0 when it
/// can't be read: past it allocations fail, everyone's.
uint64_t free_commit_bytes();
/// Whether this PC runs on a battery too: a laptop.
bool has_battery();

/// The whole pages of [p, p + n), a file's mapping already copied elsewhere, out of this process's memory: Windows counts
/// them as taken until then, and other programs find no RAM.  They stay in its file cache.  Elsewhere nothing to do.
void drop_mapped(const void* p, size_t n);

/// x quantized in blocks of 32: q[i], d[b] (x ~ d q), sum[b] (the block's sum of x, unquantized)
struct Q8 {
    std::vector<int8_t> q;
    std::vector<float> d, sum;
    std::vector<int> qsum;      // each 32-block's sum of q (Q4_0 / Q5_0's offset: once, not once a row)
    std::vector<int8_t> qk;     // (n a multiple of 256) the same with a scale a 256: dk[b], and each 32's int sum
    std::vector<float> dk;
    std::vector<int> bsum;
    std::vector<int16_t> b16;   // ... and each 16's (Q6_K)
    std::vector<uint8_t> q8k;   // (n a multiple of 256, with the 4-row kernels) ggml's block_q8_K of the same
    const float* x = nullptr;   // the floats themselves, for the types read through their dequantizer
    int n = 0;
    bool blocks = true;         // whether quantize() and quantize_range() fill q, d, sum and qsum: reads_blocks()
};
void quantize(const float* x, int n, Q8& out);
/// quantize() in parts, n a multiple of 256: quantize_prepare(n) sizes out once, then quantize_range(x, k0, k1) fills
/// the 256-blocks k0 .. k1 - 1 (all of them, from any threads, give quantize()'s bits)
void quantize_prepare(int n, Q8& out);
void quantize_range(const float* x, int k0, int k1, Q8& out);
/// quantize()'s 32-blocks b0 .. b1 - 1 of x into out, sized by the caller (its q, d and sum): the same bits
void quantize_blocks(const float* x, int b0, int b1, Q8& out);

/// strata::hadamard128, Gyro's rotation, the same bits: 4096 values in some 1.5 us instead of 13.
void rotate(float* x, const float* signs, int n);
/// x = relu(16 tanh(x / 16))^2, NemoChonk's activation, 8 values at a time (n a multiple of 8): within 3 ulp of the libm's.
void relu2_tanh16(float* x, int n);
/// out = act(gate) x up, an expert's hidden values: act SiLU or GELU (its tanh form), 8 values at a time.
void gate_up(const float* gate, const float* up, float* out, int n, bool silu);
/// to += w x, 8 values at a time.
void add_scaled(float* to, const float* x, float w, int n);
/// The first largest of v's n values, and in *prob (unless null) its share of their softmax.
int peak(const float* v, int n, float* prob = nullptr);
/// The k largest of v's n values into ids, the largest first (equal ones as they come).
void largest(const float* v, int n, int k, std::vector<int>& ids);
/// One turn of a wait on another thread or on the GPU.
void pause();
/// The same, for *word to stop being `was` (another thread writes it, or the GPU in the host's memory).  After
/// rest_waits(true) the core sleeps lightly until then, some 10 us at most, where the CPU has UMWAIT: the power it would
/// spin away is left to the other cores, and on a laptop to the GPU.  false: this CPU hasn't
void wait_turn(const volatile unsigned* word, unsigned was);
/// wait_turn() that rests whatever rest_waits() was told, for waits as long as a disk's.
void rest_turn(const volatile unsigned* word, unsigned was);
bool rest_waits(bool on);

/// Whether rows of `type` need the 32-blocks of Q8, not those of 256 alone (the i-quants, Q2_K to Q6_K).
bool reads_blocks(int type);
/// Whether rows of `type` are read by an integer kernel (the others go through dequant: still right, slower).
bool fast(int type);
// a type rows() computes at all (its AVX2 kernels or the dequantizer path): the CPU lane is off for the others
bool supported(int type);
/// out[r - r0] = W[r] . x, rows r0 .. r1 - 1 of W (rows of n values, row_bytes each, GGML type `type`).
/// False for a type with neither a kernel nor a dequantizer.
bool rows(int type, const uint8_t* W, size_t row_bytes, int r0, int r1, const Q8& x, float* out);
/// rows() for nx activations against the same rows: outs[t][r - r0] = W[r] . *xs[t], each the bits rows() gives it;
/// the codes and scales of a row unpacked once for all of them (Q4_0 to Q6_K, Q8_0, IQ4_NL, IQ4_XS, the i-quants and Gyro's
/// trellis types; the other types one activation after another).
bool rows_multi(int type, const uint8_t* W, size_t row_bytes, int r0, int r1, const Q8* const* xs, int nx,
                float* const* outs);
/// rows_multi's software prefetch: each row's bytes this far ahead asked for before the row is read (0: off)
void set_prefetch(int bytes);
int get_prefetch();
/// How the rows of Gyro's types read their codebook: 0 as suits the core (a gather; plain loads on an Intel E-core, whose
/// gathers are slow), 1 always by a gather, 2 always by loads.  The same bits, for the tests and the benches
void set_book_reads(int how);
/// A row as floats (the types rows() reads), for the test.
bool dequant_row(int type, const uint8_t* row, int n, float* out);
/// The scalar version, for the test.
bool rows_scalar(int type, const uint8_t* W, size_t row_bytes, int r0, int r1, const Q8& x, float* out);

/// Where a Pool's threads run (Windows; elsewhere nothing changes).  Free: where the system puts them; Fast: the same, never
/// on a slow core or at a low clock to save power; Pinned: a core each, the fastest first; Saving: the workers, not the
/// caller, at the clock that saves power (EcoQoS), on a laptop left to the GPU.
enum class Place { Free, Fast, Pinned, Saving };

/// A parallel for over [0, n): the workers and the caller take items from one counter; returns when all are done.
class Pool {
public:
    explicit Pool(int threads);
    ~Pool();
    int size() const { return (int) th_.size() + 1; }
    /// first: run by the caller once the workers have the batch, before it takes items itself (work of its own that
    /// they need not wait for, as the GPU's launches)
    void run(int n, const std::function<void(int)>& f, const std::function<void()>* first = nullptr);
    /// how long an idle worker spins for the next batch before it sleeps.  50 us covers a layer's next phase, 2 ms the
    /// next layer (~0.5 ms later) too
    void set_spin_us(int us) { spin_us_.store(us); }
    /// its workers and the calling thread, which must be the one that calls run()
    void place(Place p);

private:
    void work();
    int take(unsigned g, int n);
    std::vector<std::thread> th_;
    // (atomic: a worker late from the last batch may read them as the next is set; take() then gives it nothing)
    std::atomic<const std::function<void(int)>*> f_{nullptr};
    std::atomic<int> n_{0};
    std::atomic<uint64_t> next_{0};   // the batch (24 bits) | its item count (20) | the next item (20)
    std::atomic<int> done_{0};
    std::atomic<unsigned> gen_{0};
    std::atomic<int> sleeping_{0};
    std::atomic<int> spin_us_{50};
    std::atomic<bool> stop_{false};
};

}  // namespace strata::moe::cpu
