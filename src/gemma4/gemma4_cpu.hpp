// src/gemma4/gemma4_cpu.hpp - mantissa-gemma4's CPU lane: a routed expert that is not in the VRAM cache computed by the
// CPU from host memory (RAM reads at 50+ GB/s where PCIe 4.0 x8 moves ~13), while the GPU runs the cached ones.
//
// The activations are quantized to int8 in blocks of 32 (a float scale and the block's float sum each), the weights
// read as the GGUF stores them: AVX2 integer dots for Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_NL and IQ4_XS
// (Gemma 4's experts in unsloth's quants), and with G4_ROW4 the CPU expert lane's 4-row kernels for Q2_K, Q3_K, IQ1_S,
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

namespace g4cpu {

/// Whether this CPU runs the AVX2 kernels (AVX2, FMA, F16C); without them the lane is off.
bool available();

/// A hybrid CPU's fastest cores (Windows: those of the highest EfficiencyClass, a Core Ultra's P-cores); 0 where all
/// cores are alike or it can't be told.
int perf_cores();

/// The PC's RAM in bytes, 0 when it can't be read.
uint64_t ram_bytes();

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
    std::vector<uint8_t> q8k;   // (n a multiple of 256, with the 4-row kernels) ggml's block_q8_K of the same
    const float* x = nullptr;   // the floats themselves, for the types read through their dequantizer
    int n = 0;
};
void quantize(const float* x, int n, Q8& out);
/// quantize() in parts, n a multiple of 256: quantize_prepare(n) sizes out once, then quantize_range(x, k0, k1) fills
/// the 256-blocks k0 .. k1 - 1 (all of them, from any threads, give quantize()'s bits)
void quantize_prepare(int n, Q8& out);
void quantize_range(const float* x, int k0, int k1, Q8& out);
/// quantize()'s 32-blocks b0 .. b1 - 1 of x into out, sized by the caller (its q, d and sum): the same bits
void quantize_blocks(const float* x, int b0, int b1, Q8& out);

/// Whether rows of `type` are read by an integer kernel (the others go through dequant: still right, slower).
bool fast(int type);
// a type rows() computes at all (its AVX2 kernels or the dequantizer path): the CPU lane is off for the others
bool supported(int type);
/// out[r - r0] = W[r] . x, rows r0 .. r1 - 1 of W (rows of n values, row_bytes each, GGML type `type`).
/// False for a type with neither a kernel nor a dequantizer.
bool rows(int type, const uint8_t* W, size_t row_bytes, int r0, int r1, const Q8& x, float* out);
/// rows() for nx activations against the same rows: outs[t][r - r0] = W[r] . *xs[t], each the bits rows() gives it;
/// the codes and scales of a row unpacked once for all of them (Q4_0, Q4_1, Q5_0, Q5_1, Q8_0 and Q4_K; the other
/// types one activation after another).
bool rows_multi(int type, const uint8_t* W, size_t row_bytes, int r0, int r1, const Q8* const* xs, int nx,
                float* const* outs);
/// rows_multi's software prefetch: each row's bytes this far ahead asked for before the row is read (0: off)
void set_prefetch(int bytes);
int get_prefetch();
/// A row as floats (the types rows() reads), for the test.
bool dequant_row(int type, const uint8_t* row, int n, float* out);
/// The scalar version, for the test.
bool rows_scalar(int type, const uint8_t* W, size_t row_bytes, int r0, int r1, const Q8& x, float* out);

/// Whether this CPU has WAITPKG (umonitor / umwait: a core waits for a write to a cache line in a light sleep and wakes
/// within a microsecond or so, where a spin keeps it at full power)
bool has_umwait();
/// Waits in umwait's light sleep while *addr is `seen`, at most about `us` microseconds (false: no WAITPKG, nothing
/// waited).  A write by another core or by the GPU over PCIe to the line ends the wait.
bool umwait_while(const volatile uint32_t* addr, uint32_t seen, int us);

/// A parallel for over [0, n): the workers and the caller take items from one counter; returns when all are done.
class Pool {
public:
    /// pin (Windows): each worker tied to one core, the fastest first - the cores with an L3, then the higher
    /// EfficiencyClass (a Core Ultra's P-cores, then its E-cores; its low-power E-cores, outside the L3, last) - so
    /// a phase does not wait on a worker the OS put on a slow core; pin_caller() ties the calling thread to the first.
    explicit Pool(int threads, bool pin = false);
    ~Pool();
    int size() const { return (int) th_.size() + 1; }
    /// first: run by the caller once the workers have the batch, before it takes items itself (work of its own that
    /// they need not wait for, as the GPU's launches)
    void run(int n, const std::function<void(int)>& f, const std::function<void()>* first = nullptr);
    void pin_caller() { pin_to(0); }
    /// how long an idle worker spins for the next batch before it sleeps: long enough for a layer's next phase, not
    /// for the next layer (~0.5 ms later) - on a laptop the spinning cores took the power the others ran on (3 ms:
    /// 31 -> 29 tok/s on a Core Ultra 9 285H)
    void set_spin_us(int us) { spin_us_.store(us); }
    /// with WAITPKG: an idle worker waits this long for the next batch in umwait's light sleep instead of the spin
    /// (0: the spin, as before), so the workers can wait out a layer's gap without the spin's power
    void set_wait_us(int us) { wait_us_.store(us); }
    const std::vector<int>& cores() const { return cores_; }

private:
    void work();
    void pin_to(int k);
    std::vector<int> cores_;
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
    std::atomic<int> wait_us_{0};
    std::atomic<bool> stop_{false};
};

}  // namespace g4cpu
