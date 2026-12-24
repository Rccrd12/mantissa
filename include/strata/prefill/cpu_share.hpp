// include/strata/prefill/cpu_share.hpp - a short prompt's missing experts, shared between the CPU and the GPU.
//
// A chunk under STREAM_ALL_MIN copies every expert it picked that is not in VRAM to the GPU, while the CPU lane that
// computes them in decode does nothing.  In a chunk of a few hundred tokens most of those experts have a handful of
// rows each: the copy costs the same as for a hundred, the CPU's time follows the rows.  So the lane takes the ones with
// the fewest rows, up to the point where both sides should end together, and the GPU the others.
//
// The idea is Strata's (STRATA_PREFILL_CPU_SHARE, https://github.com/niko1221/strata, MIT), which hands the CPU a share
// of the experts it corrects by measuring; here the two sides' times are predicted for each layer from what they
// measured, by the experts' rows.  No CUDA in this header: the plan and the helper thread are tested on any system.
#pragma once

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace strata::prefill::cpu_share {

/// The lane's work for an expert of `rows` rows, in units of one row alone.  It reads the weights once for up to `lane`
/// rows (cpu::MAXT); eight rows then take about twice the time of one (IQ3_S, IQ3_XXS, IQ2_S and Q4_K on AVX2: 1.6-2.2).
inline double units(int rows, int lane = 8) {
    if (rows <= 0) return 0.0;
    const int jobs = (rows + lane - 1) / lane;
    return (double) jobs + (double) (rows - jobs) / 7.0;
}

/// An expert of the layer that is not in VRAM.  `ram`: the CPU can read it where it is.
struct Missing { int32_t expert = 0; int32_t rows = 0; bool ram = true; };

/// What a layer's experts are expected to take, in ms: one missing expert on the GPU, one unit on the CPU.
struct Rates { double gpu = 0.0, cpu = 0.0; };

struct Limits {
    int rows_each = 64;         ///< an expert with more rows stays on the GPU
    int64_t rows_layer = 4096;  ///< the rows the lane may return in a layer
    double start_ms = 0.15;     ///< waking the lane, the activations, the rows back
};

/// The experts the CPU takes, fewest rows first: one more as long as the lane, with it, ends no later than the GPU
/// without it.  Fewer than `least` are not worth waking the lane for.
inline std::vector<int32_t> pick(std::vector<Missing> m, const Rates& r, const Limits& lim, size_t least = 2) {
    std::vector<int32_t> out;
    if (r.gpu <= 0.0 || r.cpu <= 0.0) return out;
    double gpu = r.gpu * (double) m.size(), cpu = lim.start_ms;
    int64_t rows = 0;
    std::sort(m.begin(), m.end(), [](const Missing& a, const Missing& b) {
        return a.rows != b.rows ? a.rows < b.rows : a.expert < b.expert;
    });
    for (const Missing& x : m) {
        if (x.rows > lim.rows_each || rows + x.rows > lim.rows_layer) break;
        if (!x.ram || x.rows <= 0) continue;
        const double c = cpu + r.cpu * units(x.rows);
        if (c > gpu - r.gpu) break;
        cpu = c;
        gpu -= r.gpu;
        rows += x.rows;
        out.push_back(x.expert);
    }
    if (out.size() < least) out.clear();
    return out;
}

/// The two sides' speeds, from the layers already read: ms a MB, the CPU's by the experts' formats (`fmt`).
class Meter {
public:
    void gpu(double ms, int64_t experts, double mb) {
        if (ms > 0.0 && experts > 0 && mb > 0.0) gpu_.add(ms / ((double) experts * mb));
    }
    void cpu(int fmt, double ms, double unit_sum, double mb) {
        if (ms > 0.0 && unit_sum > 0.0 && mb > 0.0) cpu_[fmt].add(ms / (unit_sum * mb));
    }
    /// For a layer of formats `fmt` with experts of `mb` MB.  A format not measured yet: the slowest one that was.
    Rates rates(int fmt, double mb) const {
        double c = kCpuFirst;
        if (const auto it = cpu_.find(fmt); it != cpu_.end()) {
            c = it->second.v;
        } else if (!cpu_.empty()) {
            c = 0.0;
            for (const auto& [k, a] : cpu_) c = std::max(c, a.v);
        }
        return {(gpu_.n > 0 ? gpu_.v : kGpuFirst) * mb, c * mb};
    }
    static constexpr double kGpuFirst = 0.055;   ///< ms a MB before a measurement: a copy at 22 GB/s and the products
    static constexpr double kCpuFirst = 0.050;   ///< ms a MB: a lane that reads weights at 20 GB/s

private:
    struct Mean {   // the mean of the first four, then a moving one
        double v = 0.0;
        int n = 0;
        void add(double x) {
            n = std::min(n + 1, 4);
            v += (x - v) / (double) n;
        }
    };
    Mean gpu_;
    std::map<int, Mean> cpu_;
};

/// One job at a time on a thread of its own, so the CPU lane works while the caller queues the GPU's part.
class Helper {
public:
    Helper() = default;
    Helper(const Helper&) = delete;
    Helper& operator=(const Helper&) = delete;
    ~Helper() {
        if (!thread_.joinable()) return;
        wait();
        {
            std::lock_guard<std::mutex> g(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        thread_.join();
    }
    void start(std::function<void()> job) {
        wait();
        if (!thread_.joinable()) thread_ = std::thread([this] { loop(); });
        {
            std::lock_guard<std::mutex> g(mu_);
            job_ = std::move(job);
            busy_ = true;
        }
        cv_.notify_all();
    }
    /// Until the job has ended; its time in ms, or -1 when there was none (or it threw: `error()`).
    double wait() {
        std::unique_lock<std::mutex> l(mu_);
        done_.wait(l, [this] { return !busy_; });
        return std::exchange(ms_, -1.0);
    }
    const std::string& error() const { return error_; }

private:
    void loop() {
        std::unique_lock<std::mutex> l(mu_);
        for (;;) {
            cv_.wait(l, [this] { return busy_ || stop_; });
            if (!busy_) return;
            std::function<void()> job = std::move(job_);
            l.unlock();
            const auto t0 = std::chrono::steady_clock::now();
            std::string err;
            try {
                job();
            } catch (const std::exception& e) {
                err = e.what()[0] ? e.what() : "unknown";
            }
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            l.lock();
            error_ = err;
            ms_ = err.empty() ? ms : -1.0;
            busy_ = false;
            done_.notify_all();
        }
    }
    std::mutex mu_;
    std::condition_variable cv_, done_;
    std::function<void()> job_;
    std::string error_;
    double ms_ = -1.0;
    bool busy_ = false, stop_ = false;
    std::thread thread_;
};

}  // namespace strata::prefill::cpu_share
