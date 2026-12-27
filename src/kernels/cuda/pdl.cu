// src/kernels/cuda/pdl.cu - see include/strata/kernels/pdl.hpp.
#include "strata/kernels/pdl.hpp"

#include "strata/platform/env_switch.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <unordered_map>

namespace strata::kernels::pdl {
namespace {

constexpr int kMaxDevices = 64;
std::atomic<signed char> g_state[kMaxDevices];   // 0 unknown, 1 on, 2 off (zero-initialized: static storage)
std::atomic<long long> g_launches{0};
std::atomic<bool> g_wanted{false};
std::atomic<bool> g_use{true};

bool decide(int dev) {
    cudaDeviceProp p{};
    if (cudaGetDeviceProperties(&p, dev) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    int rt = 0, drv = 0;
    cudaRuntimeGetVersion(&rt);
    cudaDriverGetVersion(&drv);
    // a programmatic edge inside stream capture (the decode window is a captured graph) needs 12.3 on both sides
    const bool cuda_ok = rt >= 12030 && drv >= 12030;
    const char* env = std::getenv("MANTISSA_PDL");
    bool on;
    if (env != nullptr && *env != '\0')
        on = strata::platform::env_switch_value(env) && p.major >= 9;   // =1: every card that has PDL; =0: none
    else
        on = g_wanted.load() && p.major >= 12;   // (the RTX 50, where it was measured)
    on = on && cuda_ok;
    if (on || (env != nullptr && *env != '\0'))
        std::fprintf(stderr, "mantissa: programmatic dependent launch %s on GPU %d (%s, sm_%d%d)%s\n", on ? "on" : "off",
                     dev, p.name, p.major, p.minor,
                     cuda_ok ? "" : " - needs CUDA runtime and driver 12.3 or newer");
    return on;
}

}  // namespace

void wanted() { g_wanted.store(true); }
void use(bool on) { g_use.store(on); }

bool enabled() {
    if (!g_use.load(std::memory_order_relaxed)) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    if (dev < 0 || dev >= kMaxDevices) return false;
    signed char s = g_state[dev].load(std::memory_order_acquire);
    if (s == 0) {
        s = decide(dev) ? 1 : 2;
        g_state[dev].store(s, std::memory_order_release);
    }
    return s == 1;
}

bool compiled_with_wait(const void* kernel) {
    static std::mutex m;
    static std::unordered_map<const void*, bool> seen;
    std::lock_guard<std::mutex> lock(m);
    const auto it = seen.find(kernel);
    if (it != seen.end()) return it->second;
    cudaFuncAttributes a{};
    bool ok = false;
    if (cudaFuncGetAttributes(&a, kernel) == cudaSuccess) ok = a.ptxVersion >= 90;
    else cudaGetLastError();
    seen.emplace(kernel, ok);
    return ok;
}

long long launches() { return g_launches.load(std::memory_order_relaxed); }
void count_launch() { g_launches.fetch_add(1, std::memory_order_relaxed); }

}  // namespace strata::kernels::pdl
