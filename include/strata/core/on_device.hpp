#pragma once
// Multi-GPU: make `device` current for a scope and restore the caller's device after it.  An object that owns CUDA
// streams, graphs and buffers on one device (a verify stage, the drafter) wraps its public calls in this, so the
// caller's thread may be on any device.  A negative device, or the device already current, does nothing.

#include <cuda_runtime.h>

#include <string>

namespace strata::core {

struct OnDevice {
    int previous = -1;
    explicit OnDevice(int device) {
        int cur = 0;
        if (device >= 0 && cudaGetDevice(&cur) == cudaSuccess && cur != device && cudaSetDevice(device) == cudaSuccess)
            previous = cur;
    }
    ~OnDevice() { if (previous >= 0) cudaSetDevice(previous); }
    OnDevice(const OnDevice&) = delete;
    OnDevice& operator=(const OnDevice&) = delete;
};

/// Before an engine part opens on another GPU: that it is visible, and its free memory (GiB).  Its context is created
/// here, spinning rather than sleeping on waits - the host waits for this GPU inside a token, and a sleeping thread's
/// wake-up costs ~0.3 ms per round trip on Windows - which is only possible before the context exists.
inline bool device_preflight(int device, double& free_gib, std::string& err) {
    const std::string name = "CUDA" + std::to_string(device);
    int count = 0;
    cudaError_t e = cudaGetDeviceCount(&count);
    if (e != cudaSuccess) { err = name + ": cudaGetDeviceCount: " + cudaGetErrorString(e); return false; }
    if (device < 1 || device >= count) { err = name + ": the CUDA device is not visible"; return false; }
    cudaInitDevice(device, cudaDeviceScheduleSpin | cudaDeviceMapHost, 0);
    cudaGetLastError();
    int previous = -1;
    if ((e = cudaGetDevice(&previous)) != cudaSuccess || (e = cudaSetDevice(device)) != cudaSuccess) {
        err = name + ": the device cannot be made current: " + cudaGetErrorString(e);
        return false;
    }
    size_t free_bytes = 0, total_bytes = 0;
    e = cudaMemGetInfo(&free_bytes, &total_bytes);
    cudaSetDevice(previous);
    if (e != cudaSuccess) { err = name + ": free memory: " + cudaGetErrorString(e); return false; }
    free_gib = (double) free_bytes / 1073741824.0;
    return true;
}

}  // namespace strata::core
