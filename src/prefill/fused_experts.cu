// src/prefill/fused_experts.cu - include/strata/prefill/fused_experts.hpp on Strata's kernels (third_party/strata_fused).
//
// This file is compiled, with Strata's two kernel files, as `strata=strata_v` (CMakeLists.txt, strata_fused): every
// name of Strata's copy lives in its own namespace, so its headers (some share a name with an older Mantissa header,
// e.g. moe_mmq.hpp) never meet Mantissa's.  Only mfused:: is seen from the rest of the engine.
#include "strata/prefill/fused_experts.hpp"   // (namespace mfused: no `strata` name in it)

#include "strata/prefill/moe_fused.hpp"       // third_party/strata_fused (namespace strata_v::prefill::fused)
#include "strata/prefill/moe_fused_iq.hpp"    // compiled for q4_lite: n_embd 2048, n_ff 512 (geometry_selected.hpp)

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace mfused {
namespace {
namespace F = ::strata::prefill::fused;       // (strata_v: see above)
static_assert(kEmbd == F::kMoeEmbd && kFF == F::kMoeFF && kMaxBatch == F::kMaxBatch, "the compiled expert shape");
static_assert(sizeof(Batch) == sizeof(F::Batch) && offsetof(Batch, blob) == offsetof(F::Batch, blob), "Batch as Strata's");
static_assert(sizeof(Geom) == sizeof(F::NativeGeom) && offsetof(Geom, up_off) == offsetof(F::NativeGeom, up_off) &&
              offsetof(Geom, down_off) == offsetof(F::NativeGeom, down_off) && offsetof(Geom, d_row) == offsetof(F::NativeGeom, d_row),
              "Geom as Strata's NativeGeom");

// MANTISSA_PF_FUSED: unset or 1 = the fused kernels for every layer they cover (Strata's own build without MMQ does
// the same: it sets STRATA_PF_FUSED=1 at start), 0 = MMQ everywhere.  Strata's rules read STRATA_PF_FUSED once, on
// their first call: it is put into the environment before that, unless the user named it.
bool wanted() {
    static const bool on = [] {
        const char* v = std::getenv("MANTISSA_PF_FUSED");
        if (v != nullptr && v[0] == '0') return false;
        const auto set = [](const char* name, const char* value) {
            if (std::getenv(name) != nullptr) return;
#if defined(_WIN32)
            _putenv_s(name, value);
#else
            setenv(name, value, 0);
#endif
        };
        set("STRATA_PF_FUSED", "1");
        // Gyro's trellis experts of four weights a step too, on every card they run on (Gyro-M-fast on an RTX 5070 Laptop:
        // prompts 29% faster than through MMQ); MANTISSA_PF_FUSED_TQ=0: MMQ
        const char* tq = std::getenv("MANTISSA_PF_FUSED_TQ");
        set("STRATA_PF_FUSED_TQ", tq != nullptr ? tq : "1");
        return true;
    }();
    return on;
}
}  // namespace

bool built() { return true; }

bool covers(int64_t n_embd, int64_t n_ff, int gu_type, int d_type) {
    if (n_embd != kEmbd || n_ff != kFF || !wanted()) return false;
    return F::native_supported(gu_type, d_type);
}

size_t act_bytes(int64_t rows, int64_t cols) { return F::act_bytes(rows, cols); }
size_t group_bytes(int64_t n, int n_expert) { return F::group_bytes(n, n_expert); }

void quantize_act(const float* x, int64_t rows, int64_t cols, void* xa, void* stream) {
    F::quantize_act_native(x, rows, cols, xa, stream);
}

void group(const int32_t* ids, int64_t n, int k, int n_expert, void* scratch, int32_t* slot, int32_t* src, void* stream) {
    F::group(ids, n, k, n_expert, scratch, slot, src, stream);
}

void rotate_down(const float* signs) { F::set_down_rotation(signs != nullptr, signs); }

void experts(const Batch& b, const Geom& g, int n_expert, int64_t n, const void* scratch, const void* xa,
             const int32_t* src, void* ha, float* dm, void* stream) {
    F::experts_native(reinterpret_cast<const F::Batch&>(b), reinterpret_cast<const F::NativeGeom&>(g), n_expert, n, scratch,
                      xa, src, ha, dm, stream);
}

}  // namespace mfused

// Strata's Blackwell FP4 prompt kernels (moe_fp4_tc.cu) are not part of this copy: the NVFP4 packs keep MMQ / FP16.
namespace strata::prefill::fp4_tc {
bool available() { return false; }
bool wanted() { return false; }
}  // namespace strata::prefill::fp4_tc
