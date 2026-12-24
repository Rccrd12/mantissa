// include/strata/core/picks_trace.hpp - which experts every token picked, for bench/sim_qwen_cache.py (temporary).
//
// MANTISSA_PICKS_TRACE=FILE: records of int32 {tag, a, b, bytes} and their bytes.  Tags: 1 a prompt chunk's layer (a the
// layer, b its tokens; the ids, a byte each), 2 the experts in VRAM when the answer starts (a the slots, a byte an expert),
// 3 the decayed counts then (floats), 4 a window's layer (as 1), 5 a window's end (a the drafts kept, b its tokens),
// 6 a request (a its tokens, b those reused).
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace strata::core::picks {
inline std::FILE* file() {
    static std::FILE* f = [] {
        const char* p = std::getenv("MANTISSA_PICKS_TRACE");
        std::FILE* o = p != nullptr && p[0] != 0 ? std::fopen(p, "wb") : nullptr;
        if (o != nullptr) std::setvbuf(o, nullptr, _IOFBF, (size_t) 8 << 20);
        return o;
    }();
    return f;
}
inline void put(int32_t tag, int32_t a, int32_t b, const void* data, size_t bytes) {
    std::FILE* f = file();
    if (f == nullptr) return;
    const int32_t h[4] = {tag, a, b, (int32_t) bytes};
    std::fwrite(h, 4, 4, f);
    if (bytes > 0) std::fwrite(data, 1, bytes, f);
    if (tag == 5) std::fflush(f);
}
inline void ids(int32_t tag, int32_t layer, int32_t tokens, const int32_t* id, size_t n) {
    if (file() == nullptr) return;
    static thread_local std::vector<uint8_t> v;
    v.resize(n);
    for (size_t i = 0; i < n; ++i) v[i] = (uint8_t) id[i];
    put(tag, layer, tokens, v.data(), n);
}
}  // namespace strata::core::picks
