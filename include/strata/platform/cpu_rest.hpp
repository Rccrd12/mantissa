// include/strata/platform/cpu_rest.hpp - a wait that rests the core instead of spinning, where the CPU has UMWAIT (Intel
// since Alder Lake; its Atom line since Tremont).  On a laptop the CPU and the GPU share their power: eight workers that
// spin between two layers leave the GPU 50 W of the 70 it could draw.
//
// MANTISSA_CPU_REST, a sum: 1 the pool's workers between two batches, 2 the host waiting for the pool, 4 the host waiting
// for the GPU to reach a layer, 8 the lighter sleep (C0.1: a faster wake, less saved), 16 the host waiting for a window's or
// a draft's end.  0 or unset: they spin as before.
#pragma once

#include "strata/platform/cpu_relax.hpp"

#include <cstdint>
#include <cstdlib>

#if defined(STRATA_X86)
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#include <x86intrin.h>
#endif
#endif

inline int strata_rest_mask() {
    static const int mask = [] {
        const char* v = std::getenv("MANTISSA_CPU_REST");
        const int m = v ? std::atoi(v) : 0;
#if defined(STRATA_X86)
        unsigned c = 0;
#if defined(_MSC_VER)
        int r[4];
        __cpuidex(r, 0, 0);
        if (r[0] >= 7) { __cpuidex(r, 7, 0); c = (unsigned) r[2]; }
#else
        unsigned a = 0, b = 0, d = 0;
        if (!__get_cpuid_count(7, 0, &a, &b, &c, &d)) c = 0;
#endif
        return ((c >> 5) & 1u) != 0 ? m : 0;   // CPUID.(EAX=7,ECX=0):ECX.WAITPKG
#else
        return 0 * m;
#endif
    }();
    return mask;
}

#if defined(STRATA_X86) && !defined(_MSC_VER)
__attribute__((target("waitpkg")))
#endif
inline void strata_cpu_rest(const volatile void* word, uint32_t was) {
#if defined(STRATA_X86)
    // armed first, read again after: a write between the two is seen by one or the other
    _umonitor(const_cast<void*>(word));
    if (*(const volatile uint32_t*) word == was) (void) _umwait((strata_rest_mask() & 8) ? 1u : 0u, __rdtsc() + 30000);   // ~10 us at most
#else
    (void) word;
    (void) was;
    strata_cpu_pause();
#endif
}

/// One turn of a wait for *word (4 bytes) to stop being `was`: a pause, or a rest of up to some 10 us if `who` (a bit of
/// MANTISSA_CPU_REST) rests.  Returns the pauses it stands for, for the loops that look at the clock every 1024.
inline uint32_t strata_cpu_wait(const volatile void* word, uint32_t was, int who) {
    if ((strata_rest_mask() & who) == 0) {
        strata_cpu_pause();
        return 1;
    }
    strata_cpu_rest(word, was);
    return 128;
}

#if defined(STRATA_X86) && !defined(_MSC_VER)
__attribute__((target("waitpkg")))
#endif
inline void strata_cpu_nap(uint32_t ticks) {
#if defined(STRATA_X86)
    (void) _tpause((strata_rest_mask() & 8) ? 1u : 0u, __rdtsc() + ticks);
#else
    (void) ticks;
    strata_cpu_pause();
#endif
}

/// Waits until ready() with naps of some 3 us between two questions, if the host rests there (16); else returns at once.
template <class F>
inline void strata_rest_until(const F& ready) {
    if ((strata_rest_mask() & 16) == 0) return;
    while (!ready()) strata_cpu_nap(8000);
}
