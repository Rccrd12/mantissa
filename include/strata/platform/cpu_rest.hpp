// include/strata/platform/cpu_rest.hpp - a wait that rests the core instead of spinning, where the CPU can wait for a write
// to an address (UMWAIT: Intel since Alder Lake, its Atom line since Tremont).
//
// A laptop's CPU and GPU share their power: eight workers that spin between two layers left the GPU 50 W of the 60-70 it
// draws when they rest.  Qwen4 35B A3B's rounds took 6% less, prose and code alike (Gyro-M-fast with the MTP, Core Ultra 9
// 285H and RTX 5070 Laptop).  A core wakes within a microsecond of the write.  An engine it was measured on asks for it
// (strata_cpu_rest_wanted); MANTISSA_CPU_REST=0: they spin, =1: they rest in any engine.
#pragma once

#include "strata/platform/cpu_relax.hpp"

#include <cstdint>
#include <cstdlib>

#if defined(STRATA_X86)
#if defined(_MSC_VER)
#include <intrin.h>
#define STRATA_WAITPKG
#else
#include <cpuid.h>
#include <x86intrin.h>
#define STRATA_WAITPKG __attribute__((target("waitpkg")))
#endif
#else
#define STRATA_WAITPKG
#endif

/// Set by the engine's main, before its workers start.
inline bool& strata_cpu_rest_wanted() {
    static bool wanted = false;
    return wanted;
}

inline bool strata_cpu_rests() {
    static const bool on = [] {
        const char* v = std::getenv("MANTISSA_CPU_REST");
        if (v != nullptr && *v != '\0' ? *v == '0' : !strata_cpu_rest_wanted()) return false;
        unsigned c = 0;
#if defined(STRATA_X86) && defined(_MSC_VER)
        int r[4];
        __cpuidex(r, 0, 0);
        if (r[0] >= 7) { __cpuidex(r, 7, 0); c = (unsigned) r[2]; }
#elif defined(STRATA_X86) && !defined(_MSC_VER)
        unsigned a = 0, b = 0, d = 0;
        if (!__get_cpuid_count(7, 0, &a, &b, &c, &d)) c = 0;
#endif
        return ((c >> 5) & 1u) != 0;   // CPUID.(EAX=7,ECX=0):ECX.WAITPKG
    }();
    return on;
}

STRATA_WAITPKG inline void strata_cpu_rest(const volatile void* word, uint32_t was) {
#if defined(STRATA_X86)
    // armed first, read again after: a write between the two is seen by one or the other
    _umonitor(const_cast<void*>(word));
    if (*(const volatile uint32_t*) word == was) (void) _umwait(0, __rdtsc() + 30000);   // some 10 us at most
#else
    (void) word;
    (void) was;
#endif
}

STRATA_WAITPKG inline void strata_cpu_nap(uint32_t ticks) {
#if defined(STRATA_X86)
    (void) _tpause(0, __rdtsc() + ticks);
#else
    (void) ticks;
#endif
}

/// One turn of a wait for *word (4 bytes) to stop being `was`: a rest until it is written, some 10 us at most, or a pause.
/// Returns the pauses it stands for, for the loops that look at the clock every 1024.
inline uint32_t strata_cpu_wait(const volatile void* word, uint32_t was) {
    if (!strata_cpu_rests()) {
        strata_cpu_pause();
        return 1;
    }
    strata_cpu_rest(word, was);
    return 128;
}

/// Waits until ready() with naps of some 3 us between two questions, where the CPU can; else returns at once.
template <class F>
inline void strata_rest_until(const F& ready) {
    if (!strata_cpu_rests()) return;
    while (!ready()) strata_cpu_nap(8000);
}
