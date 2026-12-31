// include/strata/moe/lent_ram.hpp - RAM a program keeps something in and lets the system have back whenever another one wants it
// (nemochonk's expert_store.inc: the experts a text has stopped picking).  Host code only: tests/moe/lent_ram_test.cpp runs it.
//
// The system counts lent pages as free and takes them without writing them to the disk: they hold what is in a file already.
// Whoever wants the bytes takes the pages back first, and learns whether they are still there.  Lent pages can't be read.
#pragma once

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#endif

#include <cstddef>
#include <cstdint>

namespace strata::moe {

class LentRam {
public:
    static constexpr size_t PAGE = 4096, PAST = 64;   // (PAST: the bytes a reader may load past the end of what comes before)

    // the whole pages of [p, p + n) that nobody reading its neighbours touches
    struct Pages { uint8_t* p; size_t n; };
    static Pages pages(void* p, size_t n) {
        const uintptr_t a = ((uintptr_t) p + PAST + PAGE - 1) / PAGE * PAGE, b = ((uintptr_t) p + n) / PAGE * PAGE;
        return {(uint8_t*) a, b > a ? (size_t) (b - a) : 0};
    }
    // whether the system takes pages so (Windows 8.1 on)
    static bool can() {
#if defined(_WIN32)
        return calls().offer && calls().reclaim;
#else
        return false;
#endif
    }
    // n bytes of its own pages, nullptr: none
    static uint8_t* take(size_t n) {
#if defined(_WIN32)
        return (uint8_t*) VirtualAlloc(nullptr, n, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
#else
        void* p = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        return p == MAP_FAILED ? nullptr : (uint8_t*) p;
#endif
    }
    static void give(uint8_t* p, size_t n) {
#if defined(_WIN32)
        (void) n;
        VirtualFree(p, 0, MEM_RELEASE);
#else
        munmap(p, n);
#endif
    }
    // the pages of [p, p + n), part of what take() gave, to the system; false: they stay
    static bool lend(uint8_t* p, size_t n) {
        const Pages in = pages(p, n);
        if (in.n == 0) return false;
#if defined(_WIN32)
        return calls().offer && calls().offer(in.p, in.n, 4) == ERROR_SUCCESS;   // (4: VmOfferPriorityNormal, the last ones it takes)
#else
        return mprotect(in.p, in.n, PROT_NONE) == 0;   // (it doesn't take them, but whoever reads them finds out)
#endif
    }
    // the same pages back, all of what lend() was given: true, their bytes too; false, the pages alone
    static bool back(uint8_t* p, size_t n) {
        const Pages in = pages(p, n);
        if (in.n == 0) return true;
#if defined(_WIN32)
        return calls().reclaim(in.p, in.n) == ERROR_SUCCESS;
#else
        return mprotect(in.p, in.n, PROT_READ | PROT_WRITE) == 0;
#endif
    }
    // what this thread reads of files goes first when the system wants RAM, ahead of what is lent
    static void reads_go_first() {
#if defined(_WIN32)
        using Fn = BOOL(WINAPI*)(HANDLE, int, void*, DWORD);
        static const Fn fn = (Fn) (void*) GetProcAddress(GetModuleHandleA("kernel32.dll"), "SetThreadInformation");
        ULONG low = 1;   // (ThreadMemoryPriority: MEMORY_PRIORITY_VERY_LOW)
        if (fn) fn(GetCurrentThread(), 0, &low, sizeof low);
#endif
    }

private:
#if defined(_WIN32)
    struct Calls {
        DWORD(WINAPI* offer)(void*, SIZE_T, int) = nullptr;
        DWORD(WINAPI* reclaim)(const void*, SIZE_T) = nullptr;
    };
    static const Calls& calls() {
        static const Calls c = [] {
            Calls k;
            const HMODULE dll = GetModuleHandleA("kernel32.dll");
            k.offer = (decltype(k.offer)) (void*) GetProcAddress(dll, "OfferVirtualMemory");
            k.reclaim = (decltype(k.reclaim)) (void*) GetProcAddress(dll, "ReclaimVirtualMemory");
            return k;
        }();
        return c;
    }
#endif
};

}  // namespace strata::moe
