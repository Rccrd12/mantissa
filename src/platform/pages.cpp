// src/platform/pages.cpp - see include/strata/platform/pages.hpp.
#include "strata/platform/pages.hpp"

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include <algorithm>
#include <thread>
#include <vector>
#endif

namespace strata::platform {

#if defined(_WIN32)
void* take_64k(size_t bytes) {
    // (looked up, not linked: it is in onecore.lib, and Windows before 1803 has not got it)
    using Alloc2 = PVOID(WINAPI*)(HANDLE, PVOID, SIZE_T, ULONG, ULONG, void*, ULONG);
    static const Alloc2 alloc2 = [] {
        const HMODULE m = GetModuleHandleW(L"kernelbase.dll");
        return m ? reinterpret_cast<Alloc2>(reinterpret_cast<void*>(GetProcAddress(m, "VirtualAlloc2"))) : nullptr;
    }();
    if (!alloc2 || bytes == 0) return nullptr;
    constexpr ULONG k64kPages = 0x20400000;   // MEM_64K_PAGES
    constexpr size_t kPage = 65536;
    const size_t n = (bytes + kPage - 1) / kPage;
    auto* p = static_cast<volatile unsigned char*>(
        alloc2(GetCurrentProcess(), nullptr, n * kPage, MEM_RESERVE | MEM_COMMIT | k64kPages, PAGE_READWRITE, nullptr, 0));
    if (!p) return nullptr;
    // the pages come at the first write
    const size_t nt = std::clamp<size_t>(std::thread::hardware_concurrency(), 1, 8);
    std::vector<std::thread> th;
    for (size_t t = 0; t < nt; ++t)
        th.emplace_back([=] { for (size_t i = n * t / nt; i < n * (t + 1) / nt; ++i) p[i * kPage] = 0; });
    for (std::thread& t : th) t.join();
    return const_cast<unsigned char*>(p);
}

void give_64k(void* p) {
    if (p) VirtualFree(p, 0, MEM_RELEASE);
}
#else
void* take_64k(size_t) { return nullptr; }
void give_64k(void*) {}
#endif

}  // namespace strata::platform
