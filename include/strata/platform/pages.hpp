// include/strata/platform/pages.hpp - host memory in 64 KB pages, for buffers the GPU copies from.
//
// A buffer of many gigabytes in 4 KB pages scattered over the RAM is slower to copy to the GPU than one in larger pages:
// the GPU translates every page's address, and its translation cache covers less memory the smaller they are.  Windows gives
// a normal account no 2 MB pages (they need the "lock pages in memory" right), but 64 KB ones it does, as a hint
// (VirtualAlloc2 with MEM_64K_PAGES, Windows 10 and later): where the RAM is too scattered it gives 4 KB ones.
#pragma once

#include <cstddef>

namespace strata::platform {

/// `bytes` of memory in 64 KB pages where the system can, every page already in RAM.  nullptr: not on this system.
void* take_64k(size_t bytes);
/// Gives it back.
void give_64k(void* p);

}  // namespace strata::platform
