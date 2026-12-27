// (a trial, to come out: the CPU lane's rows as they were, for the arms `oldrows` of tools/gemma4/ab_requests.py)
#define moe moe_old
// src/moe/cpu_lane.cpp - see include/strata/moe/cpu_lane.hpp.  Built with AVX2, FMA and F16C (CMake sets them on this file only;
// main checks available() before using the lane).
#include "strata/moe/cpu_lane.hpp"

#include <chrono>

#include "strata/artifact/dequant.hpp"
#include "../kernels/cpu/tq_rows.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <system_error>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#endif
// the CPU expert lane's 4-row kernels (src/kernels/cpu/lane_row4_avx2.cpp, the Qwen4 engine's, bit for bit ggml's
// AVX2 vec_dot against Q8_K): the types this file has no kernel of its own for - Q2_K, Q3_K and the i-quants IQ1_S,
// IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS.  CMake compiles that file into mantissa-gemma4 and sets G4_ROW4 on x86-64.
#if defined(G4_ROW4) && defined(__AVX2__)
#include "../kernels/cpu/lane_row4_x86.hpp"
#define G4_HAVE_ROW4 1
namespace row4 = strata::kernels::cpu::row4x86;
#endif
// the Qwen4 engine's multi-token rows (src/kernels/cpu/iq_avx2.cpp: a 256-value block decoded once for every token of a
// pass, AVX-VNNI where the CPU has it, each token's sum ggml's AVX2 dot to the bit) for the i-quants and Q5_K, which
// this file reads one token at a time or not at all (IQ3_S, IQ1_M).  CMake compiles that file into mantissa-gemma4 and
// sets G4_IQ256 on x86-64.
#if defined(G4_IQ256) && defined(__AVX2__)
#include "strata/kernels/cpu/iq_avx2.hpp"
#define G4_HAVE_IQ256 1
#endif
#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__x86_64__)
#include <cpuid.h>
#include <x86intrin.h>
#endif
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace strata::moe::cpu {
extern std::atomic<int> g_prefetch;

uint64_t ram_bytes() {
#if defined(_WIN32)
    MEMORYSTATUSEX m{};
    m.dwLength = sizeof(m);
    return GlobalMemoryStatusEx(&m) ? (uint64_t) m.ullTotalPhys : 0;
#else
    const long pages = sysconf(_SC_PHYS_PAGES), page = sysconf(_SC_PAGE_SIZE);
    return pages > 0 && page > 0 ? (uint64_t) pages * (uint64_t) page : 0;
#endif
}

uint64_t free_ram_bytes() {
#if defined(_WIN32)
    MEMORYSTATUSEX m{};
    m.dwLength = sizeof(m);
    return GlobalMemoryStatusEx(&m) ? (uint64_t) m.ullAvailPhys : 0;
#else
    std::ifstream f("/proc/meminfo");
    std::string k, unit;
    for (uint64_t v; f >> k >> v >> unit;)
        if (k == "MemAvailable:") return v << 10;
    return 0;
#endif
}

uint64_t free_commit_bytes() {
#if defined(_WIN32)
    MEMORYSTATUSEX m{};
    m.dwLength = sizeof(m);
    return GlobalMemoryStatusEx(&m) ? (uint64_t) m.ullAvailPageFile : 0;
#else
    return free_ram_bytes();
#endif
}

bool has_battery() {
#if defined(_WIN32)
    SYSTEM_POWER_STATUS p{};
    return GetSystemPowerStatus(&p) && p.BatteryFlag != 255 && !(p.BatteryFlag & 128);   // (255: unknown; 128: none)
#else
    std::error_code ec;
    for (const auto& d : std::filesystem::directory_iterator("/sys/class/power_supply", ec)) {
        std::string type;
        std::ifstream(d.path() / "type") >> type;
        if (type == "Battery" && !std::filesystem::exists(d.path() / "scope", ec)) return true;   // (scope: a mouse's or a phone's)
    }
    return false;
#endif
}

void drop_mapped(const void* p, size_t n) {
#if defined(_WIN32)
    const uintptr_t pg = 4096, a = ((uintptr_t) p + pg - 1) / pg * pg, b = ((uintptr_t) p + n) / pg * pg;
    if (b > a) (void) VirtualUnlock((LPVOID) a, (SIZE_T) (b - a));   // (pages not locked: out of the working set, and an error)
#else
    (void) p;
    (void) n;
#endif
}

bool available() {
#if !defined(__AVX2__)
    return false;
#else
#ifdef _MSC_VER
    int r[4];
    __cpuidex(r, 1, 0);
    const bool fma = (r[2] >> 12) & 1, f16c = (r[2] >> 29) & 1, osx = (r[2] >> 27) & 1;
    __cpuidex(r, 7, 0);
    const bool avx2 = (r[1] >> 5) & 1;
    return fma && f16c && osx && avx2;
#else
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
#endif
}

void pause() {
#if defined(__AVX2__)
    _mm_pause();
#endif
}
namespace {
std::atomic<bool> g_rest{false};
#if defined(__AVX2__)
bool has_waitpkg() {
#if defined(_MSC_VER)
    int r[4];
    __cpuidex(r, 0, 0);
    if (r[0] < 7) return false;
    __cpuidex(r, 7, 0);
    return (r[2] >> 5) & 1;
#else
    unsigned a = 0, b = 0, c = 0, d = 0;
    return __get_cpuid_count(7, 0, &a, &b, &c, &d) && ((c >> 5) & 1u);
#endif
}
#if !defined(_MSC_VER)
__attribute__((target("waitpkg")))
#endif
void rest(const volatile unsigned* word, unsigned was) {
    _umonitor(const_cast<unsigned*>(word));
    if (*word == was) (void) _umwait(0, __rdtsc() + 30000);
}
#endif
}  // namespace
bool rest_waits(bool on) {
#if defined(__AVX2__)
    g_rest.store(on && has_waitpkg());
#else
    (void) on;
#endif
    return g_rest.load();
}
void wait_turn(const volatile unsigned* word, unsigned was) {
#if defined(__AVX2__)
    if (g_rest.load(std::memory_order_relaxed)) return rest(word, was);
#endif
    (void) word;
    (void) was;
    pause();
}
void rest_turn(const volatile unsigned* word, unsigned was) {
#if defined(__AVX2__)
    static const bool can = has_waitpkg();
    if (can) return rest(word, was);
#endif
    (void) word;
    (void) was;
    pause();
}
#if defined(__AVX2__)
// e^v, v in -87 .. 88 (Cephes' expf)
static inline __m256 exp8(__m256 v) {
    const __m256 k = _mm256_round_ps(_mm256_mul_ps(v, _mm256_set1_ps(1.44269504088896341f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256 f = _mm256_fnmadd_ps(k, _mm256_set1_ps(-2.12194440e-4f), _mm256_fnmadd_ps(k, _mm256_set1_ps(0.693359375f), v));
    __m256 e = _mm256_fmadd_ps(_mm256_set1_ps(1.9875691500e-4f), f, _mm256_set1_ps(1.3981999507e-3f));
    e = _mm256_fmadd_ps(e, f, _mm256_set1_ps(8.3334519073e-3f));
    e = _mm256_fmadd_ps(e, f, _mm256_set1_ps(4.1665795894e-2f));
    e = _mm256_fmadd_ps(e, f, _mm256_set1_ps(1.6666665459e-1f));
    e = _mm256_fmadd_ps(e, f, _mm256_set1_ps(5.0000001201e-1f));
    e = _mm256_fmadd_ps(_mm256_mul_ps(e, f), f, _mm256_add_ps(f, _mm256_set1_ps(1.0f)));
    return _mm256_mul_ps(e, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(k), _mm256_set1_epi32(127)), 23)));
}
#endif
void relu2_tanh16(float* x, int n) {
    int i = 0;
#if defined(__AVX2__)
    // tanh as Cephes' tanhf: a polynomial below 0.625, 1 - 2 / (exp(2 y) + 1) above it; past 9 it is 1
    const __m256 one = _mm256_set1_ps(1.0f), two = _mm256_set1_ps(2.0f);
    for (; i + 8 <= n; i += 8) {
        const __m256 y = _mm256_min_ps(_mm256_mul_ps(_mm256_max_ps(_mm256_loadu_ps(x + i), _mm256_setzero_ps()), _mm256_set1_ps(1.0f / 16.0f)),
                                       _mm256_set1_ps(9.0f));
        const __m256 z = _mm256_mul_ps(y, y);
        __m256 p = _mm256_fmadd_ps(_mm256_set1_ps(-5.70498872745e-3f), z, _mm256_set1_ps(2.06390887954e-2f));
        p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(-5.37397155531e-2f));
        p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(1.33314422036e-1f));
        p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(-3.33332819422e-1f));
        __m256 t = _mm256_fmadd_ps(_mm256_mul_ps(p, z), y, y);
        const __m256 big = _mm256_cmp_ps(y, _mm256_set1_ps(0.625f), _CMP_GE_OQ);
        if (_mm256_movemask_ps(big)) {
            const __m256 e = exp8(_mm256_mul_ps(y, two));
            t = _mm256_blendv_ps(t, _mm256_sub_ps(one, _mm256_div_ps(two, _mm256_add_ps(e, one))), big);
        }
        t = _mm256_mul_ps(t, _mm256_set1_ps(16.0f));
        _mm256_storeu_ps(x + i, _mm256_mul_ps(t, t));
    }
#endif
    for (; i < n; ++i) {
        const float c = std::max(16.0f * std::tanh(x[i] * (1.0f / 16.0f)), 0.0f);
        x[i] = c * c;
    }
}
int peak(const float* v, int n, float* prob) {
    float m = -INFINITY;
    int i = 0;
#if defined(__AVX2__)
    __m256 a = _mm256_set1_ps(m), b = a;
    for (; i + 16 <= n; i += 16) {
        a = _mm256_max_ps(a, _mm256_loadu_ps(v + i));
        b = _mm256_max_ps(b, _mm256_loadu_ps(v + i + 8));
    }
    float r[8];
    _mm256_storeu_ps(r, _mm256_max_ps(a, b));
    m = *std::max_element(r, r + 8);
#endif
    for (; i < n; ++i) m = std::max(m, v[i]);
    int at = 0;
    while (at < n - 1 && v[at] != m) ++at;
    if (prob == nullptr) return at;
    double z = 0;
    i = 0;
#if defined(__AVX2__)
    const __m256 top = _mm256_set1_ps(m), least = _mm256_set1_ps(-30.0f);   // (e^-30 of the largest: nothing, 262,144 times over)
    for (int stop; i + 8 <= n; ) {
        __m256 sum = _mm256_setzero_ps();
        for (stop = std::min(n - 7, i + 4096); i < stop; i += 8) {
            const __m256 x = _mm256_sub_ps(_mm256_loadu_ps(v + i), top), in = _mm256_cmp_ps(x, least, _CMP_GT_OQ);
            if (_mm256_movemask_ps(in)) sum = _mm256_add_ps(sum, _mm256_and_ps(exp8(_mm256_max_ps(x, least)), in));
        }
        _mm256_storeu_ps(r, sum);
        for (float x : r) z += x;
    }
#endif
    for (; i < n; ++i) z += std::exp((double) v[i] - m);
    *prob = (float) (1.0 / z);
    return at;
}
void largest(const float* v, int n, int k, std::vector<int>& ids) {
    k = std::min(k, n);
    const auto before = [&](int a, int b) { return v[a] > v[b] || (v[a] == v[b] && a < b); };
    const size_t full = (size_t) k * 8;
    ids.clear();
    if (k <= 0) return;
    ids.reserve(full + 8);
    float least = -INFINITY;   // (once k are in hand, nothing below the k-th of them can be one)
    const auto cut = [&] {
        std::nth_element(ids.begin(), ids.begin() + (k - 1), ids.end(), before);
        ids.resize(k);
        least = v[ids[k - 1]];
    };
    int i = 0;
#if defined(__AVX2__)
    for (; i + 8 <= n; i += 8) {
        unsigned in = (unsigned) _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(v + i), _mm256_set1_ps(least), _CMP_GE_OQ));
        for (int j = i; in; ++j, in >>= 1)
            if (in & 1) ids.push_back(j);
        if (ids.size() >= full) cut();
    }
#endif
    for (; i < n; ++i) {
        if (v[i] >= least) ids.push_back(i);
        if (ids.size() >= full) cut();
    }
    if ((int) ids.size() > k) cut();
    std::sort(ids.begin(), ids.end(), before);
}
#if defined(__AVX2__)
// 32 floats times id, rounded as lrintf does, into 32 int8 (|v id| <= 127)
static inline __m256i round32(const float* v, __m256 id) {
    const auto r = [&](int k) { return _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(v + k), id)); };
    const __m256i q = _mm256_packs_epi16(_mm256_packs_epi32(r(0), r(8)), _mm256_packs_epi32(r(16), r(24)));
    return _mm256_permutevar8x32_epi32(q, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
}
static inline float largest_abs(const float* v, int n) {   // (n a multiple of 32)
    const __m256 abs = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    __m256 m[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    for (int i = 0; i < n; i += 32)
        for (int k = 0; k < 4; ++k) m[k] = _mm256_max_ps(m[k], _mm256_and_ps(_mm256_loadu_ps(v + i + 8 * k), abs));
    alignas(32) float a[8];
    _mm256_store_ps(a, _mm256_max_ps(_mm256_max_ps(m[0], m[1]), _mm256_max_ps(m[2], m[3])));
    return *std::max_element(a, a + 8);
}
static inline __m256i sums16(__m256i q) {   // (the sum of each two of 32 int8)
    return _mm256_maddubs_epi16(_mm256_set1_epi8(1), q);
}
#else
static inline float largest_abs(const float* v, int n) {
    float m = 0.0f;
    for (int i = 0; i < n; ++i) m = std::max(m, std::fabs(v[i]));
    return m;
}
#endif
void quantize_blocks(const float* x, int b0, int b1, Q8& o) {
    for (int b = b0; b < b1; ++b) {
        const float* v = x + b * 32;
        float s = 0.0f;
        for (int i = 0; i < 32; ++i) s += v[i];
        const float amax = largest_abs(v, 32), d = amax / 127.0f, id = d > 0.0f ? 1.0f / d : 0.0f;
        int8_t* to = o.q.data() + (size_t) b * 32;
        int qs = 0;
#if defined(__AVX2__)
        const __m256i q = round32(v, _mm256_set1_ps(id)), w = _mm256_madd_epi16(sums16(q), _mm256_set1_epi16(1));
        _mm256_storeu_si256((__m256i*) to, q);
        const __m128i h = _mm_add_epi32(_mm256_castsi256_si128(w), _mm256_extracti128_si256(w, 1));
        const __m128i l = _mm_add_epi32(h, _mm_shuffle_epi32(h, 0x4e));
        qs = _mm_cvtsi128_si32(_mm_add_epi32(l, _mm_shuffle_epi32(l, 0xb1)));
#else
        for (int i = 0; i < 32; ++i) qs += to[i] = (int8_t) std::lrintf(v[i] * id);
#endif
        o.qsum[b] = qs;
        o.d[b] = d;
        o.sum[b] = s;
    }
}
// the K types' view: one scale a 256 (llama.cpp's Q8_K), and each 32's sum of the int8 values; for the 4-row and the
// multi-token kernels ggml's block_q8_K: float d, int8 qs[256], int16 bsums[16] (each 16's sum)
static void quantize_k(const float* x, int b, Q8& o) {
    const float* v = x + b * 256;
    const float d = largest_abs(v, 256) / 127.0f, id = d > 0.0f ? 1.0f / d : 0.0f;
    int8_t* to = o.qk.data() + (size_t) b * 256;
    alignas(16) int16_t s16[16];
#if defined(__AVX2__)
    const __m256 by = _mm256_set1_ps(id);
    for (int j = 0; j < 4; ++j) {
        const __m256i q0 = round32(v + 64 * j, by), q1 = round32(v + 64 * j + 32, by);
        _mm256_storeu_si256((__m256i*) (to + 64 * j), q0);
        _mm256_storeu_si256((__m256i*) (to + 64 * j + 32), q1);
        // (4 sums a lane of each, then the lanes in order)
        const __m256i one = _mm256_set1_epi16(1);
        __m256i w = _mm256_packs_epi32(_mm256_madd_epi16(sums16(q0), one), _mm256_madd_epi16(sums16(q1), one));
        w = _mm256_permute4x64_epi64(w, 0xd8);
        _mm_storel_epi64((__m128i*) (s16 + 4 * j), _mm_hadd_epi16(_mm_hadd_epi16(_mm256_castsi256_si128(w), _mm256_extracti128_si256(w, 1)), _mm_setzero_si128()));
    }
#else
    for (int j = 0; j < 16; ++j) {
        s16[j] = 0;
        for (int i = 0; i < 16; ++i) s16[j] = (int16_t) (s16[j] + (to[j * 16 + i] = (int8_t) std::lrintf(v[j * 16 + i] * id)));
    }
#endif
    for (int j = 0; j < 8; ++j) o.bsum[(size_t) b * 8 + j] = s16[2 * j] + s16[2 * j + 1];
    o.dk[b] = d;
#if defined(G4_HAVE_ROW4)
    uint8_t* blk = o.q8k.data() + (size_t) b * row4::kQ8K;
    std::memcpy(blk, &d, 4);
    std::memcpy(blk + 4, to, 256);
    std::memcpy(blk + 260, s16, 32);
#endif
}
void quantize_prepare(int n, Q8& o) {
    const int nb = n / 32, nk = n / 256;
    o.n = n;
    o.q.resize((size_t) n);
    o.d.resize(nb);
    o.sum.resize(nb);
    o.qsum.resize(nb);
    o.qk.resize(nk ? (size_t) n : 0);
    o.dk.resize(nk);
    o.bsum.resize((size_t) nk * 8);
#if defined(G4_HAVE_ROW4)
    o.q8k.resize((size_t) nk * row4::kQ8K);
#endif
}
void quantize_range(const float* x, int k0, int k1, Q8& o) {
    o.x = x;
    if (o.blocks) quantize_blocks(x, k0 * 8, k1 * 8, o);
    for (int b = k0; b < k1; ++b) quantize_k(x, b, o);
}
void quantize(const float* x, int n, Q8& o) {
    quantize_prepare(n, o);
    o.x = x;
    if (o.blocks) quantize_blocks(x, 0, n / 32, o);
    for (int b = 0; b < n / 256; ++b) quantize_k(x, b, o);
}

// a type the 4-row kernels take (nullptr: none, or not built in)
#if defined(G4_HAVE_ROW4)
static row4::Kernel row4_kernel(int type) {
    switch (type) {
    case 10: case 11: case 16: case 17: case 18: case 19: case 22: return row4::kernel(type, true);
    default: return nullptr;
    }
}
#endif

// a type the multi-token rows take: Q5_K and the i-quants of 256-value blocks (Q4_K and IQ4_XS keep this file's own,
// measured on the laptop)
static bool iq256_take(int type) {
#if defined(G4_HAVE_IQ256)
    switch (type) {
    case 13: case 16: case 17: case 18: case 21: case 22: case 29: return true;
    default: return false;
    }
#else
    (void) type;
    return false;
#endif
}
#if defined(G4_HAVE_IQ256)
static bool iq256_rows_q8(int type, const uint8_t* W, size_t row_bytes, int r0, int r1, const Q8* const* xs, int nx,
                          float* const* outs) {
    if (!iq256_take(type) || nx <= 0 || nx > 16) return false;
    const void* act[16];
    float* o[16];
    for (int t = 0; t < nx; ++t) {
        if (xs[t]->n % 256 != 0 || xs[t]->q8k.empty()) return false;
        act[t] = xs[t]->q8k.data();
        o[t] = outs[t] - r0;   // (iq256_rows writes out[t][r], r from r0)
    }
    strata::kernels::cpu::iq256_rows(type, W, row_bytes, xs[0]->n, act, nx, o, r0, r1);
    return true;
}
#endif

bool reads_blocks(int type) {
#if defined(G4_HAVE_ROW4)
    if (row4_kernel(type) != nullptr) return false;
#endif
    return !iq256_take(type);
}

bool fast(int type) {
#if defined(G4_HAVE_IQ256)
    if (iq256_take(type)) return true;
#endif
#if defined(__AVX2__)
    if (type == 2 || type == 3 || type == 6 || type == 7 || type == 8 || type == 12 || type == 13 || type == 14 ||
        type == 20 || type == 23 || type == 39 || strata::kernels::cpu::tq::kbits(type) != 0)
        return true;
#if defined(G4_HAVE_ROW4)
    return row4_kernel(type) != nullptr;
#else
    return false;
#endif
#else
    (void) type;
    return false;
#endif
}

// ---- the dequantizer path (any type strata can dequantize), and the scalar reference
// MXFP4 (ggml's block_mxfp4, type 39): its E2M1 values doubled, as ggml's kvalues_mxfp4, and its E8M0 scale halved
// to match (ggml_e8m0_to_fp32_half)
static const int8_t kvalues_mxfp4[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
static inline float mxfp4_half_scale(uint8_t e) {
    const uint32_t bits = e < 2 ? 0x00200000u << e : (uint32_t) (e - 1) << 23;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

static int block_of(int type, int& bytes) {
    int e = 0;
    switch (type) {
    case 0: e = 1; bytes = 4; break;
    case 1: case 30: e = 1; bytes = 2; break;
    case 2: e = 32; bytes = 18; break;
    case 3: e = 32; bytes = 20; break;
    case 6: e = 32; bytes = 22; break;
    case 7: e = 32; bytes = 24; break;
    case 8: e = 32; bytes = 34; break;
    case 20: e = 32; bytes = 18; break;
    case 11: e = 256; bytes = 110; break;
    case 12: e = 256; bytes = 144; break;
    case 13: e = 256; bytes = 176; break;
    case 14: e = 256; bytes = 210; break;
    case 23: e = 256; bytes = 136; break;
    case 39: e = 32; bytes = 17; break;
    case 144: case 145: case 146: case 147: case 148: case 149: case 150: case 151:
        e = strata::kernels::cpu::tq::kBlock;
        bytes = (int) strata::kernels::cpu::tq::block_bytes(type);
        break;
    default: return 0;
    }
    return e;
}

// (the 4-row kernels' types without a dequantizer here - Q2_K, the i-quants - leave the lane off as before: on the
// RTX 5060 runner's Xeon E5-2686 v4 the lane made those files slower, UD-Q2_K_XL 86 -> 50 tok/s and UD-Q3_K_XL 43 ->
// 24 with MTP, their small experts cheaper to copy than to compute there; with the lane on for the other types,
// those kernels still compute Q3_K)
bool supported(int type) {   // (a dequantizer here, or a fast kernel: Q2_K and the i-quants have only the latter)
    int bytes = 0;
    return block_of(type, bytes) != 0 || fast(type);
}

static bool dequant_block(int type, const uint8_t* p, float* out, int e) {
    using namespace strata;
    switch (type) {
    case 0: dequantize_f32(p, out, e); return true;
    case 1: dequantize_f16(p, out, e); return true;
    case 30: dequantize_bf16(p, out, e); return true;
    case 2: dequantize_q4_0(p, out); return true;
    case 6: dequantize_q5_0(p, out); return true;
    case 8: dequantize_q8_0(p, out); return true;
    case 20: dequantize_iq4_nl(p, out); return true;
    case 11: dequantize_q3_K(p, out); return true;
    case 12: dequantize_q4_K(p, out); return true;
    case 13: dequantize_q5_K(p, out); return true;
    case 14: dequantize_q6_K(p, out); return true;
    case 23: dequantize_iq4_xs(p, out); return true;
    case 39: {   // MXFP4: an E8M0 scale, then 32 E2M1 codes (ggml's block_mxfp4: the low nibbles first)
        const float d = mxfp4_half_scale(p[0]);
        for (int j = 0; j < 16; ++j) {
            out[j] = d * (float) kvalues_mxfp4[p[1 + j] & 0x0F];
            out[j + 16] = d * (float) kvalues_mxfp4[p[1 + j] >> 4];
        }
        return true;
    }
    case 144: case 145: case 146: case 147: case 148: case 149: case 150: case 151: {   // Gyro's trellis types
        int8_t w[kernels::cpu::tq::kBlock];
        kernels::cpu::tq::decode_block(type, p, w);
        const float d = fp16_to_fp32(read_u16(p)) * kernels::cpu::tq::kScale;
        for (int j = 0; j < kernels::cpu::tq::kBlock; ++j) out[j] = d * (float) w[j];
        return true;
    }
    case 3:
    case 7: {
        const float d = fp16_to_fp32(read_u16(p)), m = fp16_to_fp32(read_u16(p + 2));
        uint32_t qh = 0;
        if (type == 7) std::memcpy(&qh, p + 4, 4);
        const uint8_t* qs = p + (type == 3 ? 4 : 8);
        for (int j = 0; j < 16; ++j) {
            int a = qs[j] & 0xF, c = qs[j] >> 4;
            if (type == 7) { a |= ((qh >> j) & 1) << 4; c |= ((qh >> (j + 16)) & 1) << 4; }
            out[j] = d * a + m;
            out[j + 16] = d * c + m;
        }
        return true;
    }
    default: return false;
    }
}

bool dequant_row(int type, const uint8_t* row, int n, float* out) {
    int bb = 0;
    const int be = block_of(type, bb);
    if (be == 0) return false;
    if (be == 1) return dequant_block(type, row, out, n);
    for (int b = 0; b < n / be; ++b) dequant_block(type, row + (size_t) b * bb, out + (size_t) b * be, be);
    return true;
}

bool rows_scalar(int type, const uint8_t* W, size_t row_bytes, int r0, int r1, const Q8& x, float* out) {
    int bb = 0;
    const int be = block_of(type, bb);
    if (be == 0) return false;
    const int n = x.n;
    std::vector<float> w((size_t) std::max(be, 256));
    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = W + (size_t) r * row_bytes;
        double s = 0.0;
        if (be == 1) {
            std::vector<float> all((size_t) n);
            dequant_block(type, row, all.data(), n);
            for (int i = 0; i < n; ++i) s += (double) all[i] * x.x[i];
        } else {
            for (int b = 0; b < n / be; ++b) {
                dequant_block(type, row + (size_t) b * bb, w.data(), be);
                for (int i = 0; i < be; ++i) s += (double) w[i] * x.x[(size_t) b * be + i];
            }
        }
        out[r - r0] = (float) s;
    }
    return true;
}

#if defined(__AVX2__)
static inline float hsum(__m256 v) {
    __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    a = _mm_add_ps(a, _mm_movehl_ps(a, a));
    a = _mm_add_ss(a, _mm_movehdup_ps(a));
    return _mm_cvtss_f32(a);
}
static inline float h2f(const uint8_t* p) {
    uint16_t u;
    std::memcpy(&u, p, 2);
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(u)));
}
// 16 bytes of nibbles: the low nibbles (elements 0..15) then the high ones (16..31)
static inline __m256i nibbles32(const uint8_t* p) {
    const __m128i t = _mm_loadu_si128((const __m128i*) p);
    const __m256i b = _mm256_set_m128i(_mm_srli_epi16(t, 4), t);
    return _mm256_and_si256(b, _mm256_set1_epi8(0x0F));
}
// 32 bits to 32 bytes, 0xFF where the bit is set (bit j -> byte j)
static inline __m256i bits32(const uint8_t* p) {
    uint32_t x32;
    std::memcpy(&x32, p, 4);
    const __m256i shuf = _mm256_set_epi64x(0x0303030303030303LL, 0x0202020202020202LL, 0x0101010101010101LL, 0);
    __m256i b = _mm256_shuffle_epi8(_mm256_set1_epi32((int) x32), shuf);
    b = _mm256_or_si256(b, _mm256_set1_epi64x(0x7fbfdfeff7fbfdfeLL));
    return _mm256_cmpeq_epi8(b, _mm256_set1_epi64x(-1));
}
// sum over 32 of unsigned codes (0..127) times signed int8, as 8 int32 lanes
static inline __m256i dot_u8s8(__m256i u, __m256i s) {
    return _mm256_madd_epi16(_mm256_maddubs_epi16(u, s), _mm256_set1_epi16(1));
}

// one row of a 32-element-block type: sum_b dot(codes_b, q_b) * d_b * d8_b + offset terms
template <int TYPE>
static float row32(const uint8_t* row, const Q8& x) {
    constexpr int BB = TYPE == 2 ? 18 : TYPE == 3 ? 20 : TYPE == 6 ? 22 : TYPE == 7 ? 24 : 34;
    const int nb = x.n / 32;
    __m256 acc = _mm256_setzero_ps();
    float off = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* p = row + (size_t) b * BB;
        const __m256i q8 = _mm256_loadu_si256((const __m256i*) (x.q.data() + (size_t) b * 32));
        const float d8 = x.d[b];
        float d;
        __m256i dot;
        if (TYPE == 8) {   // signed weights: |w| . sign(q8, w)
            d = h2f(p);
            const __m256i w = _mm256_loadu_si256((const __m256i*) (p + 2));
            dot = dot_u8s8(_mm256_sign_epi8(w, w), _mm256_sign_epi8(q8, w));
        } else {
            d = h2f(p);
            __m256i c;
            if (TYPE == 2 || TYPE == 3) c = nibbles32(p + (TYPE == 2 ? 2 : 4));
            else {
                c = nibbles32(p + (TYPE == 6 ? 6 : 8));
                c = _mm256_or_si256(c, _mm256_and_si256(bits32(p + (TYPE == 6 ? 2 : 4)), _mm256_set1_epi8(0x10)));
            }
            dot = dot_u8s8(c, q8);
            // the codes' offset: Q4_0 -8, Q5_0 -16 (times the quantized block's sum, as the integer part sees it); Q4_1 /
            // Q5_1 + m times the block's sum
            if (TYPE == 2 || TYPE == 6) {
                off -= (TYPE == 2 ? 8.0f : 16.0f) * d * d8 * (float) x.qsum[b];
            } else {
                off += h2f(p + 2) * x.sum[b];
            }
        }
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d * d8), _mm256_cvtepi32_ps(dot), acc);
    }
    return hsum(acc) + off;
}

// Q4_K: 256-element super-blocks of 8 sub-blocks of 32, each d * sc_j * code - dmin * m_j; x in Q8_K (one scale a
// super-block), so a super-block's 8 sub-block dots, times their 6-bit scales, add up as integers: row_q4km below
// Q5_K: Q4_K's layout with a fifth bit a code (qh[32]: element l of the 64-element chunk c takes bit 2c, element
// 32 + l bit 2c + 1), codes 0..31
static float row_q5k(const uint8_t* row, const Q8& x) {
    const int nsb = x.n / 256;
    __m256 acc = _mm256_setzero_ps();
    float off = 0.0f;
    const __m256i m4 = _mm256_set1_epi8(0x0F), b5 = _mm256_set1_epi8(0x10);
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* p = row + (size_t) sb * 176;
        const float d = h2f(p), dmin = h2f(p + 2);
        const uint8_t* scales = p + 4;
        const __m256i qh = _mm256_loadu_si256((const __m256i*) (p + 16));
        const uint8_t* qs = p + 48;
        const int8_t* q8 = x.qk.data() + (size_t) sb * 256;
        uint8_t sc[8], mn[8];
        for (int j = 0; j < 8; ++j) strata::get_scale_min_k4(j, scales, sc[j], mn[j]);
        __m256i ai = _mm256_setzero_si256();
        for (int c = 0; c < 4; ++c) {
            const __m256i v = _mm256_loadu_si256((const __m256i*) (qs + 32 * c));
            const __m256i bl = _mm256_set1_epi8((char) (1 << (2 * c))), bh = _mm256_set1_epi8((char) (2 << (2 * c)));
            const __m256i hl = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, bl), bl), b5);
            const __m256i hh = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, bh), bh), b5);
            const __m256i lo = _mm256_or_si256(_mm256_and_si256(v, m4), hl);
            const __m256i hi = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(v, 4), m4), hh);
            const __m256i pl = _mm256_maddubs_epi16(lo, _mm256_loadu_si256((const __m256i*) (q8 + 64 * c)));
            const __m256i ph = _mm256_maddubs_epi16(hi, _mm256_loadu_si256((const __m256i*) (q8 + 64 * c + 32)));
            ai = _mm256_add_epi32(ai, _mm256_madd_epi16(pl, _mm256_set1_epi16(sc[2 * c])));
            ai = _mm256_add_epi32(ai, _mm256_madd_epi16(ph, _mm256_set1_epi16(sc[2 * c + 1])));
        }
        const float dk = x.dk[sb];
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d * dk), _mm256_cvtepi32_ps(ai), acc);
        int ms = 0;
        for (int j = 0; j < 8; ++j) ms += mn[j] * x.bsum[(size_t) sb * 8 + j];
        off -= dmin * dk * (float) ms;
    }
    return hsum(acc) + off;
}

// Q6_K: 210-byte super-blocks, ql[128] qh[64] scales[16] (int8, one a 16) d; each 128-element half four 32-element
// parts: low nibbles of ql[0..31] / ql[32..63], then their high nibbles, the two top bits from qh[0..31] at shifts
// 0, 2, 4, 6; codes 0..63 less 32 (the 32 taken off as 32 * the int8 values, through the same scale)
static float row_q6k(const uint8_t* row, const Q8& x) {
    const int nsb = x.n / 256;
    __m256 acc = _mm256_setzero_ps();
    const __m256i m4 = _mm256_set1_epi8(0x0F), m3 = _mm256_set1_epi8(0x03), m30 = _mm256_set1_epi8(0x30),
                  m0c = _mm256_set1_epi8(0x0C), k32 = _mm256_set1_epi8(32);
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* p = row + (size_t) sb * 210;
        const int8_t* sc = (const int8_t*) (p + 192);
        const float d = h2f(p + 208);
        const int8_t* q8 = x.qk.data() + (size_t) sb * 256;
        __m256i ai = _mm256_setzero_si256();
        for (int h = 0; h < 2; ++h) {
            const uint8_t* ql = p + 64 * h;
            const __m256i qh = _mm256_loadu_si256((const __m256i*) (p + 128 + 32 * h));
            const __m256i l0 = _mm256_loadu_si256((const __m256i*) ql), l1 = _mm256_loadu_si256((const __m256i*) (ql + 32));
            __m256i c[4];
            c[0] = _mm256_or_si256(_mm256_and_si256(l0, m4), _mm256_slli_epi16(_mm256_and_si256(qh, m3), 4));
            c[1] = _mm256_or_si256(_mm256_and_si256(l1, m4), _mm256_slli_epi16(_mm256_and_si256(qh, m0c), 2));
            c[2] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l0, 4), m4), _mm256_and_si256(qh, m30));
            c[3] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l1, 4), m4),
                                   _mm256_and_si256(_mm256_srli_epi16(qh, 2), m30));
            for (int k = 0; k < 4; ++k) {
                const __m256i q = _mm256_loadu_si256((const __m256i*) (q8 + 128 * h + 32 * k));
                const __m256i pr = _mm256_sub_epi16(_mm256_maddubs_epi16(c[k], q), _mm256_maddubs_epi16(k32, q));
                const __m256i s = _mm256_set_m128i(_mm_set1_epi16(sc[8 * h + 2 * k + 1]), _mm_set1_epi16(sc[8 * h + 2 * k]));
                ai = _mm256_add_epi32(ai, _mm256_madd_epi16(pr, s));
            }
        }
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d * x.dk[sb]), _mm256_cvtepi32_ps(ai), acc);
    }
    return hsum(acc);
}

// IQ4_NL (18-byte blocks of 32: d, then nibbles as Q4_0's) and IQ4_XS (136-byte super-blocks of 256: d, scales_h,
// scales_l[4], 8 x 16 bytes of nibbles, each 32's scale 6 bits less 32): the nibbles index the IQ4_NL codebook
static inline __m256i iq4_vals(const uint8_t* p) {
    const __m256i tab = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) strata::kvalues_iq4nl));
    return _mm256_shuffle_epi8(tab, nibbles32(p));
}
static inline __m256i dot_s8s8(__m256i w, __m256i q) {
    return dot_u8s8(_mm256_sign_epi8(w, w), _mm256_sign_epi8(q, w));
}
static float row_iq4nl(const uint8_t* row, const Q8& x) {
    const int nb = x.n / 32;
    __m256 acc = _mm256_setzero_ps();
    for (int b = 0; b < nb; ++b) {
        const uint8_t* p = row + (size_t) b * 18;
        const __m256i q8 = _mm256_loadu_si256((const __m256i*) (x.q.data() + (size_t) b * 32));
        const __m256i dot = dot_s8s8(iq4_vals(p + 2), q8);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(h2f(p) * x.d[b]), _mm256_cvtepi32_ps(dot), acc);
    }
    return hsum(acc);
}
static float row_mxfp4(const uint8_t* row, const Q8& x) {
    const int nb = x.n / 32;
    const __m256i tab = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) kvalues_mxfp4));
    __m256 acc = _mm256_setzero_ps();
    for (int b = 0; b < nb; ++b) {
        const uint8_t* p = row + (size_t) b * 17;
        const __m256i q8 = _mm256_loadu_si256((const __m256i*) (x.q.data() + (size_t) b * 32));
        const __m256i dot = dot_s8s8(_mm256_shuffle_epi8(tab, nibbles32(p + 1)), q8);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(mxfp4_half_scale(p[0]) * x.d[b]), _mm256_cvtepi32_ps(dot), acc);
    }
    return hsum(acc);
}
// MXFP4 four rows at a time, the activation's block loaded once for them: the codes offset by +12 to be unsigned
// (0 .. 24), their dot an unsigned-by-signed one (AVX-VNNI's dpbusd where the CPU has it, else maddubs + madd), and
// 12 x the block's sum of q taken off once a row
static float g_e8m0_half[256];
static const bool g_e8m0_init = [] {
    for (int e = 0; e < 256; ++e) g_e8m0_half[e] = mxfp4_half_scale((uint8_t) e);
    return true;
}();
static const int8_t kvalues_mxfp4_u[16] = {12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0};
#if defined(_MSC_VER) || (defined(__clang__) && __clang_major__ >= 12) || \
    (!defined(__clang__) && defined(__GNUC__) && __GNUC__ >= 11)
#define G4_MXFP4_VNNI 1
#if defined(__GNUC__) || defined(__clang__)
#define G4_VNNI_ATTR __attribute__((target("avx2,fma,f16c,avxvnni")))
#else
#define G4_VNNI_ATTR
#endif
#endif
// (written out twice by the macro: once plain AVX2, once in a function of AVX-VNNI's instruction set - GCC / Clang: a
// target attribute; MSVC: /arch:AVX2 compiles the intrinsic - run only where the CPU has it)
#define G4_MXFP4_ROWS(NAME, ATTR, DOT)                                                                                  \
    template <int NR>                                                                                                  \
    ATTR static void NAME##_n(const uint8_t* const* w, const Q8& x, float* out) {                                      \
        const int nb = x.n / 32;                                                                                       \
        const __m256i tab = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) kvalues_mxfp4_u));            \
        const __m256i ones = _mm256_set1_epi16(1);                                                                     \
        (void) ones;                                                                                                   \
        __m256 acc[NR];                                                                                                \
        float off[NR];                                                                                                 \
        for (int j = 0; j < NR; ++j) { acc[j] = _mm256_setzero_ps(); off[j] = 0.0f; }                                  \
        for (int b = 0; b < nb; ++b) {                                                                                 \
            const __m256i q8 = _mm256_loadu_si256((const __m256i*) (x.q.data() + (size_t) b * 32));                    \
            const float dx = x.d[b], o12 = 12.0f * (float) x.qsum[b];                                                  \
            for (int j = 0; j < NR; ++j) {                                                                             \
                const uint8_t* p = w[j] + (size_t) b * 17;                                                             \
                const __m128i t = _mm_loadu_si128((const __m128i*) (p + 1));                                           \
                const __m256i nib = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(t, 4), t), _mm256_set1_epi8(0x0F)); \
                const __m256i u = _mm256_shuffle_epi8(tab, nib);                                                       \
                const __m256i dot = DOT;                                                                               \
                const float d = g_e8m0_half[p[0]] * dx;                                                                \
                acc[j] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(dot), acc[j]);                          \
                off[j] += d * o12;                                                                                     \
            }                                                                                                          \
        }                                                                                                              \
        for (int j = 0; j < NR; ++j) {                                                                                 \
            const __m128 h = _mm_add_ps(_mm256_castps256_ps128(acc[j]), _mm256_extractf128_ps(acc[j], 1));             \
            const __m128 h2 = _mm_add_ps(h, _mm_movehl_ps(h, h));                                                      \
            out[j] = _mm_cvtss_f32(_mm_add_ss(h2, _mm_shuffle_ps(h2, h2, 1))) - off[j];                                \
        }                                                                                                              \
    }                                                                                                                  \
    ATTR static void NAME(const uint8_t* W, size_t rb, int r0, int r1, const Q8& x, float* out) {                      \
        int r = r0;                                                                                                    \
        for (; r + 4 <= r1; r += 4) {                                                                                  \
            const uint8_t* w[4] = {W + (size_t) r * rb, W + (size_t) (r + 1) * rb, W + (size_t) (r + 2) * rb,          \
                                   W + (size_t) (r + 3) * rb};                                                         \
            NAME##_n<4>(w, x, out + (r - r0));                                                                         \
        }                                                                                                              \
        for (; r < r1; ++r) {                                                                                          \
            const uint8_t* w[1] = {W + (size_t) r * rb};                                                               \
            NAME##_n<1>(w, x, out + (r - r0));                                                                         \
        }                                                                                                              \
    }
G4_MXFP4_ROWS(mxfp4_rows_avx2, , _mm256_madd_epi16(_mm256_maddubs_epi16(u, q8), ones))
#if defined(G4_MXFP4_VNNI)
G4_MXFP4_ROWS(mxfp4_rows_vnni, G4_VNNI_ATTR, _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), u, q8))
#endif
static bool avxvnni_cpu() {
#if defined(G4_MXFP4_VNNI)
    if (const char* v = std::getenv("MANTISSA_NO_AVXVNNI_MXFP4"); v && std::atoi(v) != 0) return false;
#ifdef _MSC_VER
    int r[4];
    __cpuidex(r, 7, 1);
    return (r[0] >> 4) & 1;
#else
    unsigned a = 0, b = 0, c = 0, d = 0;
    if (!__get_cpuid_count(7, 1, &a, &b, &c, &d)) return false;
    return (a >> 4) & 1;
#endif
#else
    return false;
#endif
}
static void mxfp4_rows(const uint8_t* W, size_t rb, int r0, int r1, const Q8& x, float* out) {
#if defined(G4_MXFP4_VNNI)
    static const bool vnni = avxvnni_cpu();
    if (vnni) { mxfp4_rows_vnni(W, rb, r0, r1, x, out); return; }
#endif
    mxfp4_rows_avx2(W, rb, r0, r1, x, out);
}
static float row_iq4xs(const uint8_t* row, const Q8& x) {
    const int nsb = x.n / 256;
    __m256 acc = _mm256_setzero_ps();
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* p = row + (size_t) sb * 136;
        const float d = h2f(p);
        uint16_t sh;
        std::memcpy(&sh, p + 2, 2);
        for (int ib = 0; ib < 8; ++ib) {
            const int ls = ((p[4 + ib / 2] >> (4 * (ib % 2))) & 0x0F) | (((sh >> (2 * ib)) & 3) << 4);
            const int b = sb * 8 + ib;
            const __m256i q8 = _mm256_loadu_si256((const __m256i*) (x.q.data() + (size_t) b * 32));
            const __m256i dot = dot_s8s8(iq4_vals(p + 8 + 16 * ib), q8);
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d * (float) (ls - 32) * x.d[b]), _mm256_cvtepi32_ps(dot), acc);
        }
    }
    return hsum(acc);
}
// ---- several activations against the same rows (the tokens of a pass that picked one expert, or each its own
// activations for the down rows): a row's codes and scales unpacked once, then each activation's dot with exactly the
// single-activation kernels' operations in their order, so each output has the same bits as rows() would give it
template <int TYPE, int NX>
static void row32m(const uint8_t* row, const Q8* const* xs, float* o) {
    constexpr int BB = TYPE == 2 ? 18 : TYPE == 3 ? 20 : TYPE == 6 ? 22 : TYPE == 7 ? 24 : 34;
    const int nb = xs[0]->n / 32;
    __m256 acc[NX];
    float off[NX];
    for (int t = 0; t < NX; ++t) { acc[t] = _mm256_setzero_ps(); off[t] = 0.0f; }
    for (int b = 0; b < nb; ++b) {
        const uint8_t* p = row + (size_t) b * BB;
        const float d = h2f(p);
        __m256i c, w = _mm256_setzero_si256();
        if (TYPE == 8) {
            w = _mm256_loadu_si256((const __m256i*) (p + 2));
            c = _mm256_sign_epi8(w, w);
        } else if (TYPE == 2 || TYPE == 3) {
            c = nibbles32(p + (TYPE == 2 ? 2 : 4));
        } else {
            c = nibbles32(p + (TYPE == 6 ? 6 : 8));
            c = _mm256_or_si256(c, _mm256_and_si256(bits32(p + (TYPE == 6 ? 2 : 4)), _mm256_set1_epi8(0x10)));
        }
        const float m = (TYPE == 3 || TYPE == 7) ? h2f(p + 2) : 0.0f;
        for (int t = 0; t < NX; ++t) {
            const Q8& x = *xs[t];
            const __m256i q8 = _mm256_loadu_si256((const __m256i*) (x.q.data() + (size_t) b * 32));
            const float d8 = x.d[b];
            const __m256i dot = TYPE == 8 ? dot_u8s8(c, _mm256_sign_epi8(q8, w)) : dot_u8s8(c, q8);
            if (TYPE == 2 || TYPE == 6) {
                off[t] -= (TYPE == 2 ? 8.0f : 16.0f) * d * d8 * (float) x.qsum[b];
            } else if (TYPE == 3 || TYPE == 7) {
                off[t] += m * x.sum[b];
            }
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d * d8), _mm256_cvtepi32_ps(dot), acc[t]);
        }
    }
    for (int t = 0; t < NX; ++t) o[t] = hsum(acc[t]) + off[t];
}
// (Q4_K's 6-bit scales and mins of a super-block, as get_scale_min_k4 gives them, unpacked a word at a time as
// ggml's AVX2 kernel does: sc[0..7] in utmp[0..1], mn[0..7] in utmp[2..3]; the mins' sum with the activations'
// 32-sums as 8 int32 lanes, so a super-block takes no scalar loop)
template <int NX>
static void row_q4km(const uint8_t* row, const Q8* const* xs, float* o) {
    const int nsb = xs[0]->n / 256;
    __m256 acc[NX], accm[NX];
    for (int t = 0; t < NX; ++t) { acc[t] = _mm256_setzero_ps(); accm[t] = _mm256_setzero_ps(); }
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* p = row + (size_t) sb * 144;
        const float d = h2f(p), dmin = h2f(p + 2);
        const uint8_t* qs = p + 16;
        uint32_t utmp[4];
        std::memcpy(utmp, p + 4, 12);
        constexpr uint32_t km1 = 0x3f3f3f3f, km2 = 0x0f0f0f0f, km3 = 0x03030303;
        utmp[3] = ((utmp[2] >> 4) & km2) | (((utmp[1] >> 6) & km3) << 4);
        const uint32_t uaux = utmp[1] & km1;
        utmp[1] = (utmp[2] & km2) | (((utmp[0] >> 6) & km3) << 4);
        utmp[2] = uaux;
        utmp[0] &= km1;
        const uint8_t* sc = (const uint8_t*) utmp;
        const __m256i mn32 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*) (utmp + 2)));
        __m256i ai[NX];
        for (int t = 0; t < NX; ++t) ai[t] = _mm256_setzero_si256();
        for (int c = 0; c < 4; ++c) {
            const __m256i v = _mm256_loadu_si256((const __m256i*) (qs + 32 * c));
            const __m256i lo = _mm256_and_si256(v, m4), hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), m4);
            const __m256i sl = _mm256_set1_epi16(sc[2 * c]), sh = _mm256_set1_epi16(sc[2 * c + 1]);
            for (int t = 0; t < NX; ++t) {
                const int8_t* q8 = xs[t]->qk.data() + (size_t) sb * 256;
                const __m256i pl = _mm256_maddubs_epi16(lo, _mm256_loadu_si256((const __m256i*) (q8 + 64 * c)));
                const __m256i ph = _mm256_maddubs_epi16(hi, _mm256_loadu_si256((const __m256i*) (q8 + 64 * c + 32)));
                ai[t] = _mm256_add_epi32(ai[t], _mm256_madd_epi16(pl, sl));
                ai[t] = _mm256_add_epi32(ai[t], _mm256_madd_epi16(ph, sh));
            }
        }
        for (int t = 0; t < NX; ++t) {
            const Q8& x = *xs[t];
            const float dk = x.dk[sb];
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d * dk), _mm256_cvtepi32_ps(ai[t]), acc[t]);
            const __m256i ms = _mm256_mullo_epi32(mn32, _mm256_loadu_si256((const __m256i*) (x.bsum.data() + (size_t) sb * 8)));
            accm[t] = _mm256_fmadd_ps(_mm256_set1_ps(dmin * dk), _mm256_cvtepi32_ps(ms), accm[t]);
        }
    }
    for (int t = 0; t < NX; ++t) o[t] = hsum(acc[t]) - hsum(accm[t]);
}
// IQ4_NL and IQ4_XS for several activations: row_iq4nl's and row_iq4xs's operations for each, the codebook's values
// looked up once a block
template <int NX>
static void row_iq4nlm(const uint8_t* row, const Q8* const* xs, float* o) {
    const int nb = xs[0]->n / 32;
    __m256 acc[NX];
    for (int t = 0; t < NX; ++t) acc[t] = _mm256_setzero_ps();
    for (int b = 0; b < nb; ++b) {
        const uint8_t* p = row + (size_t) b * 18;
        const __m256i w = iq4_vals(p + 2), aw = _mm256_sign_epi8(w, w);
        const float d = h2f(p);
        for (int t = 0; t < NX; ++t) {
            const Q8& x = *xs[t];
            const __m256i q8 = _mm256_loadu_si256((const __m256i*) (x.q.data() + (size_t) b * 32));
            const __m256i dot = dot_u8s8(aw, _mm256_sign_epi8(q8, w));
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d * x.d[b]), _mm256_cvtepi32_ps(dot), acc[t]);
        }
    }
    for (int t = 0; t < NX; ++t) o[t] = hsum(acc[t]);
}
template <int NX>
static void row_iq4xsm(const uint8_t* row, const Q8* const* xs, float* o) {
    const int nsb = xs[0]->n / 256;
    __m256 acc[NX];
    for (int t = 0; t < NX; ++t) acc[t] = _mm256_setzero_ps();
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* p = row + (size_t) sb * 136;
        const float d = h2f(p);
        uint16_t sh;
        std::memcpy(&sh, p + 2, 2);
        for (int ib = 0; ib < 8; ++ib) {
            const int ls = ((p[4 + ib / 2] >> (4 * (ib % 2))) & 0x0F) | (((sh >> (2 * ib)) & 3) << 4);
            const int b = sb * 8 + ib;
            const __m256i w = iq4_vals(p + 8 + 16 * ib), aw = _mm256_sign_epi8(w, w);
            for (int t = 0; t < NX; ++t) {
                const Q8& x = *xs[t];
                const __m256i q8 = _mm256_loadu_si256((const __m256i*) (x.q.data() + (size_t) b * 32));
                const __m256i dot = dot_u8s8(aw, _mm256_sign_epi8(q8, w));
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d * (float) (ls - 32) * x.d[b]), _mm256_cvtepi32_ps(dot), acc[t]);
            }
        }
    }
    for (int t = 0; t < NX; ++t) o[t] = hsum(acc[t]);
}
template <int NX>
static bool rows_m(int type, const uint8_t* W, size_t row_bytes, int r0, int r1, const Q8* const* xs, float* const* outs) {
    void (*f)(const uint8_t*, const Q8* const*, float*) = nullptr;
    switch (type) {
    case 2: f = row32m<2, NX>; break;
    case 3: f = row32m<3, NX>; break;
    case 6: f = row32m<6, NX>; break;
    case 7: f = row32m<7, NX>; break;
    case 8: f = row32m<8, NX>; break;
    case 12: f = row_q4km<NX>; break;
    case 20: f = row_iq4nlm<NX>; break;
    case 23: f = row_iq4xsm<NX>; break;
    default: return false;
    }
    float o[NX];
    const size_t pf = (size_t) g_prefetch.load(std::memory_order_relaxed);
    const uint8_t* end = W + (size_t) r1 * row_bytes;
    if (pf)   // (the first pf bytes, which no row asks for)
        for (const uint8_t* a = W + (size_t) r0 * row_bytes; a < end && a < W + (size_t) r0 * row_bytes + pf; a += 64)
            _mm_prefetch((const char*) a, _MM_HINT_T0);
    for (int r = r0; r < r1; ++r) {
        if (pf) {   // (the rows pf bytes ahead on their way from RAM: the hardware's prefetch alone left short rows waiting)
            const uint8_t* a = W + (size_t) r * row_bytes + pf;
            for (size_t k = 0; k < row_bytes && a + k < end; k += 64) _mm_prefetch((const char*) (a + k), _MM_HINT_T0);
        }
        f(W + (size_t) r * row_bytes, xs, o);
        for (int t = 0; t < NX; ++t) outs[t][r - r0] = o[t];
    }
    return true;
}
#endif

std::atomic<int> g_prefetch{2048};
void set_prefetch(int bytes) { g_prefetch.store(std::max(0, bytes)); }
int get_prefetch() { return g_prefetch.load(); }
bool rows_multi(int type, const uint8_t* W, size_t row_bytes, int r0, int r1, const Q8* const* xs, int nx,
                float* const* outs) {
#if defined(G4_HAVE_IQ256)
    if (iq256_rows_q8(type, W, row_bytes, r0, r1, xs, nx, outs)) return true;
#endif
    while (nx > 0) {
        const int k = std::min(nx, 4);
        bool done = false;
#if defined(__AVX2__)
        switch (k) {
        case 1: done = rows_m<1>(type, W, row_bytes, r0, r1, xs, outs); break;
        case 2: done = rows_m<2>(type, W, row_bytes, r0, r1, xs, outs); break;
        case 3: done = rows_m<3>(type, W, row_bytes, r0, r1, xs, outs); break;
        default: done = rows_m<4>(type, W, row_bytes, r0, r1, xs, outs); break;
        }
#endif
        if (!done)
            for (int t = 0; t < k; ++t)
                if (!rows(type, W, row_bytes, r0, r1, *xs[t], outs[t])) return false;
        xs += k;
        outs += k;
        nx -= k;
    }
    return true;
}

bool rows(int type, const uint8_t* W, size_t row_bytes, int r0, int r1, const Q8& x, float* out) {
#if defined(G4_HAVE_IQ256)
    {
        const Q8* xs[1] = {&x};
        float* os[1] = {out};
        if (iq256_rows_q8(type, W, row_bytes, r0, r1, xs, 1, os)) return true;
    }
#endif
#if defined(__AVX2__)
    if (strata::kernels::cpu::tq::rows(type, W, row_bytes, r0, r1, x.q.data(), x.d.data(), x.n, out)) return true;
    float (*f)(const uint8_t*, const Q8&) = nullptr;
    switch (type) {
    case 2: f = row32<2>; break;
    case 3: f = row32<3>; break;
    case 6: f = row32<6>; break;
    case 7: f = row32<7>; break;
    case 8: f = row32<8>; break;
    case 12: {   // (row_q4km's: the same bits as rows_multi)
        const Q8* xs[1] = {&x};
        for (int r = r0; r < r1; ++r) row_q4km<1>(W + (size_t) r * row_bytes, xs, out + (r - r0));
        return true;
    }
    case 13: f = row_q5k; break;
    case 14: f = row_q6k; break;
    case 20: f = row_iq4nl; break;
    case 23: f = row_iq4xs; break;
    case 39: mxfp4_rows(W, row_bytes, r0, r1, x, out); return true;
    default: break;
    }
    if (f) {
        for (int r = r0; r < r1; ++r) out[r - r0] = f(W + (size_t) r * row_bytes, x);
        return true;
    }
#endif
#if defined(G4_HAVE_ROW4)
    if (const row4::Kernel k = row4_kernel(type); k && x.n % 256 == 0 && !x.q8k.empty()) {
        // four rows at a time (a last group of fewer repeats its last row and keeps only what it needs)
        for (int r = r0; r < r1; r += 4) {
            const uint8_t* w[4];
            for (int j = 0; j < 4; ++j) w[j] = W + (size_t) std::min(r + j, r1 - 1) * row_bytes;
            float o4[4];
            k(x.n / 256, w, x.q8k.data(), o4);
            for (int j = 0; j < 4 && r + j < r1; ++j) out[r + j - r0] = o4[j];
        }
        return true;
    }
#endif
    return rows_scalar(type, W, row_bytes, r0, r1, x, out);
}

// ---- the pool
// next_ is one word: the batch's number (24 bits), its item count (20 bits) and the next item (20 bits), so a worker
// that read the batch number before a newer batch started can neither take from the newer one nor read its count (a
// count read apart from the word let a late worker take item n of a finished batch: the newer batch's item n, twice)
namespace {
constexpr int kIdxBits = 20;
constexpr uint64_t kIdxMask = (1ull << kIdxBits) - 1;
uint64_t batch_word(unsigned g, int n) { return ((uint64_t) (g & 0xffffffu) << 40) | ((uint64_t) n << kIdxBits); }
}  // namespace
// the next item of batch g, or -1 (that batch is over: all its items taken, or a newer one started) - a compare and
// swap, so a worker late from an older batch never takes, and loses, an item of this one
int Pool::take(unsigned g, int) {
    uint64_t v = next_.load(std::memory_order_acquire);
    for (;;) {
        const int n = (int) ((v >> kIdxBits) & kIdxMask), i = (int) (v & kIdxMask);
        if ((unsigned) (v >> 40) != (g & 0xffffffu) || i >= n) return -1;
        if (next_.compare_exchange_weak(v, v + 1, std::memory_order_acq_rel)) return i;
    }
}
int perf_cores() {
#if defined(_WIN32)
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    if (len == 0) return 0;
    std::vector<char> buf(len);
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore, (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX) buf.data(), &len))
        return 0;
    int top = -1, n = 0, all = 0;
    for (const char* p = buf.data(); p < buf.data() + len;) {
        const auto* e = (const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*) p;
        if (e->Relationship == RelationProcessorCore) {
            const int eff = (int) e->Processor.EfficiencyClass;
            ++all;
            if (eff > top) { top = eff; n = 1; }
            else if (eff == top) ++n;
        }
        p += e->Size;
    }
    return n < all ? n : 0;   // (one class of cores: not a hybrid CPU)
#else
    return 0;
#endif
}
namespace {
#if defined(_WIN32)
// the PC's cores, a logical processor each, the fastest first
std::vector<int> cores() {
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    std::vector<char> buf(len);
    if (len == 0 ||
        !GetLogicalProcessorInformationEx(RelationProcessorCore, (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX) buf.data(), &len))
        return {};
    std::vector<std::pair<int, int>> v;   // (minus the class, the processor)
    for (DWORD at = 0; at < len;) {
        const auto* i = (const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*) (buf.data() + at);
        unsigned long bit = 0;
        if (i->Processor.GroupMask[0].Group == 0 && _BitScanForward64(&bit, i->Processor.GroupMask[0].Mask))
            v.emplace_back(-(int) i->Processor.EfficiencyClass, (int) bit);
        at += i->Size;
    }
    std::sort(v.begin(), v.end());
    std::vector<int> ids;
    for (const auto& c : v) ids.push_back(c.second);
    return ids;
}
void place_thread(Place p, const std::vector<int>& ids, int k) {
    THREAD_POWER_THROTTLING_STATE q{};
    q.Version = THREAD_POWER_THROTTLING_CURRENT_VERSION;
    q.ControlMask = p == Place::Free ? 0 : THREAD_POWER_THROTTLING_EXECUTION_SPEED;
    q.StateMask = p == Place::Saving ? THREAD_POWER_THROTTLING_EXECUTION_SPEED : 0;   // (0: never throttled)
    SetThreadInformation(GetCurrentThread(), ThreadPowerThrottling, &q, sizeof(q));
    if (p == Place::Pinned && k < (int) ids.size()) SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR) 1 << ids[k]);
}
#else
std::vector<int> cores() { return {}; }
void place_thread(Place, const std::vector<int>&, int) {}
#endif
}  // namespace
void Pool::place(Place p) {
    if (p == Place::Free) return;
    // (an item a thread: each waits in its own until all are there)
    const std::vector<int> ids = cores();
    std::atomic<int> here{0};
    const auto caller = std::this_thread::get_id();
    run(size(), [&](int k) {
        if (p != Place::Saving || std::this_thread::get_id() != caller) place_thread(p, ids, k);
        here.fetch_add(1);
        while (here.load() < size()) pause();
    });
}
Pool::Pool(int threads) {
    for (int i = 1; i < threads; ++i) th_.emplace_back([this] { work(); });
}
Pool::~Pool() {
    stop_.store(true);
    next_.store(batch_word(gen_.load() + 1, 0));
    gen_.fetch_add(1, std::memory_order_release);
    gen_.notify_all();
    for (auto& t : th_) t.join();
}
void Pool::work() {
    unsigned seen = 0;
    for (;;) {
        // spin for the next batch for spin_us_ (a decode's come a layer apart), then sleep
        const auto t0 = std::chrono::steady_clock::now();
        const auto lim = std::chrono::microseconds(spin_us_.load(std::memory_order_relaxed));
        const unsigned look = g_rest.load(std::memory_order_relaxed) ? 0u : 255u;   // (a turn at rest is some 10 us)
        static_assert(sizeof(gen_) == sizeof(unsigned));
        unsigned spins = 0;
        while (gen_.load(std::memory_order_acquire) == seen) {
            wait_turn(reinterpret_cast<const volatile unsigned*>(&gen_), seen);
            if ((++spins & look) == 0 && std::chrono::steady_clock::now() - t0 >= lim) break;
        }
        // (asleep on the counter itself - WaitOnAddress / futex - not on a mutex and a condition: woken workers left
        // the condition one at a time through the mutex, and the caller's wake took 40% of its time on the laptop)
        if (gen_.load(std::memory_order_acquire) == seen) {
            sleeping_.fetch_add(1);
            gen_.wait(seen, std::memory_order_seq_cst);
            sleeping_.fetch_sub(1);
        }
        seen = gen_.load(std::memory_order_acquire);
        if (stop_.load()) return;
        const std::function<void(int)>* f = f_.load(std::memory_order_relaxed);
        const int n = n_.load(std::memory_order_relaxed);
        // items carry the batch's number: a worker late from the last batch takes nothing from this one
        for (int i; (i = take(seen, n)) >= 0;) {
            (*f)(i);
            done_.fetch_add(1, std::memory_order_release);
        }
    }
}
void Pool::run(int n, const std::function<void(int)>& f, const std::function<void()>* first) {
    if (n <= 0) {
        if (first) (*first)();
        return;
    }
    if (n > (int) kIdxMask) {   // (more items than a word counts: in slices)
        for (int a = 0; a < n; a += (int) kIdxMask) {
            const int b = std::min(n, a + (int) kIdxMask);
            run(b - a, [&](int i) { f(a + i); }, a == 0 ? first : nullptr);
        }
        return;
    }
    // (no lock: the batch is published by gen_'s release; a worker that goes to sleep after the load of sleeping_
    // below finds gen_ already changed and doesn't wait)
    f_.store(&f, std::memory_order_relaxed);
    n_.store(n, std::memory_order_relaxed);
    done_.store(0);
    const unsigned g = gen_.load() + 1;
    next_.store(batch_word(g, n));
    gen_.store(g, std::memory_order_seq_cst);
    if (sleeping_.load(std::memory_order_seq_cst)) gen_.notify_all();
    if (first) (*first)();
    for (int i; (i = take(g, n)) >= 0;) {
        f(i);
        done_.fetch_add(1, std::memory_order_release);
    }
    while (done_.load(std::memory_order_acquire) < n) {
#if defined(__AVX2__)
        _mm_pause();
#endif
    }
}

}  // namespace strata::moe::cpu
