// trunk_kernels.cuh - the products with the matrices that always stay on the GPU, for the 1 to 4 rows of a written token
// (launched by trunk_kernels.cu, declared in trunk_kernels.hpp).
//
// native_mmvq reads a quantized block in many small loads, which take longer than the memory itself.  Here a lane reads 16
// bytes at a time where the format is aligned, and whole words elsewhere, and asks for its first weights before the
// activations are ready (programmatic dependent launch, on the cards that have it).
//
// From the C2-Lite fork of Strata (https://github.com/Makdok/strata-c2-lite, engine/src/nemochonk/ncx/ncx_c2_trunk.cu and
// nc_pdl.cuh at 4501476, MIT, Copyright (c) 2026 Niko1221 and the Strata contributors): the decoding of Q4_K, Q5_K, IQ4_XS
// and of Q6_K laid out in rows, block_rows, warp_sums and the shapes of the blocks.  Written here: Q6_K, Q8_0 and Q5_0 in
// GGUF order by words, F32 rows in and out, one rounding of the activations for all their products.
//
// A row of a product is summed in the same order however many rows of activations it has, and alone or with other matrices:
// the same bits for 1 to 4 rows, which the check of guessed tokens needs.
//
// tests/nemochonk_trunk_kernels_test.cpp runs every kernel here on the CPU.
#pragma once

#include "trunk_kernels.hpp"

namespace nemo {

// ---- programmatic dependent launch: a kernel may start while the one before it ends, and waits for it before it reads or
// writes anything that kernel, or one after it, may touch
__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

// the kernel before is done: this one goes on, and the next may be placed on the GPU.  Always in this order: a kernel that lets
// the next in before its own wait puts three in a row on the GPU, and NVIDIA's own checker of schedules refuses it (CuTe's
// Programmatic Dependent Launch page); Qwen4's engine wrote broken text with it (tools/check_pdl.py looks for it)
__device__ __forceinline__ void pdl_enter() {
    pdl_wait();
    pdl_trigger();
}

// `bytes` of weights from p on, on their way to the L2 while the kernel before this one ends: a 32-byte sector a turn of
// `threads` threads.  A prefetch: nothing waits for it, and it takes no register
__device__ __forceinline__ void ahead(const uint8_t* p, size_t bytes, int thread, int threads) {
#pragma unroll 1
    for (size_t a = (size_t) thread * 32; a < bytes; a += (size_t) threads * 32) {
#if defined(NEMO_ON_CPU)
        CPU_LOAD_CHECK(p + a, 1);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        asm volatile("prefetch.global.L2 [%0];" :: "l"(p + a));
#endif
    }
}

// ---- loads of weights (volatile: the compiler must not move one above the test that says whether the row exists)
#if defined(NEMO_ON_CPU)
template <class T> static T cpu_load(const uint8_t* p) {
    T v;
    CPU_LOAD_CHECK(p, sizeof(T));
    std::memcpy(&v, p, sizeof(T));
    return v;
}
static uint4 ldw16(const uint8_t* p) { return cpu_load<uint4>(p); }
static uint2 ldw8(const uint8_t* p) { return cpu_load<uint2>(p); }
static uint32_t ldw4(const uint8_t* p) { return cpu_load<uint32_t>(p); }
static uint32_t ldw2(const uint8_t* p) { return cpu_load<uint16_t>(p); }
static uint32_t ldw1(const uint8_t* p) { return cpu_load<uint8_t>(p); }
#define TRUNK_SHARED(name) uint4* name = cpu_shared
#else
__device__ __forceinline__ uint4 ldw16(const uint8_t* p) {
    uint4 z;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3},[%4];" : "=r"(z.x), "=r"(z.y), "=r"(z.z), "=r"(z.w) : "l"(p));
    return z;
}
__device__ __forceinline__ uint2 ldw8(const uint8_t* p) {
    uint2 z;
    asm volatile("ld.global.cs.v2.u32 {%0,%1},[%2];" : "=r"(z.x), "=r"(z.y) : "l"(p));
    return z;
}
__device__ __forceinline__ uint32_t ldw4(const uint8_t* p) {
    uint32_t z;
    asm volatile("ld.global.cs.u32 %0,[%1];" : "=r"(z) : "l"(p));
    return z;
}
__device__ __forceinline__ uint32_t ldw2(const uint8_t* p) {
    uint32_t z;
    asm volatile("ld.global.cs.u16 %0,[%1];" : "=r"(z) : "l"(p));
    return z;
}
__device__ __forceinline__ uint32_t ldw1(const uint8_t* p) {
    uint32_t z;
    asm volatile("ld.global.cs.u8 %0,[%1];" : "=r"(z) : "l"(p));
    return z;
}
// a block's shared memory, as much as its launch asked for
#define TRUNK_SHARED(name) extern __shared__ uint4 name[]
#endif
__device__ __forceinline__ float half_lo(uint32_t w) { return __half2float(__ushort_as_half((unsigned short) (w & 0xFFFFu))); }
__device__ __forceinline__ float half_hi(uint32_t w) { return __half2float(__ushort_as_half((unsigned short) (w >> 16))); }
// a - b in each byte, a < 128
__device__ __forceinline__ uint32_t sub_bytes(uint32_t a, uint32_t b) { return ((a | 0x80808080u) - b) ^ 0x80808080u; }

// The fields of a block that starts at any even address: its words are read aligned, one more than they fill when they
// start 2 bytes after a multiple of 4 (sk), the last one again when they don't.  Every word holds bytes of the matrix.
__device__ __forceinline__ uint32_t skew(const uint8_t* p) { return (uint32_t) (reinterpret_cast<uintptr_t>(p) & 2u); }
__device__ __forceinline__ uint32_t join(uint32_t a, uint32_t b, uint32_t sk) { return __byte_perm(a, b, 0x3210u + sk * 0x1111u); }

// an int8 dot product summed on these bits is a float: exact below 2^22, with no conversion
constexpr int DOT0 = 0x4B400000;
__device__ __forceinline__ float dot_f(int s) { return __int_as_float(s) - 12582912.0f; }
__device__ __forceinline__ float dot8(uint32_t a, uint32_t b, const int2& x) {
    return dot_f(__dp4a((int) b, x.y, __dp4a((int) a, x.x, DOT0)));
}
__device__ __forceinline__ float dot16(const uint4& q, const int4& x) {
    int i = __dp4a((int) q.x, x.x, DOT0);
    i = __dp4a((int) q.y, x.y, i);
    i = __dp4a((int) q.z, x.z, i);
    return dot_f(__dp4a((int) q.w, x.w, i));
}

// ---- activations: int8 codes [M][K] and, for each 32 of them, (d, d * their sum) [M][K / 32]
struct TrunkX {
    const int8_t* q;
    const float2* s;
    int K;
    int early = 0;   // the weights a block is about to read go to the L2 while it waits for x (ahead)
    __device__ __forceinline__ int4 q16(int m, int i) const { return *reinterpret_cast<const int4*>(q + (size_t) m * K + i); }
    __device__ __forceinline__ int2 q8(int m, int i) const { return *reinterpret_cast<const int2*>(q + (size_t) m * K + i); }
    __device__ __forceinline__ float4 s2(int m, int blk) const { return *reinterpret_cast<const float4*>(s + (size_t) m * (K >> 5) + blk); }
    __device__ __forceinline__ float d1(int m, int blk) const { return (s + (size_t) m * (K >> 5) + blk)->x; }
};
namespace {   // (two files launch this header's kernels: each has its own)
// n values (a multiple of 128) rounded; relu: k_relu2's activation first.  A warp has 128 of them
__global__ void __launch_bounds__(256) k_trunk_quant(const float* __restrict__ x, int8_t* __restrict__ q, float2* __restrict__ s, int n,
                                                     int relu) {
    pdl_enter();
    const int lane = threadIdx.x & 31, i = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (i >= n >> 7) return;
    const float4 f = *reinterpret_cast<const float4*>(x + (size_t) i * 128 + lane * 4);
    float v[4] = {f.x, f.y, f.z, f.w};
    if (relu) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float c = 16.0f * tanhf(v[k] * (1.0f / 16.0f));
            v[k] = c > 0.0f ? c * c : 0.0f;
        }
    }
    float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    const float d = am > 0.0f ? am * (1.0f / 127.0f) : 0.0f, inv = am > 0.0f ? 127.0f / am : 0.0f;
    int sum = 0;
    uint32_t w = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int c = max(-127, min(127, __float2int_rn(v[k] * inv)));
        sum += c;
        w |= (uint32_t) (c & 0xFF) << (8 * k);
    }
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    reinterpret_cast<uint32_t*>(q)[(size_t) i * 32 + lane] = w;
    if ((lane & 7) == 0) s[(size_t) i * 4 + (lane >> 3)] = float2{d, d * (float) sum};
}
}  // namespace

// ---- the formats.  A format says, for one lane and one step of CH weights of a row: what it loads (Raw), the codes as
// four int8 a word and their scales (Dec), its activations (Xv) and the sum.

// Q4_K (144 bytes for 256 weights) and Q5_K (176): a step is 4 blocks, the lane has 16 weights of two neighbour groups of 32
template <bool Q5>
struct TrunkQ45 {
    static constexpr int BYTES = Q5 ? 176 : 144, CH = 1024;
    struct Raw { uint4 hd, hi, lo; };
    struct Dec { uint4 a, b; float s0, s1, m0, m1; };
    struct Xv { int4 a, b; float4 s; };
    static __host__ __device__ size_t row_bytes(int K) { return (size_t) (K >> 8) * BYTES; }
    static __device__ __forceinline__ bool on(int c, int lane, int K) { return c * CH + (lane >> 3) * 256 < K; }
    static __device__ __forceinline__ void load(const uint8_t* row, int, int c, int lane, Raw& r) {
        const uint8_t* p = row + (c * 4 + (lane >> 3)) * BYTES;
        const int g = lane & 3, hf = (lane >> 2) & 1;
        r.hd = ldw16(p);
        if constexpr (Q5) r.hi = ldw16(p + 16 + 16 * hf);
        r.lo = ldw16(p + (Q5 ? 48 : 16) + 32 * g + 16 * hf);
    }
    static __device__ __forceinline__ uint32_t code(uint32_t lo, [[maybe_unused]] uint32_t hi, [[maybe_unused]] int bit) {
        if constexpr (Q5) return (lo & 0x0F0F0F0Fu) | (((hi >> bit) & 0x01010101u) << 4);
        else return lo & 0x0F0F0F0Fu;
    }
    static __device__ __forceinline__ void decode(const Raw& r, int lane, Dec& d) {
        const int g = lane & 3, hf = (lane >> 2) & 1, sh = (g & 1) * 16;
        const uint32_t a0 = r.hd.y >> sh, a1 = r.hd.z >> sh, a2 = r.hd.w >> sh;
        const uint32_t sc = g >= 2 ? ((a2 & 0x0F0Fu) | (((a0 >> 6) & 0x0303u) << 4)) : (a0 & 0x3F3Fu);
        const uint32_t mn = g >= 2 ? (((a2 >> 4) & 0x0F0Fu) | (((a1 >> 6) & 0x0303u) << 4)) : (a1 & 0x3F3Fu);
        const float ds = half_lo(r.hd.x), dm = hf == 0 ? half_hi(r.hd.x) : 0.0f;   // (the minimum counts once a group of 32)
        d.s0 = ds * (float) (sc & 0xFFu);
        d.s1 = ds * (float) ((sc >> 8) & 0xFFu);
        d.m0 = dm * (float) (mn & 0xFFu);
        d.m1 = dm * (float) ((mn >> 8) & 0xFFu);
        const uint4 hi = [&] { if constexpr (Q5) return r.hi; else return uint4{0u, 0u, 0u, 0u}; }();
        d.a.x = code(r.lo.x, hi.x, 2 * g);
        d.a.y = code(r.lo.y, hi.y, 2 * g);
        d.a.z = code(r.lo.z, hi.z, 2 * g);
        d.a.w = code(r.lo.w, hi.w, 2 * g);
        d.b.x = code(r.lo.x >> 4, hi.x, 2 * g + 1);
        d.b.y = code(r.lo.y >> 4, hi.y, 2 * g + 1);
        d.b.z = code(r.lo.z >> 4, hi.z, 2 * g + 1);
        d.b.w = code(r.lo.w >> 4, hi.w, 2 * g + 1);
    }
    static __device__ __forceinline__ void loadx(const TrunkX& x, int m, int c, int lane, Xv& v) {
        const int blk = c * 32 + (lane >> 3) * 8 + 2 * (lane & 3), hf = (lane >> 2) & 1;
        v.s = x.s2(m, blk);
        v.a = x.q16(m, 32 * blk + 16 * hf);
        v.b = x.q16(m, 32 * blk + 32 + 16 * hf);
    }
    static __device__ __forceinline__ float dot(const Dec& d, const Xv& v, float acc) {
        acc = fmaf(dot16(d.a, v.a), d.s0 * v.s.x, acc);
        acc = fmaf(-d.m0, v.s.y, acc);
        acc = fmaf(dot16(d.b, v.b), d.s1 * v.s.z, acc);
        return fmaf(-d.m1, v.s.w, acc);
    }
};

// four weights of each of a half block's four groups of 32: a, b the low bits, h the high ones
__device__ __forceinline__ void q6_words(uint32_t a, uint32_t b, uint32_t h, uint32_t& q0, uint32_t& q1, uint32_t& q2, uint32_t& q3) {
    q0 = sub_bytes((a & 0x0F0F0F0Fu) | ((h & 0x03030303u) << 4), 0x20202020u);
    q1 = sub_bytes((b & 0x0F0F0F0Fu) | (((h >> 2) & 0x03030303u) << 4), 0x20202020u);
    q2 = sub_bytes(((a >> 4) & 0x0F0F0F0Fu) | (((h >> 4) & 0x03030303u) << 4), 0x20202020u);
    q3 = sub_bytes(((b >> 4) & 0x0F0F0F0Fu) | (((h >> 6) & 0x03030303u) << 4), 0x20202020u);
}
__device__ __forceinline__ float scale8(uint32_t w, int sh) { return (float) (int) (int8_t) (w >> sh); }

// Q6_K_LAID: a step is 8 blocks, the lane has 16 weights of each of four groups of 32
struct TrunkQ6Laid {
    static constexpr int CH = 2048;
    struct Raw { uint4 a, b, h; uint2 sc; uint32_t d; };
    struct Dec { uint4 q0, q1, q2, q3; float s0, s1, s2, s3; };
    struct Xv { int4 q0, q1, q2, q3; float4 s0, s1; };
    static __host__ __device__ size_t row_bytes(int K) { return ((size_t) (K >> 8) * 210 + 15) & ~(size_t) 15; }
    static __device__ __forceinline__ bool on(int c, int lane, int K) { return c * CH + (lane >> 2) * 256 < K; }
    static __device__ __forceinline__ void load(const uint8_t* row, int K, int c, int lane, Raw& r) {
        const int nsb = K >> 8, sb = c * 8 + (lane >> 2), n = (lane >> 1) & 1, hf = lane & 1;
        const uint8_t* p = row + sb * 192 + 16 * hf;
        r.a = ldw16(p + 64 * n);
        r.b = ldw16(p + 64 * n + 32);
        r.h = ldw16(p + 128 + 32 * n);
        r.sc = ldw8(row + 192 * nsb + 16 * sb + 8 * n);
        r.d = ldw2(row + 208 * nsb + 2 * sb);
    }
    static __device__ __forceinline__ void decode(const Raw& r, int lane, Dec& d) {
        const int sh = 8 * (lane & 1);
        const float ds = half_lo(r.d);
        d.s0 = ds * scale8(r.sc.x, sh);
        d.s1 = ds * scale8(r.sc.x, sh + 16);
        d.s2 = ds * scale8(r.sc.y, sh);
        d.s3 = ds * scale8(r.sc.y, sh + 16);
        q6_words(r.a.x, r.b.x, r.h.x, d.q0.x, d.q1.x, d.q2.x, d.q3.x);
        q6_words(r.a.y, r.b.y, r.h.y, d.q0.y, d.q1.y, d.q2.y, d.q3.y);
        q6_words(r.a.z, r.b.z, r.h.z, d.q0.z, d.q1.z, d.q2.z, d.q3.z);
        q6_words(r.a.w, r.b.w, r.h.w, d.q0.w, d.q1.w, d.q2.w, d.q3.w);
    }
    static __device__ __forceinline__ void loadx(const TrunkX& x, int m, int c, int lane, Xv& v) {
        const int blk = c * 64 + (lane >> 2) * 8 + 4 * ((lane >> 1) & 1), o = 32 * blk + 16 * (lane & 1);
        v.s0 = x.s2(m, blk);
        v.s1 = x.s2(m, blk + 2);
        v.q0 = x.q16(m, o);
        v.q1 = x.q16(m, o + 32);
        v.q2 = x.q16(m, o + 64);
        v.q3 = x.q16(m, o + 96);
    }
    static __device__ __forceinline__ float dot(const Dec& d, const Xv& v, float acc) {
        acc = fmaf(dot16(d.q0, v.q0), d.s0 * v.s0.x, acc);
        acc = fmaf(dot16(d.q1, v.q1), d.s1 * v.s0.z, acc);
        acc = fmaf(dot16(d.q2, v.q2), d.s2 * v.s1.x, acc);
        return fmaf(dot16(d.q3, v.q3), d.s3 * v.s1.z, acc);
    }
};

// a row of Q6_K, nsb blocks, from the file's order to Q6_K_LAID's
static inline void lay_q6_row(const uint8_t* p, int nsb, uint8_t* o) {
    for (int b = 0; b < nsb; ++b, p += 210) {
        std::memcpy(o + (size_t) b * 192, p, 192);
        std::memcpy(o + (size_t) nsb * 192 + (size_t) b * 16, p + 192, 16);
        std::memcpy(o + (size_t) nsb * 208 + (size_t) b * 2, p + 208, 2);
    }
}

// Q6_K as in the file (210 bytes for 256 weights): a step is 4 blocks, the lane has 8 weights of each of four groups of 32
struct TrunkQ6 {
    static constexpr int CH = 1024;
    struct Raw { uint32_t a0, a1, a2, b0, b1, b2, h0, h1, h2, s0, s1, s2, d, sk; };
    struct Dec { uint32_t q0[2], q1[2], q2[2], q3[2]; float s0, s1, s2, s3; };
    struct Xv { int2 q0, q1, q2, q3; float4 s0, s1; };
    static __host__ __device__ size_t row_bytes(int K) { return (size_t) (K >> 8) * 210; }
    static __device__ __forceinline__ bool on(int c, int lane, int K) { return c * CH + (lane >> 3) * 256 < K; }
    static __device__ __forceinline__ void load(const uint8_t* row, int, int c, int lane, Raw& r) {
        const uint8_t* p = row + (c * 4 + (lane >> 3)) * 210;
        const int n = (lane >> 2) & 1, u = lane & 3;
        const uint32_t sk = skew(p), z = 4 + 2 * sk;
        const uint8_t *a = p + 64 * n + 8 * u - sk, *h = p + 128 + 32 * n + 8 * u - sk, *s = p + 192 + 8 * n - sk;
        r.sk = sk;
        r.a0 = ldw4(a);
        r.a1 = ldw4(a + 4);
        r.a2 = ldw4(a + z);
        r.b0 = ldw4(a + 32);
        r.b1 = ldw4(a + 36);
        r.b2 = ldw4(a + 32 + z);
        r.h0 = ldw4(h);
        r.h1 = ldw4(h + 4);
        r.h2 = ldw4(h + z);
        r.s0 = ldw4(s);
        r.s1 = ldw4(s + 4);
        r.s2 = ldw4(s + z);
        r.d = ldw2(p + 208);
    }
    static __device__ __forceinline__ void decode(const Raw& r, int lane, Dec& d) {
        const int sh = 8 * ((lane >> 1) & 1);
        const float ds = half_lo(r.d);
        const uint32_t s0 = join(r.s0, r.s1, r.sk), s1 = join(r.s1, r.s2, r.sk);
        d.s0 = ds * scale8(s0, sh);
        d.s1 = ds * scale8(s0, sh + 16);
        d.s2 = ds * scale8(s1, sh);
        d.s3 = ds * scale8(s1, sh + 16);
        q6_words(join(r.a0, r.a1, r.sk), join(r.b0, r.b1, r.sk), join(r.h0, r.h1, r.sk), d.q0[0], d.q1[0], d.q2[0], d.q3[0]);
        q6_words(join(r.a1, r.a2, r.sk), join(r.b1, r.b2, r.sk), join(r.h1, r.h2, r.sk), d.q0[1], d.q1[1], d.q2[1], d.q3[1]);
    }
    static __device__ __forceinline__ void loadx(const TrunkX& x, int m, int c, int lane, Xv& v) {
        const int blk = c * 32 + (lane >> 3) * 8 + 4 * ((lane >> 2) & 1), o = 32 * blk + 8 * (lane & 3);
        v.s0 = x.s2(m, blk);
        v.s1 = x.s2(m, blk + 2);
        v.q0 = x.q8(m, o);
        v.q1 = x.q8(m, o + 32);
        v.q2 = x.q8(m, o + 64);
        v.q3 = x.q8(m, o + 96);
    }
    static __device__ __forceinline__ float dot(const Dec& d, const Xv& v, float acc) {
        acc = fmaf(dot8(d.q0[0], d.q0[1], v.q0), d.s0 * v.s0.x, acc);
        acc = fmaf(dot8(d.q1[0], d.q1[1], v.q1), d.s1 * v.s0.z, acc);
        acc = fmaf(dot8(d.q2[0], d.q2[1], v.q2), d.s2 * v.s1.x, acc);
        return fmaf(dot8(d.q3[0], d.q3[1], v.q3), d.s3 * v.s1.z, acc);
    }
};

// Q8_0 (34 bytes for 32 weights): a step is 16 groups, the lane has 16 weights of one
struct TrunkQ8 {
    static constexpr int CH = 512;
    struct Raw { uint32_t w[5], d, sk; };
    struct Dec { uint4 q; float s; };
    struct Xv { int4 q; float d; };
    static __host__ __device__ size_t row_bytes(int K) { return (size_t) (K >> 5) * 34; }
    static __device__ __forceinline__ bool on(int c, int lane, int K) { return c * CH + (lane >> 1) * 32 < K; }
    static __device__ __forceinline__ void load(const uint8_t* row, int, int c, int lane, Raw& r) {
        const uint8_t* p = row + (c * 16 + (lane >> 1)) * 34;
        const uint32_t sk = skew(p + 2);
        const uint8_t* q = p + 2 + 16 * (lane & 1) - sk;
        r.sk = sk;
        r.d = ldw2(p);
#pragma unroll
        for (int k = 0; k < 4; ++k) r.w[k] = ldw4(q + 4 * k);
        r.w[4] = ldw4(q + 12 + 2 * sk);
    }
    static __device__ __forceinline__ void decode(const Raw& r, int, Dec& d) {
        d.s = half_lo(r.d);
        d.q = {join(r.w[0], r.w[1], r.sk), join(r.w[1], r.w[2], r.sk), join(r.w[2], r.w[3], r.sk), join(r.w[3], r.w[4], r.sk)};
    }
    static __device__ __forceinline__ void loadx(const TrunkX& x, int m, int c, int lane, Xv& v) {
        const int blk = c * 16 + (lane >> 1);
        v.d = x.d1(m, blk);
        v.q = x.q16(m, 32 * blk + 16 * (lane & 1));
    }
    static __device__ __forceinline__ float dot(const Dec& d, const Xv& v, float acc) { return fmaf(dot16(d.q, v.q), d.s * v.d, acc); }
};

// Q5_0 (22 bytes for 32 weights: the half, the fifth bits, the low four): a step is 32 groups, the lane has one
struct TrunkQ50 {
    static constexpr int CH = 1024;
    struct Raw { uint32_t w[6], d, sk; };
    struct Dec { uint4 a, b; float s; };
    struct Xv { int4 a, b; float d; };
    static __host__ __device__ size_t row_bytes(int K) { return (size_t) (K >> 5) * 22; }
    static __device__ __forceinline__ bool on(int c, int lane, int K) { return c * CH + lane * 32 < K; }
    static __device__ __forceinline__ void load(const uint8_t* row, int, int c, int lane, Raw& r) {
        const uint8_t* p = row + (c * 32 + lane) * 22;
        const uint32_t sk = skew(p + 2);
        const uint8_t* q = p + 2 - sk;
        r.sk = sk;
        r.d = ldw2(p);
#pragma unroll
        for (int k = 0; k < 5; ++k) r.w[k] = ldw4(q + 4 * k);
        r.w[5] = ldw4(q + 16 + 2 * sk);
    }
    // four codes: the low bits in the nibbles of lo, the fifth ones from bit b of h
    static __device__ __forceinline__ uint32_t code(uint32_t lo, uint32_t h, int b) {
        return sub_bytes((lo & 0x0F0F0F0Fu) | (((((h >> b) & 15u) * 0x00204081u) & 0x01010101u) << 4), 0x10101010u);
    }
    static __device__ __forceinline__ void decode(const Raw& r, int, Dec& d) {
        const uint32_t h = join(r.w[0], r.w[1], r.sk), x = join(r.w[1], r.w[2], r.sk), y = join(r.w[2], r.w[3], r.sk),
                       z = join(r.w[3], r.w[4], r.sk), w = join(r.w[4], r.w[5], r.sk);
        d.s = half_lo(r.d);
        d.a = {code(x, h, 0), code(y, h, 4), code(z, h, 8), code(w, h, 12)};
        d.b = {code(x >> 4, h, 16), code(y >> 4, h, 20), code(z >> 4, h, 24), code(w >> 4, h, 28)};
    }
    static __device__ __forceinline__ void loadx(const TrunkX& x, int m, int c, int lane, Xv& v) {
        const int blk = c * 32 + lane;
        v.d = x.d1(m, blk);
        v.a = x.q16(m, 32 * blk);
        v.b = x.q16(m, 32 * blk + 16);
    }
    static __device__ __forceinline__ float dot(const Dec& d, const Xv& v, float acc) {
        return fmaf(dot16(d.a, v.a) + dot16(d.b, v.b), d.s * v.d, acc);
    }
};

// IQ4_XS (136 bytes for 256 weights, at a multiple of 8): a step is 2 blocks, the lane has 16 weights of one group of 32
struct TrunkIQ4 {
    static constexpr int CH = 512;
    struct Raw { uint2 hd, q; };
    struct Dec { uint4 q; float s; };
    struct Xv { int2 a, b; float d; };
    static __host__ __device__ size_t row_bytes(int K) { return (size_t) (K >> 8) * 136; }
    static __device__ __forceinline__ bool on(int c, int lane, int K) { return c * CH + (lane >> 4) * 256 < K; }
    static __device__ __forceinline__ void load(const uint8_t* row, int, int c, int lane, Raw& r) {
        const uint8_t* p = row + (c * 2 + (lane >> 4)) * 136;
        r.hd = ldw8(p);
        r.q = ldw8(p + 8 + 8 * (lane & 15));
    }
    static __device__ __forceinline__ uint32_t values(uint32_t t) {   // four bytes 0 .. 15 -> their IQ4 values
        const uint32_t p = (t | (t >> 4)) & 0x00FF00FFu, n = (p & 0xFFu) | (p >> 8), i = n & 0x7777u;
        const uint32_t lo = __byte_perm(0xBFAD9881u, 0xF6EADDCFu, i), hi = __byte_perm(0x26190D01u, 0x71594535u, i);
        const uint32_t up = __byte_perm(0x00000000u, 0xFFFFFFFFu, (n >> 1) & 0x4444u);
        return (lo & ~up) | (hi & up);
    }
    static __device__ __forceinline__ void decode(const Raw& r, int lane, Dec& d) {
        const int ib = (lane >> 1) & 7;
        const uint32_t ls = ((r.hd.y >> (4 * ib)) & 15u) | (((r.hd.x >> (16 + 2 * ib)) & 3u) << 4);
        d.s = half_lo(r.hd.x) * (float) ((int) ls - 32);
        d.q = {values(r.q.x & 0x0F0F0F0Fu), values(r.q.y & 0x0F0F0F0Fu), values((r.q.x >> 4) & 0x0F0F0F0Fu), values((r.q.y >> 4) & 0x0F0F0F0Fu)};
    }
    static __device__ __forceinline__ void loadx(const TrunkX& x, int m, int c, int lane, Xv& v) {
        const int blk = c * 16 + (lane >> 1), o = 32 * blk + 8 * (lane & 1);
        v.d = x.d1(m, blk);
        v.a = x.q8(m, o);
        v.b = x.q8(m, o + 16);
    }
    static __device__ __forceinline__ float dot(const Dec& d, const Xv& v, float acc) {
        return fmaf(dot16(d.q, int4{v.a.x, v.a.y, v.b.x, v.b.y}), d.s * v.d, acc);
    }
};

// ---- the products
// The sums over the warp of acc[0 .. NC - 1], several to a shuffle: at each of the first levels half of the lanes keep one
// row and half another (the bits of v += shuffle(v, 16), 8, 4, 2, 1).  Lane l gets the sum of row l >> lane_shift<NC>()
template <int NC> __device__ __forceinline__ constexpr int lane_shift() { return NC > 2 ? 3 : NC > 1 ? 4 : 5; }
template <int NC> __device__ __forceinline__ float warp_sums(const float (&acc)[NC], int lane) {
    constexpr int NP = 32 >> lane_shift<NC>();
    float v[NP];
#pragma unroll
    for (int m = 0; m < NP; ++m) v[m] = m < NC ? acc[m < NC ? m : 0] : 0.0f;
    int o = 16;
#pragma unroll
    for (int n = NP / 2; n > 0; n >>= 1, o >>= 1) {
        const bool up = (lane & o) != 0;
#pragma unroll
        for (int m = 0; m < n; ++m) {
            const float keep = up ? v[m + n] : v[m], send = up ? v[m] : v[m + n];
            v[m] = keep + __shfl_xor_sync(0xffffffffu, send, o);
        }
    }
#pragma unroll
    for (int k = 32 / NP / 2; k > 0; k >>= 1) v[0] += __shfl_xor_sync(0xffffffffu, v[0], k);
    return v[0];
}

// The rows of the blk-th block of a matrix: a warp takes R of them.  U: the steps of weights held in registers.  With
// several rows of activations their loads cost more than the weights': R rows of the matrix share them
template <class F, int NC, int R, int W, int U>
__device__ __forceinline__ void trunk_rows(const TrunkX& x, const uint8_t* raw, int N, int blk, float* y) {
    const int lane = threadIdx.x & 31, K = x.K, steps = (K + F::CH - 1) / F::CH, row = (blk * W + (threadIdx.x >> 5)) * R;
    const size_t rb = F::row_bytes(K);
    const uint8_t* rp = raw + (size_t) row * rb;
    typename F::Dec dec[U][R];
    const auto weights = [&](int c0) {
        typename F::Raw rw[U][R];
#pragma unroll
        for (int u = 0; u < U; ++u)
            if (c0 + u < steps && F::on(c0 + u, lane, K)) {
#pragma unroll
                for (int r = 0; r < R; ++r) F::load(rp + (size_t) r * rb, K, c0 + u, lane, rw[u][r]);
            }
#pragma unroll
        for (int u = 0; u < U; ++u)
            if (c0 + u < steps && F::on(c0 + u, lane, K)) {
#pragma unroll
                for (int r = 0; r < R; ++r) F::decode(rw[u][r], lane, dec[u][r]);
            }
    };
    const bool some = row < N;   // (N is a multiple of R)
    if (x.early && blk * W * R < N) ahead(raw + (size_t) (blk * W * R) * rb, (size_t) min(W * R, N - blk * W * R) * rb, threadIdx.x, W * 32);
    if (some) weights(0);
    pdl_enter();   // (the activations come from an earlier kernel, the weights don't)
    if (!some) return;
    float acc[R][NC];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int m = 0; m < NC; ++m) acc[r][m] = 0.0f;
#pragma unroll 1
    for (int c0 = 0;;) {
#pragma unroll
        for (int u = 0; u < U; ++u)
            if (c0 + u < steps && F::on(c0 + u, lane, K)) {
#pragma unroll
                for (int m = 0; m < NC; ++m) {
                    typename F::Xv v;
                    F::loadx(x, m, c0 + u, lane, v);
#pragma unroll
                    for (int r = 0; r < R; ++r) acc[r][m] = F::dot(dec[u][r], v, acc[r][m]);
                }
            }
        c0 += U;
        if (c0 >= steps) break;
        weights(c0);
    }
    constexpr int S = lane_shift<NC>();
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const float v = warp_sums<NC>(acc[r], lane);
        const int m = lane >> S;
        if (m < NC && (lane & ((1 << S) - 1)) == 0) y[(size_t) m * N + row + r] = v;
    }
}
template <class F, int NC, int R, int W, int U>
__global__ void __launch_bounds__(W * 32) k_trunk(const TrunkX x, const uint8_t* raw, int N, float* y) {
    trunk_rows<F, NC, R, W, U>(x, raw, N, blockIdx.x, y);
}

// Several matrices with the same activations in one launch, each block on one of them
struct TrunkPart { const uint8_t* raw; float* y; int N, type, end; };   // (end: the first block past its own; k_trunk_iq's: its groups)
struct TrunkParts { TrunkPart p[TRUNK_MANY]; int n; };
constexpr int MANY_R = 2, MANY_W = 8;
template <int NC>
__global__ void __launch_bounds__(MANY_W * 32) k_trunk_many(const TrunkX x, const __grid_constant__ TrunkParts g) {
    int i = 0, first = 0;
    while (i < g.n - 1 && (int) blockIdx.x >= g.p[i].end) first = g.p[i++].end;
    const uint8_t* raw = g.p[i].raw;
    float* y = g.p[i].y;
    const int N = g.p[i].N, type = g.p[i].type, blk = (int) blockIdx.x - first;
    if (type == 12) trunk_rows<TrunkQ45<false>, NC, MANY_R, MANY_W, 1>(x, raw, N, blk, y);
    else if (type == 13) trunk_rows<TrunkQ45<true>, NC, MANY_R, MANY_W, 1>(x, raw, N, blk, y);
    else if (type == 14) trunk_rows<TrunkQ6, NC, MANY_R, MANY_W, 1>(x, raw, N, blk, y);
    else if (type == 23) trunk_rows<TrunkIQ4, NC, MANY_R, MANY_W, 2>(x, raw, N, blk, y);
    else if (type == 6) trunk_rows<TrunkQ50, NC, MANY_R, MANY_W, 1>(x, raw, N, blk, y);
    else trunk_rows<TrunkQ8, NC, MANY_R, MANY_W, 2>(x, raw, N, blk, y);
}

// The shape of a product's blocks: rows of the matrix a warp takes, warps, steps in registers (the fork's, measured on an
// RTX 5060; Q6_K, Q8_0 and Q5_0 as in the file take Q8_0's)
struct TrunkShape { int R, W, U; };
template <class F> struct TrunkShapes { static constexpr TrunkShape one = {1, 8, 2}, more = {2, 8, 1}; };
template <> struct TrunkShapes<TrunkQ45<false>> { static constexpr TrunkShape one = {1, 4, 2}, more = {4, 4, 1}; };
template <> struct TrunkShapes<TrunkQ6Laid> { static constexpr TrunkShape one = {1, 8, 1}, more = {2, 8, 1}; };
template <> struct TrunkShapes<TrunkIQ4> { static constexpr TrunkShape one = {1, 4, 3}, more = {2, 4, 3}; };

}  // namespace nemo
