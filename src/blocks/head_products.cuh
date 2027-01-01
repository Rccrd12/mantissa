// head_products.cuh - an MLA layer's products by head, y[t][h] = W[h] x[t][h] (its W_kb and W_vb), on a GGUF's own Q8_0
// codes: half the bytes of the FP16 they were turned into, in VRAM and read at every token.
#pragma once

namespace strata::blocks::heads {

// W as pack() lays it out: [n_head][rows][cols] int8 codes, then a FP16 scale for every 32 of them
__host__ __device__ constexpr size_t scales_at(size_t n) { return (n + 255) / 256 * 256; }
constexpr size_t packed_bytes(size_t n) { return scales_at(n) + n / 32 * 2; }
constexpr bool packs(int cols) { return cols > 0 && cols % 32 == 0 && cols <= 512; }
inline void pack(const uint8_t* q8_0, size_t n, uint8_t* out) {
    for (size_t b = 0; b < n / 32; ++b) {   // (a block of the file: its scale, then its codes)
        std::memcpy(out + scales_at(n) + 2 * b, q8_0 + 34 * b, 2);
        std::memcpy(out + 32 * b, q8_0 + 34 * b + 2, 32);
    }
}

constexpr int kRows = 32, kTokens = 4;   // a block's rows, and its tokens at most

__device__ __forceinline__ float code(const uint4& c, int i) {
    const uint32_t v = i < 8 ? (i < 4 ? c.x : c.y) : (i < 12 ? c.z : c.w);
    return (float) (int8_t) (v >> (8 * (i & 3)));
}

// Block (h * nb + b, g): rows kRows b on of head h, for tokens NT g on (NT of them read a row once).  A row's cols go 16 to
// a thread, PW threads a row, 32 / PW rows a warp at once: every weight of a thread is asked for before the first is
// used.  With turn (tab: k_angles' table) n_head more blocks turn the head's rope part in place, turn[t][h][rope], as k_rope.
template <int NT, int PW>
__global__ void k_by_head(const float* __restrict__ x, size_t x_tok, size_t x_head, const uint8_t* __restrict__ w, int rows,
                          int cols, float* __restrict__ y, size_t y_tok, size_t y_head, int H, int T, float* __restrict__ turn,
                          int rope, const double2* __restrict__ tab, int neox) {
    STRATA_PDL_WEIGHTS_FIRST();
    constexpr int RW = 32 / PW, U = kRows / (8 * RW);
    const int nb = (rows + kRows - 1) / kRows, tid = threadIdx.x, t0 = blockIdx.y * NT;
    const bool turns = (int) blockIdx.x >= H * nb;
    const int h = blockIdx.x / nb, r0 = blockIdx.x % nb * kRows, lane = tid & 31, k = lane & (PW - 1);
    const int first = r0 + (tid >> 5) * RW + lane / PW;   // this thread's rows: first + 8 RW u
    const bool on = 16 * k < cols;
    const uint4* codes = reinterpret_cast<const uint4*>(w);
    const uint16_t* scales = reinterpret_cast<const uint16_t*>(w + scales_at((size_t) H * rows * cols));
    const uint4 none = {0u, 0u, 0u, 0u};
    uint4 c[U];
    uint16_t d[U];
#pragma unroll
    for (int u = 0; u < U; ++u) {   // (while the kernel before this one ends)
        const int r = first + 8 * RW * u;
        const size_t at = ((size_t) h * rows + r) * (cols / 16) + k;
        const bool ok = !turns && on && r < rows;
        c[u] = ok ? kernels::pdl::early(codes + at) : none;
        d[u] = ok ? kernels::pdl::early(scales + at / 2) : (uint16_t) 0;
    }
    STRATA_PDL_ENTRY();
    if (turns) {
        const int h = blockIdx.x - H * nb, half = rope / 2;
        for (int j = tid; j < half * NT; j += blockDim.x) {
            const int i = j % half, t = t0 + j / half;
            if (t >= T) break;
            float* p = turn + t * x_tok + h * x_head;
            const double cs = tab[(size_t) t * half + i].x, sn = tab[(size_t) t * half + i].y;
            const int a = neox ? i : 2 * i, b = neox ? i + half : 2 * i + 1;
            const float x0 = p[a], x1 = p[b];
            p[a] = (float) (x0 * cs - x1 * sn);
            p[b] = (float) (x0 * sn + x1 * cs);
        }
        return;
    }
    const float4 zero = {0.0f, 0.0f, 0.0f, 0.0f};
    float4 xs[NT][4];
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
        for (int j = 0; j < 4; ++j)
            xs[t][j] = on && t0 + t < T ? reinterpret_cast<const float4*>(x + (t0 + t) * x_tok + h * x_head)[4 * k + j] : zero;
#pragma unroll
    for (int u = 0; u < U; ++u) {
        const int r = first + 8 * RW * u;
        const float scale = __half2float(*reinterpret_cast<const __half*>(&d[u]));
        float v[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) v[i] = code(c[u], i);
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            float s = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j)
                s += v[4 * j] * xs[t][j].x + v[4 * j + 1] * xs[t][j].y + v[4 * j + 2] * xs[t][j].z + v[4 * j + 3] * xs[t][j].w;
            s *= scale;
#pragma unroll
            for (int o = PW / 2; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
            if (k == 0 && r < rows && t0 + t < T) y[(t0 + t) * y_tok + h * y_head + r] = s;
        }
    }
}

// n packed values as FP16, for the products of a prompt's tokens (cuBLAS)
__global__ void k_unpack(const uint8_t* __restrict__ w, size_t n, __half* __restrict__ out) {
    const __half* scales = reinterpret_cast<const __half*>(w + scales_at(n));
    for (size_t p = blockIdx.x * (size_t) blockDim.x + threadIdx.x; p < n / 16; p += (size_t) gridDim.x * blockDim.x) {
        const uint4 c = reinterpret_cast<const uint4*>(w)[p];
        const float d = __half2float(scales[p / 2]);
#pragma unroll
        for (int i = 0; i < 16; ++i) out[16 * p + i] = __float2half(d * code(c, i));
    }
}

}  // namespace strata::blocks::heads
