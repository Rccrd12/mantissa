// src/kernels/cuda/kv_nvfp4.cu - see include/strata/kernels/kv_nvfp4.hpp. NVFP4 KV: append and gather.
#include "strata/kernels/kv_nvfp4.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "nvfp4.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

constexpr int HD = 256;
constexpr int ROW = (int) kv_nvfp4_bytes_per_head(HD);   // 144
static_assert(ROW == 144, "an NVFP4 row of 256 values is 144 bytes, as a q4_0 one");

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "kv_nvfp4: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

// One row (256 values) in one warp: lane l holds values [8l, 8l + 8), half of block l / 2, whose scale the lane
// pair shares. Returns the lane's four code bytes and (in `s`) the block's scale code.
__device__ __forceinline__ uint32_t encode_lane(const float* __restrict__ src, int lane, uint8_t& s) {
    float x[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) x[k] = src[lane * 8 + k];
    s = nvfp4::scale_code(nvfp4::pair_amax(x));
    return nvfp4::encode8(x, s);
}

__device__ __forceinline__ void store_lane(uint8_t* pool, long long row, int lane, uint32_t w, uint8_t s) {
    uint8_t* r = pool + row * ROW;
    *reinterpret_cast<uint32_t*>(r + lane * 4) = w;
    if ((lane & 1) == 0) r[HD / 2 + lane / 2] = s;
}

// One block = one KV head's K (blockIdx.y = 0) or V (1) row of the cell at step[kStepPos]; 32 threads. KV
// streaming: the VRAM page only if the block is resident (table >= 0), the host copy always (identity layout).
__global__ void kv_append_nvfp4_kernel(uint8_t* __restrict__ k_q4, uint8_t* __restrict__ v_q4,
                                       const int32_t* __restrict__ table, const int32_t* __restrict__ step,
                                       const float* __restrict__ kcur, const float* __restrict__ vcur, int kv_heads,
                                       int page_size, KvHostPools host) {
    STRATA_PDL_ENTRY();
    const long long pos = (long long) __ldg(step + kStepPos);
    const int h = blockIdx.x, lane = threadIdx.x;
    const bool is_v = blockIdx.y == 1;
    uint8_t s;
    const uint32_t w = encode_lane((is_v ? vcur : kcur) + h * HD, lane, s);
    const long long page = (long long) table[pos / page_size];
    if (page >= 0) store_lane(is_v ? v_q4 : k_q4, (page * kv_heads + h) * page_size + (pos % page_size), lane, w, s);
    if (host.k_q4 != nullptr)
        store_lane(is_v ? host.v_q4 : host.k_q4, ((pos / page_size) * kv_heads + h) * page_size + (pos % page_size),
                   lane, w, s);
}

// The prompt path: grid (T, kv_heads, 2: K and V); also into the staging pool (identity layout) when given.
__global__ void kv_append_nvfp4_batch_kernel(uint8_t* __restrict__ k_q4, uint8_t* __restrict__ v_q4,
                                             const int32_t* __restrict__ table, int64_t pos0,
                                             const float* __restrict__ K, const float* __restrict__ V, int kv_heads,
                                             int page_size, KvHostPools host, KvHostPools stage) {
    STRATA_PDL_ENTRY();
    const long long t = blockIdx.x;
    const long long pos = pos0 + t;
    const int h = blockIdx.y, lane = threadIdx.x;
    const bool is_v = blockIdx.z == 1;
    uint8_t s;
    const uint32_t w = encode_lane((is_v ? V : K) + (t * kv_heads + h) * HD, lane, s);
    const long long page = (long long) table[pos / page_size];
    const long long row_id = ((pos / page_size) * kv_heads + h) * page_size + (pos % page_size);
    if (page >= 0) store_lane(is_v ? v_q4 : k_q4, (page * kv_heads + h) * page_size + (pos % page_size), lane, w, s);
    if (host.k_q4 != nullptr) store_lane(is_v ? host.v_q4 : host.k_q4, row_id, lane, w, s);
    if (stage.k_q4 != nullptr) store_lane(is_v ? stage.v_q4 : stage.k_q4, row_id, lane, w, s);
}

// Gather step[kStepWidth] cells into FP16 scratch: one warp per (id, kv head) row, 8 values a lane, K and V.
__global__ void kv_gather_nvfp4_kernel(const uint8_t* __restrict__ k_q4, const uint8_t* __restrict__ v_q4,
                                       const int32_t* __restrict__ table, const int32_t* __restrict__ ids,
                                       const int32_t* __restrict__ step, int kv_heads, int page_size,
                                       uint16_t* __restrict__ k_scratch, uint16_t* __restrict__ v_scratch) {
    STRATA_PDL_ENTRY();
    const long long n_rows = (long long) __ldg(step + kStepWidth) * kv_heads;
    const long long r = (long long) blockIdx.x * blockDim.y + threadIdx.y;
    if (r >= n_rows) return;
    const int lane = threadIdx.x;
    const long long id = r / kv_heads;
    const int h = (int) (r % kv_heads);
    const int cell = ids[id];
    const long long page = (long long) table[cell / page_size];
    const long long row = (page * kv_heads + h) * page_size + (cell % page_size);
#pragma unroll
    for (int side = 0; side < 2; ++side) {
        const uint8_t* src = (side ? v_q4 : k_q4) + row * ROW;
        float v[8];
        nvfp4::decode8(*reinterpret_cast<const uint32_t*>(src + lane * 4), nvfp4::scale_value(src[HD / 2 + lane / 2]), v);
        uint32_t* dst = reinterpret_cast<uint32_t*>((side ? v_scratch : k_scratch) + (id * kv_heads + h) * HD + lane * 8);
#pragma unroll
        for (int k = 0; k < 4; ++k)
            dst[k] = (uint32_t) f16_from_f32(v[2 * k]) | ((uint32_t) f16_from_f32(v[2 * k + 1]) << 16);
    }
}

__global__ void native_probe_kernel(int* out) { *out = STRATA_NVFP4_NATIVE; }

void need_256(const QsaShapes& s, const char* what) {
    if (s.head_dim != HD) {
        std::fprintf(stderr, "%s: head_dim must be 256\n", what);
        std::exit(1);
    }
}

}  // namespace

bool kv_nvfp4_rotate_env() {
    static const bool on = [] {
        const char* e = std::getenv("MANTISSA_KV_NVFP4_ROTATE");
        return e != nullptr && e[0] != '\0' && e[0] != '0';
    }();
    return on;
}

void kv_append_nvfp4_step(uint8_t* k_q4, uint8_t* v_q4, const int32_t* page_table, const int32_t* step,
                          const float* kcur, const float* vcur, const QsaShapes& s, void* stream,
                          const KvHostPools* host) {
    need_256(s, "kv_append_nvfp4");
    strata::kernels::pdl::launch(kv_append_nvfp4_kernel, dim3((unsigned) s.n_head_kv, 2), 32, 0, (cudaStream_t) stream,
                                 k_q4, v_q4, page_table, step, kcur, vcur, (int) s.n_head_kv, (int) s.page_size,
                                 host ? *host : KvHostPools{});
    check("kv_append_nvfp4 launch");
}

void kv_append_nvfp4(uint8_t* k_q4, uint8_t* v_q4, const int32_t* page_table, int64_t pos0, int64_t T,
                     const float* K, const float* V, const QsaShapes& s, void* stream, const KvHostPools* host,
                     const KvHostPools* stage) {
    if (T <= 0) return;
    need_256(s, "kv_append_nvfp4");
    const dim3 grid((unsigned) T, (unsigned) s.n_head_kv, 2);
    strata::kernels::pdl::launch(kv_append_nvfp4_batch_kernel, grid, 32, 0, (cudaStream_t) stream, k_q4, v_q4,
                                 page_table, pos0, K, V, (int) s.n_head_kv, (int) s.page_size,
                                 host ? *host : KvHostPools{}, stage ? *stage : KvHostPools{});
    check("kv_append_nvfp4 batch launch");
}

void kv_gather_nvfp4_step(const uint8_t* k_q4, const uint8_t* v_q4, const int32_t* page_table, const int32_t* ids,
                          const int32_t* step, int64_t max_ids, const QsaShapes& s, uint16_t* k_scratch,
                          uint16_t* v_scratch, void* stream) {
    if (max_ids <= 0) return;
    need_256(s, "kv_gather_nvfp4");
    const int rows_per_block = 4;
    const int64_t rows = max_ids * s.n_head_kv;
    const unsigned blocks = (unsigned) ((rows + rows_per_block - 1) / rows_per_block);
    strata::kernels::pdl::launch(kv_gather_nvfp4_kernel, dim3(blocks), dim3(32, rows_per_block), 0,
                                 (cudaStream_t) stream, k_q4, v_q4, page_table, ids, step, (int) s.n_head_kv,
                                 (int) s.page_size, k_scratch, v_scratch);
    check("kv_gather_nvfp4 launch");
}

bool kv_nvfp4_native() {
    int* d = nullptr;
    int h = 0;
    if (cudaMalloc(&d, sizeof(int)) != cudaSuccess) { cudaGetLastError(); return false; }
    native_probe_kernel<<<1, 1>>>(d);
    const bool ok = cudaMemcpy(&h, d, sizeof(int), cudaMemcpyDeviceToHost) == cudaSuccess;
    cudaFree(d);
    cudaGetLastError();
    return ok && h != 0;
}

}  // namespace strata::kernels
