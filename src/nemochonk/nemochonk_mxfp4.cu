// MXFP4 dequantization and routed-expert matvec HIP kernels for NemoChonk.
//
// MXFP4 block format (ggml MIT, QK_MXFP4 = 32, 17 bytes/block):
//   uint8_t e;       // E8M0 shared exponent (scale = e8m0_to_fp32_half(e))
//   uint8_t qs[16];  // split layout: low nibble -> [0..15], high nibble -> [16..31]
//   e2m1 doubled lookup table: {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12}
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <cstdint>

#include "talus_nemochonk_kernels.h"

namespace {

constexpr int WS = 32;
constexpr int QK_MXFP4 = 32;
constexpr int MXFP4_BLOCK_BYTES = 17;

__constant__ int8_t c_mxfp4_lut[16] = {
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12
};

inline int last() { return static_cast<int>(hipGetLastError()); }
inline hipStream_t S(void* s) { return reinterpret_cast<hipStream_t>(s); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, WS);
    return v;
}

__device__ __forceinline__ float e8m0_to_fp32_half(uint8_t x) {
    uint32_t bits = (x < 2) ? (0x00200000u << x) : (static_cast<uint32_t>(x - 1) << 23);
    return __uint_as_float(bits);
}

__global__ void k_dequant_mxfp4_f32(const uint8_t* __restrict__ src, float* __restrict__ dst,
                                    int64_t total_blocks) {
    const int64_t ib = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (ib >= total_blocks) return;
    const uint8_t* b = src + ib * MXFP4_BLOCK_BYTES;
    const float d = e8m0_to_fp32_half(b[0]);
    float* out = dst + ib * QK_MXFP4;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const uint8_t q = b[1 + j];
        out[j]      = static_cast<float>(c_mxfp4_lut[q & 0x0F]) * d;
        out[j + 16] = static_cast<float>(c_mxfp4_lut[q >> 4])   * d;
    }
}

__global__ void k_dequant_mxfp4_f16(const uint8_t* __restrict__ src, __half* __restrict__ dst,
                                    int64_t total_blocks) {
    const int64_t ib = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (ib >= total_blocks) return;
    const uint8_t* b = src + ib * MXFP4_BLOCK_BYTES;
    const float d = e8m0_to_fp32_half(b[0]);
    __half* out = dst + ib * QK_MXFP4;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const uint8_t q = b[1 + j];
        out[j]      = __float2half(static_cast<float>(c_mxfp4_lut[q & 0x0F]) * d);
        out[j + 16] = __float2half(static_cast<float>(c_mxfp4_lut[q >> 4])   * d);
    }
}

// Grid: (ceil(n_out / 4), T * k)
// Block: 128 threads = 4 warps (each warp computes 1 output row for 1 routing entry)
__global__ void k_mxfp4_ids_matvec(const uint8_t* __restrict__ W, size_t expert_bytes,
                                   const int32_t* __restrict__ ids, int k,
                                   const float* __restrict__ x, int x_per_id,
                                   float* __restrict__ y, int n_in, int n_out) {
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * 4 + warp_in_block;
    if (r >= n_out) return;

    const int idx = blockIdx.y;
    const int e = ids[idx];
    const int nb = n_in / QK_MXFP4;
    const size_t row_bytes = static_cast<size_t>(nb) * MXFP4_BLOCK_BYTES;
    const uint8_t* row = W + static_cast<size_t>(e) * expert_bytes + static_cast<size_t>(r) * row_bytes;
    const float* x_row = x + static_cast<size_t>(x_per_id ? idx : (idx / k)) * n_in;

    float acc = 0.0f;
    for (int ib = lane; ib < nb; ib += 32) {
        const uint8_t* b = row + static_cast<size_t>(ib) * MXFP4_BLOCK_BYTES;
        const float d = e8m0_to_fp32_half(b[0]);
        const float* xb = x_row + ib * QK_MXFP4;
        float bsum = 0.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint8_t q = b[1 + j];
            bsum = fmaf(static_cast<float>(c_mxfp4_lut[q & 0x0F]), xb[j], bsum);
            bsum = fmaf(static_cast<float>(c_mxfp4_lut[q >> 4]),   xb[j + 16], bsum);
        }
        acc = fmaf(d, bsum, acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        y[static_cast<size_t>(idx) * n_out + r] = acc;
    }
}

}  // namespace

extern "C" {

int tkn_dequant_mxfp4_f32(const void* src, float* dst, int n_rows, int n_cols, void* stream) {
    if (n_rows <= 0 || n_cols <= 0) return 0;
    if ((n_cols % QK_MXFP4) != 0) return static_cast<int>(hipErrorInvalidValue);
    const int64_t total_blocks = static_cast<int64_t>(n_rows) * (n_cols / QK_MXFP4);
    k_dequant_mxfp4_f32<<<(total_blocks + 255) / 256, 256, 0, S(stream)>>>(
        static_cast<const uint8_t*>(src), dst, total_blocks);
    return last();
}

int tkn_dequant_mxfp4_f16(const void* src, void* dst_f16, int n_rows, int n_cols, void* stream) {
    if (n_rows <= 0 || n_cols <= 0) return 0;
    if ((n_cols % QK_MXFP4) != 0) return static_cast<int>(hipErrorInvalidValue);
    const int64_t total_blocks = static_cast<int64_t>(n_rows) * (n_cols / QK_MXFP4);
    k_dequant_mxfp4_f16<<<(total_blocks + 255) / 256, 256, 0, S(stream)>>>(
        static_cast<const uint8_t*>(src), static_cast<__half*>(dst_f16), total_blocks);
    return last();
}

int tkn_mxfp4_ids_matvec(const void* W, size_t expert_bytes, const int32_t* ids,
                         int T, int k, const float* x, int x_per_id,
                         float* y, int n_in, int n_out, void* stream) {
    if (T <= 0 || k <= 0 || n_in <= 0 || n_out <= 0) return 0;
    if ((n_in % QK_MXFP4) != 0) return static_cast<int>(hipErrorInvalidValue);
    const dim3 grid((n_out + 3) / 4, T * k, 1);
    k_mxfp4_ids_matvec<<<grid, 128, 0, S(stream)>>>(
        static_cast<const uint8_t*>(W), expert_bytes, ids, k, x, x_per_id, y, n_in, n_out);
    return last();
}

}  // extern "C"
