#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace talus::npu {
namespace {

constexpr int kThreads = 256;
constexpr int kNpuTileM = 128;
constexpr int kNpuTileK = 64;
constexpr int kNpuTileN = 128;
constexpr int kNpuTileRowsC = 4 * kNpuTileM;  // 512

struct Q8_0Block {
    __half d;
    std::int8_t qs[32];
};
static_assert(sizeof(Q8_0Block) == 34);

__device__ __forceinline__ float SiluF(float x) {
    return x / (1.0f + __expf(-x));
}

// Saturate SwiGLU outputs before FP16 conversion (matching hf_sat in prefill/kernels.cu):
// massive activations past +-65504 would otherwise become +-inf in FP16 and NaN in the
// down projection, while existing NaNs stay NaN rather than being masked.
__device__ __forceinline__ float ClampF16Sat(float f) {
    return isnan(f) ? f : fminf(fmaxf(f, -65504.0f), 65504.0f);
}

// Encodes 8 floats into 9-byte v8bfp16ebs8: [exp_byte, int8 q0..q7].
// Decoded value is q * 2^(exp - 127) / 64 = q * 2^(exp - 133).
// Checks whether bumping exp by +1 avoids positive saturation clipping in [1.984375, 2.0)*2^(e-127)
// and improves L2 reconstruction error over the 8-element group.
template <bool kCheckBump = true>
__device__ __forceinline__ void NpuEncodeGroupPacked(const float* v, std::uint32_t& u0,
                                                     std::uint32_t& u1, std::uint32_t& u2) {
    unsigned max_exp = 0;
    float max_pos = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        max_exp = max(max_exp, (__float_as_uint(v[i]) >> 23) & 0xFFu);
        max_pos = fmaxf(max_pos, v[i]);
    }
    if constexpr (kCheckBump) {
        if (max_exp >= 7 && max_exp < 255) {
            const float step0 = __uint_as_float((max_exp - 6u) << 23);  // 2^(max_exp - 133)
            if (max_pos >= 127.5f * step0) {
                const float inv0 = __uint_as_float((260u - max_exp) << 23);
                const float inv1 = inv0 * 0.5f;
                const float step1 = step0 * 2.0f;
                float err0 = 0.0f, err1 = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float q0 = fminf(127.0f, fmaxf(-128.0f, rintf(v[i] * inv0)));
                    const float q1 = fminf(127.0f, fmaxf(-128.0f, rintf(v[i] * inv1)));
                    const float d0 = v[i] - q0 * step0;
                    const float d1 = v[i] - q1 * step1;
                    err0 += d0 * d0;
                    err1 += d1 * d1;
                }
                if (err1 < err0) {
                    max_exp += 1u;
                }
            }
        }
    }
    const float inv = __uint_as_float(max_exp >= 7 ? (260u - max_exp) << 23 : 0u);
    std::uint32_t qb[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float q = fminf(127.0f, fmaxf(-128.0f, rintf(v[i] * inv)));
        qb[i] = static_cast<std::uint32_t>(static_cast<std::uint8_t>(static_cast<std::int8_t>(q)));
    }
    u0 = (max_exp & 0xFFu) | (qb[0] << 8) | (qb[1] << 16) | (qb[2] << 24);
    u1 = qb[3] | (qb[4] << 8) | (qb[5] << 16) | (qb[6] << 24);
    u2 = qb[7];
}

// Extracts 4 packed bytes at byte offset `w * 4` from stride-3 `uint32_t` LDS group slots
// (`p[g * 3 + 0] = bytes 0..3`, `p[g * 3 + 1] = bytes 4..7`, `p[g * 3 + 2] = byte 8`).
__device__ __forceinline__ std::uint32_t ReadPackedGroupU32(const std::uint32_t* p, std::uint32_t w) {
    const std::uint32_t bo = w * 4u;
    const std::uint32_t g0 = bo / 9u;
    const std::uint32_t r0 = bo % 9u;
    const std::uint32_t* gp = p + g0 * 3u;
    if (r0 == 0u) return gp[0];
    if (r0 < 4u) return (gp[0] >> (r0 * 8u)) | (gp[1] << (32u - r0 * 8u));
    if (r0 == 4u) return gp[1];
    if (r0 == 5u) return (gp[1] >> 8) | (gp[2] << 24);
    if (r0 == 6u) return (gp[1] >> 16) | (gp[2] << 16) | (gp[3] << 24);
    if (r0 == 7u) return (gp[1] >> 24) | (gp[2] << 8) | (gp[3] << 16);
    return gp[2] | (gp[3] << 8);
}

__device__ __forceinline__ void StorePackedGroupsU4(const std::uint32_t* lds_packed, std::uint8_t* out,
                                                    std::uint32_t n_groups, std::uint32_t t,
                                                    std::uint32_t block_threads) {
    const std::uint32_t total_bytes = n_groups * 9u;
    const std::uint32_t n_u4 = total_bytes / 16u;
    uint4* dst = reinterpret_cast<uint4*>(out);
    for (std::uint32_t i = t; i < n_u4; i += block_threads) {
        const std::uint32_t w0 = i * 4u;
        dst[i] = make_uint4(
            ReadPackedGroupU32(lds_packed, w0 + 0u),
            ReadPackedGroupU32(lds_packed, w0 + 1u),
            ReadPackedGroupU32(lds_packed, w0 + 2u),
            ReadPackedGroupU32(lds_packed, w0 + 3u));
    }
}

template <int TM, bool BF16>
__global__ void __launch_bounds__(256)
NpuEncodeActivationsKernel(const std::uint16_t* __restrict__ x, const std::int32_t* __restrict__ row_indices,
                           std::uint8_t* __restrict__ out, std::uint32_t valid_tokens, std::uint32_t k_slice,
                           std::uint32_t k_offset, std::uint32_t k_valid, std::size_t ldx) {
    static_assert(TM == 128 || TM == 64 || TM == 32 || TM == 16);
    constexpr int kIters = TM >= 32 ? (TM / 32) : 1;  // 4 for 128, 2 for 64, 1 for 32/16
    constexpr std::uint32_t kGroupsPerTile = TM * kNpuTileK / 8;
    __shared__ __align__(16) std::uint16_t tile[TM * kNpuTileK];
    __shared__ __align__(16) std::uint32_t lds_packed[kGroupsPerTile * 3];
    const std::uint32_t tiles_k = k_slice / kNpuTileK;
    const std::uint32_t tile_row = blockIdx.x / tiles_k;
    const std::uint32_t tile_col = blockIdx.x % tiles_k;
    const std::uint32_t t = threadIdx.x;

#pragma unroll
    for (int j = 0; j < kIters; ++j) {
        const std::uint32_t row = (t >> 3) + 32 * j;
        if constexpr (TM < 32) {
            if (row >= TM) continue;
        }
        const std::uint32_t vec = t & 7;
        const std::uint32_t col = tile_col * kNpuTileK + vec * 8;
        const std::uint32_t global_row = tile_row * TM + row;
        uint4 raw = make_uint4(0, 0, 0, 0);
        if (global_row < valid_tokens && k_offset + col + 8 <= k_valid) {
            const std::uint32_t src_row =
                row_indices ? static_cast<std::uint32_t>(row_indices[global_row]) : global_row;
            raw = *reinterpret_cast<const uint4*>(
                &x[static_cast<std::size_t>(src_row) * ldx + k_offset + col]);
        }
        *reinterpret_cast<uint4*>(&tile[row * kNpuTileK + vec * 8]) = raw;
    }
    __syncthreads();

#pragma unroll
    for (int j = 0; j < kIters; ++j) {
        const std::uint32_t gi = t + 256 * j;
        if constexpr (TM < 32) {
            if (gi >= kGroupsPerTile) continue;
        }
        const std::uint32_t rib = gi & 7;
        const std::uint32_t block = (gi >> 3) & 1;
        const std::uint32_t sc = (gi >> 4) & 7;
        const std::uint32_t sr = gi >> 7;
        const std::uint32_t row = sr * 16 + block * 8 + rib;
        const uint4 raw = *reinterpret_cast<const uint4*>(&tile[row * kNpuTileK + sc * 8]);
        const std::uint16_t* u = reinterpret_cast<const std::uint16_t*>(&raw);
        float v[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if constexpr (BF16) {
                v[i] = __uint_as_float(static_cast<std::uint32_t>(u[i]) << 16);
            } else {
                v[i] = __half2float(reinterpret_cast<const __half*>(u)[i]);
            }
        }
        std::uint32_t u0, u1, u2;
        NpuEncodeGroupPacked<false>(v, u0, u1, u2);
        lds_packed[gi * 3u + 0u] = u0;
        lds_packed[gi * 3u + 1u] = u1;
        lds_packed[gi * 3u + 2u] = u2;
    }
    __syncthreads();

    StorePackedGroupsU4(
        lds_packed,
        out + static_cast<std::size_t>(blockIdx.x) * (kGroupsPerTile * 9u),
        kGroupsPerTile, t, 256u);
}

__device__ __forceinline__ void DecodeBCoords(std::size_t g, std::uint32_t k_slice, std::uint32_t k_offset,
                                              std::uint32_t tile_n, std::uint32_t& kk, std::uint32_t& nn) {
    const std::uint32_t groups_per_tile = kNpuTileK * tile_n / 8u;
    const std::size_t tile = g / groups_per_tile;
    const std::uint32_t gi = static_cast<std::uint32_t>(g % groups_per_tile);
    const std::uint32_t tiles_k = k_slice / kNpuTileK;
    const std::uint32_t tile_col = static_cast<std::uint32_t>(tile / tiles_k);
    const std::uint32_t tile_row = static_cast<std::uint32_t>(tile % tiles_k);
    const std::uint32_t cib = gi & 7;
    const std::uint32_t block = (gi >> 3) & 1;
    const std::uint32_t sr = (gi >> 4) & 7;
    const std::uint32_t sc2 = gi >> 7;
    kk = k_offset + tile_row * kNpuTileK + sr * 8;
    nn = tile_col * tile_n + (sc2 * 2 + block) * 8 + cib;
}

__global__ void __launch_bounds__(256)
NpuEncodeWeightsQ8Kernel(const Q8_0Block* __restrict__ w, std::uint8_t* __restrict__ out,
                         std::uint32_t row0, std::uint32_t cols, std::uint32_t valid_cols,
                         std::uint32_t k_slice, std::uint32_t k_offset,
                         std::uint32_t k_valid, std::uint32_t k_total, std::uint32_t tile_n) {
    __shared__ __align__(16) std::uint32_t lds_packed[256 * 3];
    const std::size_t g_base = std::size_t{blockIdx.x} * 256u;
    const std::size_t total = std::size_t{k_slice} * cols / 8;
    const std::uint32_t t = threadIdx.x;
    const std::size_t g = g_base + t;
    std::uint32_t u0 = 0, u1 = 0, u2 = 0;
    if (g < total) {
        std::uint32_t kk = 0, nn = 0;
        DecodeBCoords(g, k_slice, k_offset, tile_n, kk, nn);
        float v[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (nn < valid_cols && kk + 8 <= k_valid) {
            const Q8_0Block& b = w[static_cast<std::size_t>(row0 + nn) * (k_total / 32) + kk / 32];
            const float scale = __half2float(b.d);
#pragma unroll
            for (int i = 0; i < 8; ++i) v[i] = scale * static_cast<float>(b.qs[(kk % 32) + i]);
        }
        NpuEncodeGroupPacked<true>(v, u0, u1, u2);
    }
    lds_packed[t * 3u + 0u] = u0;
    lds_packed[t * 3u + 1u] = u1;
    lds_packed[t * 3u + 2u] = u2;
    __syncthreads();
    const std::uint32_t n_grp = static_cast<std::uint32_t>(min(std::size_t{256}, total - g_base));
    if ((n_grp * 9u) % 16u == 0u) {
        StorePackedGroupsU4(lds_packed, out + g_base * 9u, n_grp, t, 256u);
    } else if (t < n_grp) {
        std::uint8_t* dst = out + (g_base + t) * 9u;
        dst[0] = static_cast<std::uint8_t>(u0 & 0xFFu);
        dst[1] = static_cast<std::uint8_t>((u0 >> 8) & 0xFFu);
        dst[2] = static_cast<std::uint8_t>((u0 >> 16) & 0xFFu);
        dst[3] = static_cast<std::uint8_t>((u0 >> 24) & 0xFFu);
        dst[4] = static_cast<std::uint8_t>(u1 & 0xFFu);
        dst[5] = static_cast<std::uint8_t>((u1 >> 8) & 0xFFu);
        dst[6] = static_cast<std::uint8_t>((u1 >> 16) & 0xFFu);
        dst[7] = static_cast<std::uint8_t>((u1 >> 24) & 0xFFu);
        dst[8] = static_cast<std::uint8_t>(u2 & 0xFFu);
    }
}

__global__ void __launch_bounds__(256)
NpuEncodeWeightsQ8PairKernel(const Q8_0Block* __restrict__ wa,
                             const Q8_0Block* __restrict__ wb,
                             std::uint8_t* __restrict__ out,
                             std::uint32_t cols, std::uint32_t valid_cols,
                             std::uint32_t k_slice, std::uint32_t k_offset,
                             std::uint32_t k_valid, std::uint32_t k_total, std::uint32_t tile_n) {
    __shared__ __align__(16) std::uint32_t lds_packed[256 * 3];
    const std::size_t g_base = std::size_t{blockIdx.x} * 256u;
    const std::size_t total = std::size_t{k_slice} * cols / 8;
    const std::uint32_t t = threadIdx.x;
    const std::size_t g = g_base + t;
    std::uint32_t u0 = 0, u1 = 0, u2 = 0;
    if (g < total) {
        std::uint32_t kk = 0, nn = 0;
        DecodeBCoords(g, k_slice, k_offset, tile_n, kk, nn);
        float v[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (kk + 8 <= k_valid) {
            const Q8_0Block* src = nullptr;
            std::uint32_t r = 0;
            if (nn < valid_cols) {
                src = wa;
                r = nn;
            } else if (nn < 2 * valid_cols) {
                src = wb;
                r = nn - valid_cols;
            }
            if (src != nullptr) {
                const Q8_0Block& b = src[static_cast<std::size_t>(r) * (k_total / 32) + kk / 32];
                const float scale = __half2float(b.d);
#pragma unroll
                for (int i = 0; i < 8; ++i) v[i] = scale * static_cast<float>(b.qs[(kk % 32) + i]);
            }
        }
        NpuEncodeGroupPacked<true>(v, u0, u1, u2);
    }
    lds_packed[t * 3u + 0u] = u0;
    lds_packed[t * 3u + 1u] = u1;
    lds_packed[t * 3u + 2u] = u2;
    __syncthreads();
    const std::uint32_t n_grp = static_cast<std::uint32_t>(min(std::size_t{256}, total - g_base));
    if ((n_grp * 9u) % 16u == 0u) {
        StorePackedGroupsU4(lds_packed, out + g_base * 9u, n_grp, t, 256u);
    } else if (t < n_grp) {
        std::uint8_t* dst = out + (g_base + t) * 9u;
        dst[0] = static_cast<std::uint8_t>(u0 & 0xFFu);
        dst[1] = static_cast<std::uint8_t>((u0 >> 8) & 0xFFu);
        dst[2] = static_cast<std::uint8_t>((u0 >> 16) & 0xFFu);
        dst[3] = static_cast<std::uint8_t>((u0 >> 24) & 0xFFu);
        dst[4] = static_cast<std::uint8_t>(u1 & 0xFFu);
        dst[5] = static_cast<std::uint8_t>((u1 >> 8) & 0xFFu);
        dst[6] = static_cast<std::uint8_t>((u1 >> 16) & 0xFFu);
        dst[7] = static_cast<std::uint8_t>((u1 >> 24) & 0xFFu);
        dst[8] = static_cast<std::uint8_t>(u2 & 0xFFu);
    }
}

__global__ void __launch_bounds__(256)
NpuEncodeWeightsF16Kernel(const __half* __restrict__ w, std::uint8_t* __restrict__ out,
                          std::uint32_t row0, std::uint32_t cols, std::uint32_t valid_cols,
                          std::uint32_t k_slice, std::uint32_t k_offset,
                          std::uint32_t k_valid, std::uint32_t k_total, std::uint32_t tile_n) {
    __shared__ __align__(16) std::uint32_t lds_packed[256 * 3];
    const std::size_t g_base = std::size_t{blockIdx.x} * 256u;
    const std::size_t total = std::size_t{k_slice} * cols / 8;
    const std::uint32_t t = threadIdx.x;
    const std::size_t g = g_base + t;
    std::uint32_t u0 = 0, u1 = 0, u2 = 0;
    if (g < total) {
        std::uint32_t kk = 0, nn = 0;
        DecodeBCoords(g, k_slice, k_offset, tile_n, kk, nn);
        float v[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (nn < valid_cols && kk + 8 <= k_valid) {
            const __half* row = w + static_cast<std::size_t>(row0 + nn) * k_total + kk;
#pragma unroll
            for (int i = 0; i < 8; ++i) v[i] = __half2float(row[i]);
        }
        NpuEncodeGroupPacked<true>(v, u0, u1, u2);
    }
    lds_packed[t * 3u + 0u] = u0;
    lds_packed[t * 3u + 1u] = u1;
    lds_packed[t * 3u + 2u] = u2;
    __syncthreads();
    const std::uint32_t n_grp = static_cast<std::uint32_t>(min(std::size_t{256}, total - g_base));
    if ((n_grp * 9u) % 16u == 0u) {
        StorePackedGroupsU4(lds_packed, out + g_base * 9u, n_grp, t, 256u);
    } else if (t < n_grp) {
        std::uint8_t* dst = out + (g_base + t) * 9u;
        dst[0] = static_cast<std::uint8_t>(u0 & 0xFFu);
        dst[1] = static_cast<std::uint8_t>((u0 >> 8) & 0xFFu);
        dst[2] = static_cast<std::uint8_t>((u0 >> 16) & 0xFFu);
        dst[3] = static_cast<std::uint8_t>((u0 >> 24) & 0xFFu);
        dst[4] = static_cast<std::uint8_t>(u1 & 0xFFu);
        dst[5] = static_cast<std::uint8_t>((u1 >> 8) & 0xFFu);
        dst[6] = static_cast<std::uint8_t>((u1 >> 16) & 0xFFu);
        dst[7] = static_cast<std::uint8_t>((u1 >> 24) & 0xFFu);
        dst[8] = static_cast<std::uint8_t>(u2 & 0xFFu);
    }
}

__global__ void __launch_bounds__(256)
NpuEncodeWeightsF16PairKernel(const __half* __restrict__ wa, const __half* __restrict__ wb,
                              std::uint8_t* __restrict__ out,
                              std::uint32_t cols, std::uint32_t valid_cols,
                              std::uint32_t k_slice, std::uint32_t k_offset,
                              std::uint32_t k_valid, std::uint32_t k_total, std::uint32_t tile_n) {
    __shared__ __align__(16) std::uint32_t lds_packed[256 * 3];
    const std::size_t g_base = std::size_t{blockIdx.x} * 256u;
    const std::size_t total = std::size_t{k_slice} * cols / 8;
    const std::uint32_t t = threadIdx.x;
    const std::size_t g = g_base + t;
    std::uint32_t u0 = 0, u1 = 0, u2 = 0;
    if (g < total) {
        std::uint32_t kk = 0, nn = 0;
        DecodeBCoords(g, k_slice, k_offset, tile_n, kk, nn);
        float v[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (kk + 8 <= k_valid) {
            const __half* src = nullptr;
            std::uint32_t r = 0;
            if (nn < valid_cols) {
                src = wa;
                r = nn;
            } else if (nn < 2 * valid_cols) {
                src = wb;
                r = nn - valid_cols;
            }
            if (src != nullptr) {
                const __half* row = src + static_cast<std::size_t>(r) * k_total + kk;
#pragma unroll
                for (int i = 0; i < 8; ++i) v[i] = __half2float(row[i]);
            }
        }
        NpuEncodeGroupPacked<true>(v, u0, u1, u2);
    }
    lds_packed[t * 3u + 0u] = u0;
    lds_packed[t * 3u + 1u] = u1;
    lds_packed[t * 3u + 2u] = u2;
    __syncthreads();
    const std::uint32_t n_grp = static_cast<std::uint32_t>(min(std::size_t{256}, total - g_base));
    if ((n_grp * 9u) % 16u == 0u) {
        StorePackedGroupsU4(lds_packed, out + g_base * 9u, n_grp, t, 256u);
    } else if (t < n_grp) {
        std::uint8_t* dst = out + (g_base + t) * 9u;
        dst[0] = static_cast<std::uint8_t>(u0 & 0xFFu);
        dst[1] = static_cast<std::uint8_t>((u0 >> 8) & 0xFFu);
        dst[2] = static_cast<std::uint8_t>((u0 >> 16) & 0xFFu);
        dst[3] = static_cast<std::uint8_t>((u0 >> 24) & 0xFFu);
        dst[4] = static_cast<std::uint8_t>(u1 & 0xFFu);
        dst[5] = static_cast<std::uint8_t>((u1 >> 8) & 0xFFu);
        dst[6] = static_cast<std::uint8_t>((u1 >> 16) & 0xFFu);
        dst[7] = static_cast<std::uint8_t>((u1 >> 24) & 0xFFu);
        dst[8] = static_cast<std::uint8_t>(u2 & 0xFFu);
    }
}

__global__ void __launch_bounds__(256)
NpuEncodeWeightsBF16Kernel(const std::uint16_t* __restrict__ w, std::uint8_t* __restrict__ out,
                           std::uint32_t row0, std::uint32_t cols, std::uint32_t valid_cols,
                           std::uint32_t k_slice, std::uint32_t k_offset,
                           std::uint32_t k_valid, std::uint32_t k_total, std::uint32_t tile_n) {
    __shared__ __align__(16) std::uint32_t lds_packed[256 * 3];
    const std::size_t g_base = std::size_t{blockIdx.x} * 256u;
    const std::size_t total = std::size_t{k_slice} * cols / 8;
    const std::uint32_t t = threadIdx.x;
    const std::size_t g = g_base + t;
    std::uint32_t u0 = 0, u1 = 0, u2 = 0;
    if (g < total) {
        std::uint32_t kk = 0, nn = 0;
        DecodeBCoords(g, k_slice, k_offset, tile_n, kk, nn);
        float v[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (nn < valid_cols && kk + 8 <= k_valid) {
            const std::uint16_t* row = w + static_cast<std::size_t>(row0 + nn) * k_total + kk;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                v[i] = __uint_as_float(static_cast<std::uint32_t>(row[i]) << 16);
            }
        }
        NpuEncodeGroupPacked<true>(v, u0, u1, u2);
    }
    lds_packed[t * 3u + 0u] = u0;
    lds_packed[t * 3u + 1u] = u1;
    lds_packed[t * 3u + 2u] = u2;
    __syncthreads();
    const std::uint32_t n_grp = static_cast<std::uint32_t>(min(std::size_t{256}, total - g_base));
    if ((n_grp * 9u) % 16u == 0u) {
        StorePackedGroupsU4(lds_packed, out + g_base * 9u, n_grp, t, 256u);
    } else if (t < n_grp) {
        std::uint8_t* dst = out + (g_base + t) * 9u;
        dst[0] = static_cast<std::uint8_t>(u0 & 0xFFu);
        dst[1] = static_cast<std::uint8_t>((u0 >> 8) & 0xFFu);
        dst[2] = static_cast<std::uint8_t>((u0 >> 16) & 0xFFu);
        dst[3] = static_cast<std::uint8_t>((u0 >> 24) & 0xFFu);
        dst[4] = static_cast<std::uint8_t>(u1 & 0xFFu);
        dst[5] = static_cast<std::uint8_t>((u1 >> 8) & 0xFFu);
        dst[6] = static_cast<std::uint8_t>((u1 >> 16) & 0xFFu);
        dst[7] = static_cast<std::uint8_t>((u1 >> 24) & 0xFFu);
        dst[8] = static_cast<std::uint8_t>(u2 & 0xFFu);
    }
}

__global__ void __launch_bounds__(256)
NpuEncodeWeightsBF16PairKernel(const std::uint16_t* __restrict__ wa, const std::uint16_t* __restrict__ wb,
                               std::uint8_t* __restrict__ out,
                               std::uint32_t cols, std::uint32_t valid_cols,
                               std::uint32_t k_slice, std::uint32_t k_offset,
                               std::uint32_t k_valid, std::uint32_t k_total, std::uint32_t tile_n) {
    __shared__ __align__(16) std::uint32_t lds_packed[256 * 3];
    const std::size_t g_base = std::size_t{blockIdx.x} * 256u;
    const std::size_t total = std::size_t{k_slice} * cols / 8;
    const std::uint32_t t = threadIdx.x;
    const std::size_t g = g_base + t;
    std::uint32_t u0 = 0, u1 = 0, u2 = 0;
    if (g < total) {
        std::uint32_t kk = 0, nn = 0;
        DecodeBCoords(g, k_slice, k_offset, tile_n, kk, nn);
        float v[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (kk + 8 <= k_valid) {
            const std::uint16_t* src = nullptr;
            std::uint32_t r = 0;
            if (nn < valid_cols) {
                src = wa;
                r = nn;
            } else if (nn < 2 * valid_cols) {
                src = wb;
                r = nn - valid_cols;
            }
            if (src != nullptr) {
                const std::uint16_t* row = src + static_cast<std::size_t>(r) * k_total + kk;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    v[i] = __uint_as_float(static_cast<std::uint32_t>(row[i]) << 16);
                }
            }
        }
        NpuEncodeGroupPacked<true>(v, u0, u1, u2);
    }
    lds_packed[t * 3u + 0u] = u0;
    lds_packed[t * 3u + 1u] = u1;
    lds_packed[t * 3u + 2u] = u2;
    __syncthreads();
    const std::uint32_t n_grp = static_cast<std::uint32_t>(min(std::size_t{256}, total - g_base));
    if ((n_grp * 9u) % 16u == 0u) {
        StorePackedGroupsU4(lds_packed, out + g_base * 9u, n_grp, t, 256u);
    } else if (t < n_grp) {
        std::uint8_t* dst = out + (g_base + t) * 9u;
        dst[0] = static_cast<std::uint8_t>(u0 & 0xFFu);
        dst[1] = static_cast<std::uint8_t>((u0 >> 8) & 0xFFu);
        dst[2] = static_cast<std::uint8_t>((u0 >> 16) & 0xFFu);
        dst[3] = static_cast<std::uint8_t>((u0 >> 24) & 0xFFu);
        dst[4] = static_cast<std::uint8_t>(u1 & 0xFFu);
        dst[5] = static_cast<std::uint8_t>((u1 >> 8) & 0xFFu);
        dst[6] = static_cast<std::uint8_t>((u1 >> 16) & 0xFFu);
        dst[7] = static_cast<std::uint8_t>((u1 >> 24) & 0xFFu);
        dst[8] = static_cast<std::uint8_t>(u2 & 0xFFu);
    }
}

__device__ __forceinline__ std::size_t CGroupIndex(std::uint32_t row, std::uint32_t col, std::uint32_t cols,
                                                    std::uint32_t tile_rows_c, std::uint32_t tile_n) {
    const std::uint32_t groups_per_tile = tile_rows_c * tile_n / 8;
    const std::uint32_t tiles_n = cols / tile_n;
    const std::uint32_t tile_row = row / tile_rows_c;
    const std::uint32_t r = row % tile_rows_c;
    const std::uint32_t tile_col = col / tile_n;
    const std::uint32_t c = col % tile_n;
    const std::uint32_t rib = r & 7;
    const std::uint32_t br = (r >> 3) & 1;
    const std::uint32_t sr = r >> 4;
    const std::uint32_t bc = (c >> 3) & 1;
    const std::uint32_t sc = c >> 4;
    const std::uint32_t blocks_n = tile_n >> 4;
    const std::uint32_t gi = rib | (bc << 3) | (br << 4) | ((sr * blocks_n + sc) << 5);
    return std::size_t{tile_row * tiles_n + tile_col} * groups_per_tile + gi;
}

__global__ void NpuDecodeOutputKernel(const std::uint8_t* __restrict__ in, float* __restrict__ out,
                                      std::uint32_t tokens, std::uint32_t valid_tokens, std::uint32_t cols,
                                      std::size_t out_pitch, std::uint32_t col0,
                                      bool accumulate, std::uint32_t valid_cols,
                                      std::uint32_t tile_rows_c, std::uint32_t tile_n,
                                      std::int32_t* __restrict__ bad_info) {
    const std::size_t g = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
    if (g >= std::size_t{tokens} * cols / 8) return;
    const std::uint32_t groups_per_tile = tile_rows_c * tile_n / 8;
    const std::size_t tile = g / groups_per_tile;
    const std::uint32_t gi = static_cast<std::uint32_t>(g % groups_per_tile);
    const std::uint32_t tiles_n = cols / tile_n;
    const std::uint32_t tile_row = static_cast<std::uint32_t>(tile / tiles_n);
    const std::uint32_t tile_col = static_cast<std::uint32_t>(tile % tiles_n);
    const std::uint32_t rib = gi & 7;
    const std::uint32_t bc = (gi >> 3) & 1;
    const std::uint32_t br = (gi >> 4) & 1;
    const std::uint32_t blocks_n = tile_n >> 4;
    const std::uint32_t g32 = gi >> 5;
    const std::uint32_t sc = g32 % blocks_n;
    const std::uint32_t sr = g32 / blocks_n;
    const std::size_t row = std::size_t{tile_row} * tile_rows_c + (sr * 2 + br) * 8 + rib;
    const std::uint32_t col = tile_col * tile_n + (sc * 2 + bc) * 8;
    if (row >= valid_tokens || (valid_cols != 0 && col >= valid_cols)) return;

    const std::uint8_t* p = in + g * 9;
    if (bad_info != nullptr && p[0] >= 240u) {
        if (atomicAdd(&bad_info[0], 1) == 0) {
            bad_info[1] = static_cast<std::int32_t>(row);
            bad_info[2] = static_cast<std::int32_t>(col0 + col);
            bad_info[3] = static_cast<std::int32_t>(p[0]);
            bad_info[4] = static_cast<std::int32_t>(
                static_cast<std::uint32_t>(p[0]) | (static_cast<std::uint32_t>(p[1]) << 8) |
                (static_cast<std::uint32_t>(p[2]) << 16) | (static_cast<std::uint32_t>(p[3]) << 24));
            bad_info[5] = static_cast<std::int32_t>(
                static_cast<std::uint32_t>(p[4]) | (static_cast<std::uint32_t>(p[5]) << 8) |
                (static_cast<std::uint32_t>(p[6]) << 16) | (static_cast<std::uint32_t>(p[7]) << 24));
            bad_info[6] = static_cast<std::int32_t>(p[8]);
        }
        return;
    }
    const float mult = ldexpf(1.0f, static_cast<int>(p[0]) - 133);
    float* dst = out + row * out_pitch + col0 + col;
    if (((out_pitch | col0) & 3) != 0) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float v = static_cast<float>(static_cast<std::int8_t>(p[1 + i])) * mult;
            dst[i] = accumulate ? dst[i] + v : v;
        }
        return;
    }
    float4 r[2];
    if (accumulate) {
        r[0] = *reinterpret_cast<const float4*>(dst);
        r[1] = *reinterpret_cast<const float4*>(dst + 4);
    } else {
        r[0] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        r[1] = r[0];
    }
    float* rf = reinterpret_cast<float*>(r);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float v = static_cast<float>(static_cast<std::int8_t>(p[1 + i])) * mult;
        rf[i] = accumulate ? rf[i] + v : v;
    }
    *reinterpret_cast<float4*>(dst) = r[0];
    *reinterpret_cast<float4*>(dst + 4) = r[1];
}

__global__ void NpuSwigluKernel(const std::uint8_t* __restrict__ gate_in,
                                const std::uint8_t* __restrict__ up_in,
                                __half* __restrict__ out, std::uint32_t tokens,
                                std::uint32_t valid_tokens, std::uint32_t cols,
                                std::uint32_t valid_cols, std::uint32_t tile_rows_c,
                                std::uint32_t tile_n) {
    const std::size_t g = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
    if (g >= std::size_t{tokens} * cols / 8) return;
    const std::uint32_t groups_per_tile = tile_rows_c * tile_n / 8;
    const std::size_t tile = g / groups_per_tile;
    const std::uint32_t gi = static_cast<std::uint32_t>(g % groups_per_tile);
    const std::uint32_t tiles_n = cols / tile_n;
    const std::uint32_t tile_row = static_cast<std::uint32_t>(tile / tiles_n);
    const std::uint32_t tile_col = static_cast<std::uint32_t>(tile % tiles_n);
    const std::uint32_t rib = gi & 7;
    const std::uint32_t bc = (gi >> 3) & 1;
    const std::uint32_t br = (gi >> 4) & 1;
    const std::uint32_t blocks_n = tile_n >> 4;
    const std::uint32_t g32 = gi >> 5;
    const std::uint32_t sc = g32 % blocks_n;
    const std::uint32_t sr = g32 / blocks_n;
    const std::size_t row = std::size_t{tile_row} * tile_rows_c + (sr * 2 + br) * 8 + rib;
    const std::uint32_t col = tile_col * tile_n + (sc * 2 + bc) * 8;
    if (row >= valid_tokens || col >= valid_cols) return;

    const std::uint8_t* pg = gate_in + g * 9;
    const std::uint8_t* pu = up_in + g * 9;
    const float mg = ldexpf(1.0f, static_cast<int>(pg[0]) - 133);
    const float mu = ldexpf(1.0f, static_cast<int>(pu[0]) - 133);
    __half2 packed[4];
#pragma unroll
    for (int i = 0; i < 8; i += 2) {
        const float g0 = static_cast<float>(static_cast<std::int8_t>(pg[1 + i])) * mg;
        const float g1 = static_cast<float>(static_cast<std::int8_t>(pg[2 + i])) * mg;
        const float u0 = static_cast<float>(static_cast<std::int8_t>(pu[1 + i])) * mu;
        const float u1 = static_cast<float>(static_cast<std::int8_t>(pu[2 + i])) * mu;
        packed[i / 2] = __floats2half2_rn(ClampF16Sat(SiluF(g0) * u0), ClampF16Sat(SiluF(g1) * u1));
    }
    *reinterpret_cast<uint4*>(out + row * valid_cols + col) = *reinterpret_cast<const uint4*>(packed);
}

__global__ void NpuSwigluPackedKernel(const std::uint8_t* __restrict__ packed_in,
                                      __half* __restrict__ out, std::uint32_t tokens,
                                      std::uint32_t cols, std::uint32_t valid_cols,
                                      std::uint32_t tile_rows_c, std::uint32_t tile_n) {
    const std::size_t idx = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
    const std::size_t total = std::size_t{tokens} * (valid_cols / 8);
    if (idx >= total) return;
    const std::uint32_t row = static_cast<std::uint32_t>(idx / (valid_cols / 8));
    const std::uint32_t col = static_cast<std::uint32_t>((idx % (valid_cols / 8)) * 8);
    const std::size_t gg = CGroupIndex(row, col, cols, tile_rows_c, tile_n);
    const std::size_t gu = CGroupIndex(row, col + valid_cols, cols, tile_rows_c, tile_n);
    const std::uint8_t* pg = packed_in + gg * 9;
    const std::uint8_t* pu = packed_in + gu * 9;
    const float mg = ldexpf(1.0f, static_cast<int>(pg[0]) - 133);
    const float mu = ldexpf(1.0f, static_cast<int>(pu[0]) - 133);
    __half2 packed[4];
#pragma unroll
    for (int i = 0; i < 8; i += 2) {
        const float g0 = static_cast<float>(static_cast<std::int8_t>(pg[1 + i])) * mg;
        const float g1 = static_cast<float>(static_cast<std::int8_t>(pg[2 + i])) * mg;
        const float u0 = static_cast<float>(static_cast<std::int8_t>(pu[1 + i])) * mu;
        const float u1 = static_cast<float>(static_cast<std::int8_t>(pu[2 + i])) * mu;
        packed[i / 2] = __floats2half2_rn(ClampF16Sat(SiluF(g0) * u0), ClampF16Sat(SiluF(g1) * u1));
    }
    *reinterpret_cast<uint4*>(out + static_cast<std::size_t>(row) * valid_cols + col) =
        *reinterpret_cast<const uint4*>(packed);
}

}  // namespace

template <bool BF16>
void LaunchEncodeActivationsImpl(const std::uint16_t* x, std::size_t ldx,
                                 const std::int32_t* row_indices,
                                 std::uint32_t tokens, std::uint32_t valid_tokens,
                                 std::uint32_t k_slice, std::uint32_t k_offset,
                                 std::uint32_t k_valid, void* dst, hipStream_t stream) {
    const std::uint32_t vt = valid_tokens == 0 ? tokens : valid_tokens;
    const std::uint32_t tiles_k = k_slice / kNpuTileK;
    if (tokens == 64) {
        hipLaunchKernelGGL(
            (NpuEncodeActivationsKernel<16, BF16>),
            dim3((tokens / 16u) * tiles_k), dim3(kThreads), 0, stream,
            x, row_indices, static_cast<std::uint8_t*>(dst), vt, k_slice, k_offset, k_valid, ldx);
    } else if (tokens == 128) {
        hipLaunchKernelGGL(
            (NpuEncodeActivationsKernel<32, BF16>),
            dim3((tokens / 32u) * tiles_k), dim3(kThreads), 0, stream,
            x, row_indices, static_cast<std::uint8_t*>(dst), vt, k_slice, k_offset, k_valid, ldx);
    } else if (tokens == 256) {
        hipLaunchKernelGGL(
            (NpuEncodeActivationsKernel<64, BF16>),
            dim3((tokens / 64u) * tiles_k), dim3(kThreads), 0, stream,
            x, row_indices, static_cast<std::uint8_t*>(dst), vt, k_slice, k_offset, k_valid, ldx);
    } else {
        hipLaunchKernelGGL(
            (NpuEncodeActivationsKernel<kNpuTileM, BF16>),
            dim3((tokens / kNpuTileM) * tiles_k), dim3(kThreads), 0, stream,
            x, row_indices, static_cast<std::uint8_t*>(dst), vt, k_slice, k_offset, k_valid, ldx);
    }
}

void LaunchEncodeActivationsF16(const std::uint16_t* x_f16, std::size_t ldx,
                                std::uint32_t tokens, std::uint32_t valid_tokens,
                                std::uint32_t k_slice, std::uint32_t k_offset,
                                std::uint32_t k_valid, void* dst, hipStream_t stream) {
    LaunchEncodeActivationsImpl<false>(x_f16, ldx, nullptr, tokens, valid_tokens, k_slice, k_offset, k_valid, dst, stream);
}

void LaunchEncodeActivationsF16Indexed(const std::uint16_t* x_f16, std::size_t ldx,
                                       const std::int32_t* row_indices,
                                       std::uint32_t tokens, std::uint32_t valid_tokens,
                                       std::uint32_t k_slice, std::uint32_t k_offset,
                                       std::uint32_t k_valid, void* dst, hipStream_t stream) {
    LaunchEncodeActivationsImpl<false>(x_f16, ldx, row_indices, tokens, valid_tokens, k_slice, k_offset, k_valid, dst, stream);
}

void LaunchEncodeActivationsBF16(const std::uint16_t* x_bf16, std::size_t ldx,
                                 std::uint32_t tokens, std::uint32_t valid_tokens,
                                 std::uint32_t k_slice, std::uint32_t k_offset,
                                 std::uint32_t k_valid, void* dst, hipStream_t stream) {
    LaunchEncodeActivationsImpl<true>(x_bf16, ldx, nullptr, tokens, valid_tokens, k_slice, k_offset, k_valid, dst, stream);
}

void LaunchEncodeWeightsQ8(const void* w_q8_0, std::uint32_t k_total, std::uint32_t row0,
                           std::uint32_t cols, std::uint32_t valid_cols, std::uint32_t k_slice,
                           std::uint32_t k_offset, std::uint32_t k_valid, void* dst,
                           std::uint32_t tile_n, hipStream_t stream) {
    const std::size_t groups = std::size_t{k_slice} * cols / 8;
    const unsigned blocks = static_cast<unsigned>((groups + kThreads - 1) / kThreads);
    hipLaunchKernelGGL(
        NpuEncodeWeightsQ8Kernel, dim3(blocks), dim3(kThreads), 0, stream,
        static_cast<const Q8_0Block*>(w_q8_0), static_cast<std::uint8_t*>(dst),
        row0, cols, valid_cols, k_slice, k_offset, k_valid, k_total, tile_n);
}

void LaunchEncodeWeightsQ8Pair(const void* wa_q8_0, const void* wb_q8_0, std::uint32_t k_total,
                               std::uint32_t cols, std::uint32_t valid_cols, std::uint32_t k_slice,
                               std::uint32_t k_offset, std::uint32_t k_valid, void* dst,
                               std::uint32_t tile_n, hipStream_t stream) {
    const std::size_t groups = std::size_t{k_slice} * cols / 8;
    const unsigned blocks = static_cast<unsigned>((groups + kThreads - 1) / kThreads);
    hipLaunchKernelGGL(
        NpuEncodeWeightsQ8PairKernel, dim3(blocks), dim3(kThreads), 0, stream,
        static_cast<const Q8_0Block*>(wa_q8_0), static_cast<const Q8_0Block*>(wb_q8_0),
        static_cast<std::uint8_t*>(dst),
        cols, valid_cols, k_slice, k_offset, k_valid, k_total, tile_n);
}

void LaunchEncodeWeightsF16(const std::uint16_t* w_f16, std::uint32_t k_total, std::uint32_t row0,
                            std::uint32_t cols, std::uint32_t valid_cols, std::uint32_t k_slice,
                            std::uint32_t k_offset, std::uint32_t k_valid, void* dst,
                            std::uint32_t tile_n, hipStream_t stream) {
    const std::size_t groups = std::size_t{k_slice} * cols / 8;
    const unsigned blocks = static_cast<unsigned>((groups + kThreads - 1) / kThreads);
    hipLaunchKernelGGL(
        NpuEncodeWeightsF16Kernel, dim3(blocks), dim3(kThreads), 0, stream,
        reinterpret_cast<const __half*>(w_f16), static_cast<std::uint8_t*>(dst),
        row0, cols, valid_cols, k_slice, k_offset, k_valid, k_total, tile_n);
}

void LaunchEncodeWeightsF16Pair(const std::uint16_t* wa_f16, const std::uint16_t* wb_f16,
                                std::uint32_t k_total, std::uint32_t cols, std::uint32_t valid_cols,
                                std::uint32_t k_slice, std::uint32_t k_offset, std::uint32_t k_valid,
                                void* dst, std::uint32_t tile_n, hipStream_t stream) {
    const std::size_t groups = std::size_t{k_slice} * cols / 8;
    const unsigned blocks = static_cast<unsigned>((groups + kThreads - 1) / kThreads);
    hipLaunchKernelGGL(
        NpuEncodeWeightsF16PairKernel, dim3(blocks), dim3(kThreads), 0, stream,
        reinterpret_cast<const __half*>(wa_f16), reinterpret_cast<const __half*>(wb_f16),
        static_cast<std::uint8_t*>(dst),
        cols, valid_cols, k_slice, k_offset, k_valid, k_total, tile_n);
}

void LaunchEncodeWeightsBF16(const std::uint16_t* w_bf16, std::uint32_t k_total, std::uint32_t row0,
                             std::uint32_t cols, std::uint32_t valid_cols, std::uint32_t k_slice,
                             std::uint32_t k_offset, std::uint32_t k_valid, void* dst,
                             std::uint32_t tile_n, hipStream_t stream) {
    const std::size_t groups = std::size_t{k_slice} * cols / 8;
    const unsigned blocks = static_cast<unsigned>((groups + kThreads - 1) / kThreads);
    hipLaunchKernelGGL(
        NpuEncodeWeightsBF16Kernel, dim3(blocks), dim3(kThreads), 0, stream,
        w_bf16, static_cast<std::uint8_t*>(dst),
        row0, cols, valid_cols, k_slice, k_offset, k_valid, k_total, tile_n);
}

void LaunchEncodeWeightsBF16Pair(const std::uint16_t* wa_bf16, const std::uint16_t* wb_bf16,
                                 std::uint32_t k_total, std::uint32_t cols, std::uint32_t valid_cols,
                                 std::uint32_t k_slice, std::uint32_t k_offset, std::uint32_t k_valid,
                                 void* dst, std::uint32_t tile_n, hipStream_t stream) {
    const std::size_t groups = std::size_t{k_slice} * cols / 8;
    const unsigned blocks = static_cast<unsigned>((groups + kThreads - 1) / kThreads);
    hipLaunchKernelGGL(
        NpuEncodeWeightsBF16PairKernel, dim3(blocks), dim3(kThreads), 0, stream,
        wa_bf16, wb_bf16, static_cast<std::uint8_t*>(dst),
        cols, valid_cols, k_slice, k_offset, k_valid, k_total, tile_n);
}

void LaunchDecodeOutputChecked(const void* src, float* out, std::uint32_t tokens,
                               std::uint32_t valid_tokens, std::uint32_t cols, std::size_t out_pitch,
                               std::uint32_t col0, bool accumulate, std::uint32_t valid_cols,
                               std::uint32_t tile_n, std::int32_t* bad_info, hipStream_t stream) {
    const std::uint32_t tile_rows_c = std::min<std::uint32_t>(tokens, kNpuTileRowsC);
    const std::uint32_t vt = valid_tokens == 0 ? tokens : std::min(valid_tokens, tokens);
    const std::uint32_t grid_tokens = std::min(tokens, ((vt + tile_rows_c - 1) / tile_rows_c) * tile_rows_c);
    const std::size_t groups = std::size_t{grid_tokens} * cols / 8;
    const unsigned blocks = static_cast<unsigned>((groups + kThreads - 1) / kThreads);
    hipLaunchKernelGGL(
        NpuDecodeOutputKernel, dim3(blocks), dim3(kThreads), 0, stream,
        static_cast<const std::uint8_t*>(src), out, grid_tokens, vt, cols,
        out_pitch, col0, accumulate, valid_cols, tile_rows_c, tile_n, bad_info);
}

void LaunchDecodeOutput(const void* src, float* out, std::uint32_t tokens,
                        std::uint32_t valid_tokens, std::uint32_t cols, std::size_t out_pitch,
                        std::uint32_t col0, bool accumulate, std::uint32_t valid_cols,
                        std::uint32_t tile_n, hipStream_t stream) {
    LaunchDecodeOutputChecked(src, out, tokens, valid_tokens, cols, out_pitch, col0,
                              accumulate, valid_cols, tile_n, nullptr, stream);
}

void LaunchSwiglu(const void* gate_c, const void* up_c, std::uint16_t* out_f16,
                  std::uint32_t tokens, std::uint32_t valid_tokens, std::uint32_t cols,
                  std::uint32_t valid_cols, hipStream_t stream) {
    const std::uint32_t tile_rows_c = std::min<std::uint32_t>(tokens, kNpuTileRowsC);
    const std::uint32_t vt = valid_tokens == 0 ? tokens : std::min(valid_tokens, tokens);
    const std::uint32_t grid_tokens = std::min(tokens, ((vt + tile_rows_c - 1) / tile_rows_c) * tile_rows_c);
    const std::size_t groups = std::size_t{grid_tokens} * cols / 8;
    const unsigned blocks = static_cast<unsigned>((groups + kThreads - 1) / kThreads);
    hipLaunchKernelGGL(
        NpuSwigluKernel, dim3(blocks), dim3(kThreads), 0, stream,
        static_cast<const std::uint8_t*>(gate_c), static_cast<const std::uint8_t*>(up_c),
        reinterpret_cast<__half*>(out_f16), grid_tokens, vt, cols, valid_cols, tile_rows_c, kNpuTileN);
}

void LaunchSwigluPacked(const void* packed_c, std::uint16_t* out_f16,
                        std::uint32_t tokens, std::uint32_t valid_tokens, std::uint32_t cols,
                        std::uint32_t valid_cols, std::uint32_t tile_n, hipStream_t stream) {
    const std::uint32_t tile_rows_c = std::min<std::uint32_t>(tokens, kNpuTileRowsC);
    const std::uint32_t vt = valid_tokens == 0 ? tokens : std::min(valid_tokens, tokens);
    const std::size_t groups = std::size_t{vt} * (valid_cols / 8);
    const unsigned blocks = static_cast<unsigned>((groups + kThreads - 1) / kThreads);
    hipLaunchKernelGGL(
        NpuSwigluPackedKernel, dim3(blocks), dim3(kThreads), 0, stream,
        static_cast<const std::uint8_t*>(packed_c),
        reinterpret_cast<__half*>(out_f16), vt, cols, valid_cols, tile_rows_c, tile_n);
}

}  // namespace talus::npu
