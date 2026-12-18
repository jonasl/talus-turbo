// Native Pixtral 30-layer Vision Tower + 2x2 Patch-Merge Projector for NemoChonk.
//
// Semantics follow Mistral 5 Nano params.json and llama.cpp tools/mtmd/models/pixtral.cpp
// + tools/mtmd/mtmd-image.cpp (MIT, see THIRD_PARTY_NOTICES.md):
// - Image decode via vendored stb_image.h (third_party/stb)
// - OpenCV INTER_CUBIC float32 resize (a = -0.75, no antialiasing/clipping) + longest-edge align=28
// - Patch conv2d (14x14x3 -> 2048) + pre_ln RMSNorm
// - 30 ViT blocks: RMSNorm -> Q/K/V BF16 GEMM (FP32 acc) -> 2D interleaved RoPE (theta=10000) ->
//   bidirectional self-attention (16H x 128) -> attn_out + residual -> RMSNorm -> SwiGLU FFN (6144) + residual
// - Patch merger: mm.input_norm RMSNorm -> 2x2 unfold (8192) -> mm.patch_merger F32 GEMM (2048)
// - Projector: mm.1 BF16 GEMM (2048 -> 3072) -> GELU-tanh -> mm.2 BF16 GEMM (3072 -> 3072)
// - Row break insertion: v.token_embd.img_break inserted after each merged row except the last
//   (total output rows = p_x * p_y + p_y - 1).

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bfloat16.h>
#include <hipblas/hipblas.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_STDIO
#include "stb_image.h"

#include "talus_nemochonk_kernels.h"
#include "nemochonk_lt.hpp"

namespace {

constexpr int WS = 32;

static void set_err(char* buf, size_t cap, const std::string& msg) {
    if (!buf || cap == 0) return;
    std::snprintf(buf, cap, "%s", msg.c_str());
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, WS);
    return v;
}

__device__ __forceinline__ float block_sum(float v, float* sh) {
    const int lane = threadIdx.x & 31;
    const int w = threadIdx.x >> 5;
    const int nw = (blockDim.x + 31) >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) sh[w] = v;
    __syncthreads();
    float r = (threadIdx.x < nw) ? sh[threadIdx.x] : 0.0f;
    if (w == 0) r = warp_sum(r);
    if (threadIdx.x == 0) sh[0] = r;
    __syncthreads();
    r = sh[0];
    __syncthreads();
    return r;
}

__device__ __forceinline__ uint16_t f32_to_bf16_rn(float v) {
    uint32_t u = __float_as_uint(v);
    uint32_t r = 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + r) >> 16);
}

__device__ __forceinline__ float bf16_to_f32_u(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__global__ void k_f32_to_bf16(const float* __restrict__ src, uint16_t* __restrict__ dst, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] = f32_to_bf16_rn(src[i]);
}

__global__ void k_bf16_to_f32(const uint16_t* __restrict__ src, float* __restrict__ dst, int64_t n) {
    const int64_t i2 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t n2 = n >> 1;
    if (i2 < n2) {
        const uint32_t pair = reinterpret_cast<const uint32_t*>(src)[i2];
        float2 v;
        v.x = __uint_as_float((pair & 0xFFFFu) << 16);
        v.y = __uint_as_float(pair & 0xFFFF0000u);
        reinterpret_cast<float2*>(dst)[i2] = v;
    } else if (i2 == n2 && (n & 1)) {
        dst[n - 1] = bf16_to_f32_u(src[n - 1]);
    }
}

__global__ void k_hnd_to_nhd_bf16(const uint16_t* __restrict__ src, uint16_t* __restrict__ dst,
                                  int N, int H, int HD) {
    const int p = blockIdx.y;
    const int h = blockIdx.x;
    if (p >= N || h >= H) return;
    const uint16_t* s = src + (static_cast<size_t>(h) * N + p) * HD;
    uint16_t* d = dst + (static_cast<size_t>(p) * H + h) * HD;
    for (int i = threadIdx.x; i < HD; i += blockDim.x) {
        d[i] = s[i];
    }
}

__global__ void __launch_bounds__(256) k_softmax_bf16_to_bf16(
    const uint16_t* __restrict__ src, uint16_t* __restrict__ dst, int N) {
    __shared__ float sh[32];
    const int r = blockIdx.x;
    const uint16_t* row = src + static_cast<size_t>(r) * N;
    uint16_t* out = dst + static_cast<size_t>(r) * N;

    float m = -INFINITY;
    for (int i = threadIdx.x; i < N; i += blockDim.x) m = fmaxf(m, bf16_to_f32_u(row[i]));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor(m, o, WS));
    const int lane = threadIdx.x & 31;
    const int w = threadIdx.x >> 5;
    if (lane == 0) sh[w] = m;
    __syncthreads();
    if (w == 0) {
        float bm = (lane < 8) ? sh[lane] : -INFINITY;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) bm = fmaxf(bm, __shfl_xor(bm, o, WS));
        if (lane == 0) sh[0] = bm;
    }
    __syncthreads();
    const float mv = sh[0];

    float sum = 0.0f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) sum += expf(bf16_to_f32_u(row[i]) - mv);
    const float inv = 1.0f / block_sum(sum, sh);
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        out[i] = f32_to_bf16_rn(expf(bf16_to_f32_u(row[i]) - mv) * inv);
    }
}

// Transpose [N][H][HD] F32 -> [H][N][HD] BF16 for strided-batched hipBLASLt attention.
__global__ void k_nhd_f32_to_hnd_bf16(const float* __restrict__ src, uint16_t* __restrict__ dst,
                                      int N, int H, int HD) {
    const int p = blockIdx.y;
    const int h = blockIdx.x;
    if (p >= N || h >= H) return;
    const float* s = src + (static_cast<size_t>(p) * H + h) * HD;
    uint16_t* d = dst + (static_cast<size_t>(h) * N + p) * HD;
    for (int i = threadIdx.x; i < HD; i += blockDim.x) {
        d[i] = f32_to_bf16_rn(s[i]);
    }
}

// Transpose [H][N][HD] F32 -> [N][H][HD] F32.
__global__ void k_hnd_to_nhd_f32(const float* __restrict__ src, float* __restrict__ dst,
                                 int N, int H, int HD) {
    const int p = blockIdx.y;
    const int h = blockIdx.x;
    if (p >= N || h >= H) return;
    const float* s = src + (static_cast<size_t>(h) * N + p) * HD;
    float* d = dst + (static_cast<size_t>(p) * H + h) * HD;
    for (int i = threadIdx.x; i < HD; i += blockDim.x) {
        d[i] = s[i];
    }
}

// Row-wise FP32 softmax -> F16 output: [rows][N].
__global__ void __launch_bounds__(256) k_softmax_f32_to_f16(
    const float* __restrict__ src, __half* __restrict__ dst, int N) {
    __shared__ float sh[32];
    const int r = blockIdx.x;
    const float* row = src + static_cast<size_t>(r) * N;
    __half* out = dst + static_cast<size_t>(r) * N;

    float m = -INFINITY;
    for (int i = threadIdx.x; i < N; i += blockDim.x) m = fmaxf(m, row[i]);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor(m, o, WS));
    const int lane = threadIdx.x & 31;
    const int w = threadIdx.x >> 5;
    if (lane == 0) sh[w] = m;
    __syncthreads();
    if (w == 0) {
        float bm = (lane < 8) ? sh[lane] : -INFINITY;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) bm = fmaxf(bm, __shfl_xor(bm, o, WS));
        if (lane == 0) sh[0] = bm;
    }
    __syncthreads();
    const float mv = sh[0];

    float sum = 0.0f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) sum += expf(row[i] - mv);
    const float inv = 1.0f / block_sum(sum, sh);
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        out[i] = __float2half(expf(row[i] - mv) * inv);
    }
}

// 2D interleaved RoPE for Pixtral (interleave_freq = true, mode = 0 standard adjacent pairs).
// qk: [n_patches][n_heads][d_head] (d_head = 128).
// First half [0..63]: pairs (2j, 2j+1), freq = theta^(-4j / d_head), pos = pos_h = p / nx.
// Second half [64..127]: pairs (64+2j, 64+2j+1), freq = theta^(-(4j+2) / d_head), pos = pos_w = p % nx.
__global__ void k_pixtral_rope_2d(float* __restrict__ qk, int n_patches, int nx,
                                  int n_heads, int d_head, float theta) {
    const int p = blockIdx.y;
    const int h = blockIdx.x;
    const int pair = threadIdx.x;  // 0 .. d_head/2 - 1 (0..63)
    const int half_pairs = d_head / 4;  // 32
    if (p >= n_patches || h >= n_heads || pair >= d_head / 2) return;

    const int pos_h = p / nx;
    const int pos_w = p - pos_h * nx;

    float angle;
    if (pair < half_pairs) {
        const float exp_val = -static_cast<float>(4 * pair) / static_cast<float>(d_head);
        angle = static_cast<float>(pos_h) * powf(theta, exp_val);
    } else {
        const int j = pair - half_pairs;
        const float exp_val = -static_cast<float>(4 * j + 2) / static_cast<float>(d_head);
        angle = static_cast<float>(pos_w) * powf(theta, exp_val);
    }
    const float c = cosf(angle);
    const float s = sinf(angle);

    float* row = qk + (static_cast<size_t>(p) * n_heads + h) * d_head;
    const int i0 = 2 * pair;
    const float x0 = row[i0];
    const float x1 = row[i0 + 1];
    row[i0]     = x0 * c - x1 * s;
    row[i0 + 1] = x0 * s + x1 * c;
}

// Bidirectional online-softmax self-attention for Pixtral ViT (d_head = 128, n_heads = 16).
// Grid: (n_heads, n_patches). Block: 128 threads = 1 thread per d_head element.
__global__ void k_pixtral_attn(const float* __restrict__ q,
                               const float* __restrict__ k,
                               const float* __restrict__ v,
                               float* __restrict__ out,
                               int n_patches, int n_heads, int d_head, float scale) {
    __shared__ float sh[32];
    const int h = blockIdx.x;
    const int pq = blockIdx.y;
    const int d = threadIdx.x;
    if (d >= d_head) return;

    const size_t head_stride = static_cast<size_t>(n_heads) * d_head;
    const float q_val = q[static_cast<size_t>(pq) * head_stride + static_cast<size_t>(h) * d_head + d];

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float o_acc = 0.0f;

    const float* k_base = k + static_cast<size_t>(h) * d_head + d;
    const float* v_base = v + static_cast<size_t>(h) * d_head + d;

    for (int pk = 0; pk < n_patches; ++pk) {
        const float k_val = k_base[static_cast<size_t>(pk) * head_stride];
        const float dot = block_sum(q_val * k_val, sh) * scale;
        const float m_new = fmaxf(m_max, dot);
        const float exp_old = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
        const float exp_cur = expf(dot - m_new);
        l_sum = l_sum * exp_old + exp_cur;
        const float v_val = v_base[static_cast<size_t>(pk) * head_stride];
        o_acc = o_acc * exp_old + exp_cur * v_val;
        m_max = m_new;
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    out[static_cast<size_t>(pq) * head_stride + static_cast<size_t>(h) * d_head + d] = o_acc * inv_l;
}

__global__ void k_swiglu_mul(const float* __restrict__ gate, const float* __restrict__ up,
                             float* __restrict__ out, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = gate[i];
    out[i] = (g / (1.0f + expf(-g))) * up[i];
}

__global__ void k_gelu_tanh(float* __restrict__ x, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = x[i];
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kCoeff = 0.044715f;
    x[i] = 0.5f * v * (1.0f + tanhf(kSqrt2OverPi * (v + kCoeff * v * v * v)));
}

// 2x2 unfold matching ggml_im2col on [ny, nx, C]:
// dst[(oy * p_x + ox) * (4 * C) + c * 4 + ky * 2 + kx] = src[((oy*2 + ky) * nx + (ox*2 + kx)) * C + c]
__global__ void k_pixtral_unfold_2x2(const float* __restrict__ src, float* __restrict__ dst,
                                     int nx, int p_x, int p_y, int C) {
    const int cell = blockIdx.x;
    const int oy = cell / p_x;
    const int ox = cell - oy * p_x;
    if (oy >= p_y) return;

    float* out = dst + static_cast<size_t>(cell) * (4 * C);
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        const int r00 = (oy * 2 + 0) * nx + (ox * 2 + 0);
        const int r01 = (oy * 2 + 0) * nx + (ox * 2 + 1);
        const int r10 = (oy * 2 + 1) * nx + (ox * 2 + 0);
        const int r11 = (oy * 2 + 1) * nx + (ox * 2 + 1);
        out[c * 4 + 0] = src[static_cast<size_t>(r00) * C + c];
        out[c * 4 + 1] = src[static_cast<size_t>(r01) * C + c];
        out[c * 4 + 2] = src[static_cast<size_t>(r10) * C + c];
        out[c * 4 + 3] = src[static_cast<size_t>(r11) * C + c];
    }
}

// Insert v.token_embd.img_break after each merged row (except the last).
// src: [p_y * p_x][D], dst: [p_y * p_x + p_y - 1][D].
__global__ void k_pixtral_insert_breaks(const float* __restrict__ src,
                                        const float* __restrict__ img_break,
                                        float* __restrict__ dst,
                                        int p_x, int p_y, int D) {
    const int out_row = blockIdx.x;
    const int n_out = p_x * p_y + p_y - 1;
    if (out_row >= n_out) return;

    const int stride = p_x + 1;
    const int ry = out_row / stride;
    const int rx = out_row - ry * stride;
    float* d = dst + static_cast<size_t>(out_row) * D;
    const float* s = (rx < p_x) ? (src + static_cast<size_t>(ry * p_x + rx) * D) : img_break;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        d[i] = s[i];
    }
}

// ---- Minimal GGUF v2/v3 reader for mmproj ----

struct GgufTensorInfo {
    std::string name;
    uint32_t qtype = 0;
    uint64_t offset = 0;
    std::vector<uint64_t> dims;
    size_t byte_size() const {
        size_t n = 1;
        for (auto d : dims) n *= static_cast<size_t>(d);
        if (qtype == 0) return n * 4;
        if (qtype == 1 || qtype == 30) return n * 2;
        return 0;
    }
};

struct MmprojMeta {
    int n_layers = 30;
    int v_dim = 2048;
    int v_heads = 16;
    int v_ff = 6144;
    int proj_dim = 3072;
    int patch_size = 14;
    int merge_size = 2;
    int longest_edge = 1540;
    float eps = 1e-5f;
    float rope_theta = 10000.0f;
    float mean[3] = {0.48145467f, 0.45782750f, 0.40821072f};
    float std[3]  = {0.26862955f, 0.26130259f, 0.27577710f};
};

static bool parse_mmproj_gguf(const char* path, MmprojMeta& meta,
                              std::unordered_map<std::string, GgufTensorInfo>& tensors,
                              uint64_t& data_offset, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = std::string("cannot open mmproj: ") + path;
        return false;
    }
    auto rd = [&](void* p, size_t n) -> bool { return bool(f.read(static_cast<char*>(p), n)); };
    auto rstr = [&](std::string& s) -> bool {
        uint64_t n = 0;
        if (!rd(&n, 8) || n > (1ULL << 24)) return false;
        s.resize(static_cast<size_t>(n));
        return rd(s.data(), static_cast<size_t>(n));
    };

    char magic[4];
    uint32_t ver = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (!rd(magic, 4) || std::memcmp(magic, "GGUF", 4) != 0 ||
        !rd(&ver, 4) || (ver != 2 && ver != 3) ||
        !rd(&n_tensors, 8) || !rd(&n_kv, 8)) {
        err = "invalid GGUF header in mmproj";
        return false;
    }

    auto skip_val = [&](uint32_t vt) -> bool {
        auto skip_scalar = [&](uint32_t t) -> bool {
            switch (t) {
                case 0: case 1: case 7: f.seekg(1, std::ios::cur); return bool(f);
                case 2: case 3: f.seekg(2, std::ios::cur); return bool(f);
                case 4: case 5: case 6: f.seekg(4, std::ios::cur); return bool(f);
                case 10: case 11: case 12: f.seekg(8, std::ios::cur); return bool(f);
                case 8: { std::string tmp; return rstr(tmp); }
                default: return false;
            }
        };
        if (vt != 9) return skip_scalar(vt);
        uint32_t et = 0; uint64_t cnt = 0;
        if (!rd(&et, 4) || !rd(&cnt, 8)) return false;
        for (uint64_t i = 0; i < cnt; ++i) {
            if (!skip_scalar(et)) return false;
        }
        return true;
    };

    uint32_t alignment = 32;
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t vt = 0;
        if (!rstr(key) || !rd(&vt, 4)) {
            err = "truncated GGUF metadata in mmproj";
            return false;
        }
        auto read_int = [&](int& dst) -> bool {
            if (vt == 4) { uint32_t v; if (!rd(&v, 4)) return false; dst = int(v); return true; }
            if (vt == 5) { int32_t v; if (!rd(&v, 4)) return false; dst = int(v); return true; }
            return skip_val(vt);
        };
        auto read_f32 = [&](float& dst) -> bool {
            if (vt == 6) { return rd(&dst, 4); }
            return skip_val(vt);
        };
        if (key == "general.alignment" && vt == 4) {
            if (!rd(&alignment, 4)) return false;
        } else if (key == "clip.vision.block_count") {
            if (!read_int(meta.n_layers)) return false;
        } else if (key == "clip.vision.embedding_length") {
            if (!read_int(meta.v_dim)) return false;
        } else if (key == "clip.vision.attention.head_count") {
            if (!read_int(meta.v_heads)) return false;
        } else if (key == "clip.vision.feed_forward_length") {
            if (!read_int(meta.v_ff)) return false;
        } else if (key == "clip.vision.projection_dim") {
            if (!read_int(meta.proj_dim)) return false;
        } else if (key == "clip.vision.patch_size") {
            if (!read_int(meta.patch_size)) return false;
        } else if (key == "clip.vision.spatial_merge_size") {
            if (!read_int(meta.merge_size)) return false;
        } else if (key == "clip.vision.preproc_image_size" || key == "clip.vision.image_size") {
            if (!read_int(meta.longest_edge)) return false;
        } else if (key == "clip.vision.attention.layer_norm_epsilon") {
            if (!read_f32(meta.eps)) return false;
        } else if (key == "clip.rope.freq_base") {
            if (!read_f32(meta.rope_theta)) return false;
        } else if ((key == "clip.vision.image_mean" || key == "clip.vision.image_std") && vt == 9) {
            uint32_t et = 0; uint64_t cnt = 0;
            if (!rd(&et, 4) || !rd(&cnt, 8) || et != 6 || cnt != 3) {
                err = "invalid image_mean/std array";
                return false;
            }
            float* dst = (key == "clip.vision.image_mean") ? meta.mean : meta.std;
            if (!rd(dst, 12)) return false;
        } else {
            if (!skip_val(vt)) {
                err = "unsupported GGUF kv type for " + key;
                return false;
            }
        }
    }

    for (uint64_t i = 0; i < n_tensors; ++i) {
        GgufTensorInfo ti;
        uint32_t nd = 0;
        if (!rstr(ti.name) || !rd(&nd, 4) || nd > 4) {
            err = "invalid tensor header in mmproj";
            return false;
        }
        ti.dims.resize(nd);
        if (!rd(ti.dims.data(), nd * 8) || !rd(&ti.qtype, 4) || !rd(&ti.offset, 8)) {
            err = "truncated tensor header in mmproj";
            return false;
        }
        tensors[ti.name] = std::move(ti);
    }

    const uint64_t pos = static_cast<uint64_t>(f.tellg());
    const uint64_t a = std::max<uint64_t>(alignment, 1);
    data_offset = (pos + a - 1) / a * a;
    return true;
}

struct PixtralLayer {
    const float* ln1 = nullptr;
    const float* ln2 = nullptr;
    const uint16_t* wq = nullptr;
    const uint16_t* wk = nullptr;
    const uint16_t* wv = nullptr;
    const uint16_t* wo = nullptr;
    const uint16_t* wgate = nullptr;
    const uint16_t* wup = nullptr;
    const uint16_t* wdown = nullptr;
};

struct PixtralCtx {
    MmprojMeta meta;
    hipStream_t stream = nullptr;
    hipblasHandle_t blas = nullptr;
    void* weight_arena = nullptr;
    size_t weight_bytes = 0;

    // Weights
    const float* patch_embd = nullptr;      // F32 [2048][588]
    const float* pre_ln = nullptr;          // F32 [2048]
    const float* mm_input_norm = nullptr;   // F32 [2048]
    const float* mm_patch_merger = nullptr; // F32 [2048][8192]
    const uint16_t* mm_1 = nullptr;         // BF16 [3072][2048]
    const uint16_t* mm_2 = nullptr;         // BF16 [3072][3072]
    const float* img_break = nullptr;       // F32 [3072]
    std::vector<PixtralLayer> layers;

    ~PixtralCtx() {
        if (weight_arena) (void)hipFree(weight_arena);
        if (blas) (void)hipblasDestroy(blas);
        if (stream) (void)hipStreamDestroy(stream);
    }
};

// Exact Pixtral longest-edge target size matching llama.cpp mtmd-image.cpp
static void pixtral_target_size(const MmprojMeta& m, int in_w, int in_h, int& out_w, int& out_h) {
    int w = in_w, h = in_h;
    const double ratio = double(std::max(w, h)) / double(m.longest_edge);
    if (ratio > 1.0) {
        w = std::max(1, static_cast<int>(std::nearbyint(w / ratio)));
        h = std::max(1, static_cast<int>(std::nearbyint(h / ratio)));
    }
    const int align = m.patch_size * m.merge_size;  // 28
    const int n_side = (m.longest_edge + align - 1) / align;
    const int64_t max_pixels = int64_t(n_side * align) * int64_t(n_side * align);
    const int long_edge = std::min(m.longest_edge, std::max(w, h));
    const float scale = std::min(float(long_edge) / float(w), float(long_edge) / float(h));
    auto ceil_align = [&](float x) { return std::max(align, int(std::ceil(x / float(align))) * align); };
    auto floor_align = [&](float x) { return std::max(align, int(std::floor(x / float(align))) * align); };

    int w_bar = ceil_align(w * scale);
    int h_bar = ceil_align(h * scale);
    if (int64_t(w_bar) * int64_t(h_bar) > max_pixels) {
        const float beta = std::sqrt(float(h) * float(w) / float(max_pixels));
        h_bar = floor_align(h / beta);
        w_bar = floor_align(w / beta);
    }
    out_w = w_bar;
    out_h = h_bar;
}

// OpenCV INTER_CUBIC float32 resize (a = -0.75, no antialiasing or clipping)
static std::vector<float> resize_bicubic_opencv_rgb(const uint8_t* src, int sw, int sh, int dw, int dh) {
    std::vector<float> out(static_cast<size_t>(dw) * dh * 3);
    if (sw == dw && sh == dh) {
        for (size_t i = 0; i < out.size(); ++i) out[i] = float(src[i]) / 255.0f;
        return out;
    }
    struct Filter { int idx[4]; float w[4]; };
    auto make_filters = [](int in_n, int out_n) {
        std::vector<Filter> res(out_n);
        const double scale = double(in_n) / double(out_n);
        constexpr float a = -0.75f;
        for (int i = 0; i < out_n; ++i) {
            const float pos = float((i + 0.5) * scale - 0.5);
            const int base = int(std::floor(pos));
            const float x = pos - base;
            const float y = 1.0f - x;
            auto& fl = res[i];
            for (int j = 0; j < 4; ++j) {
                fl.idx[j] = std::max(0, std::min(base + j - 1, in_n - 1));
            }
            fl.w[0] = a * x * y * y;
            fl.w[1] = ((a + 2.0f) * x - (a + 3.0f)) * x * x + 1.0f;
            fl.w[2] = ((a + 2.0f) * y - (a + 3.0f)) * y * y + 1.0f;
            fl.w[3] = 1.0f - fl.w[0] - fl.w[1] - fl.w[2];
        }
        return res;
    };
    const auto cols = make_filters(sw, dw);
    const auto rows = make_filters(sh, dh);
    size_t off = 0;
    for (int y = 0; y < dh; ++y) {
        const auto& rf = rows[y];
        for (int x = 0; x < dw; ++x) {
            const auto& cf = cols[x];
            float rgb[3] = {0.0f, 0.0f, 0.0f};
            for (int j = 0; j < 4; ++j) {
                const uint8_t* srow = src + static_cast<size_t>(rf.idx[j]) * sw * 3;
                for (int i = 0; i < 4; ++i) {
                    const uint8_t* px = srow + cf.idx[i] * 3;
                    const float w = cf.w[i] * rf.w[j];
                    rgb[0] += px[0] * w;
                    rgb[1] += px[1] * w;
                    rgb[2] += px[2] * w;
                }
            }
            out[off++] = rgb[0] / 255.0f;
            out[off++] = rgb[1] / 255.0f;
            out[off++] = rgb[2] / 255.0f;
        }
    }
    return out;
}

static bool gemm_bf16_precast(hipblasHandle_t blas, hipStream_t stream,
                              const uint16_t* W_bf16, const uint16_t* X_bf16, uint16_t* Y_bf16_scratch,
                              float* Y_f32, int n_in, int n_out, int T) {
    if (!tkn_lt::gemm_bf16_bf16_acc32(
            blas, stream, true, false, n_out, T, n_in,
            1.0f, W_bf16, n_in, 0,
            X_bf16, n_in, 0,
            0.0f, Y_bf16_scratch, n_out, 0, 1)) {
        return false;
    }
    const int64_t n = static_cast<int64_t>(T) * n_out;
    const int64_t n2 = (n + 1) / 2;
    k_bf16_to_f32<<<(n2 + 255) / 256, 256, 0, stream>>>(Y_bf16_scratch, Y_f32, n);
    return hipGetLastError() == hipSuccess;
}

static bool gemm_bf16_f32out(hipblasHandle_t blas, hipStream_t stream,
                             const uint16_t* W_bf16, const float* X_f32,
                             uint16_t* X_bf16_scratch, uint16_t* Y_bf16_scratch,
                             float* Y_f32, int n_in, int n_out, int T) {
    const int64_t x_elems = static_cast<int64_t>(T) * n_in;
    k_f32_to_bf16<<<(x_elems + 255) / 256, 256, 0, stream>>>(X_f32, X_bf16_scratch, x_elems);
    if (hipGetLastError() != hipSuccess) return false;
    return gemm_bf16_precast(blas, stream, W_bf16, X_bf16_scratch, Y_bf16_scratch, Y_f32, n_in, n_out, T);
}

static bool gemm_f32(hipblasHandle_t blas, hipStream_t stream,
                     const float* W_f32, const float* X_f32, float* Y_f32,
                     int n_in, int n_out, int T) {
    hipblasSetStream(blas, stream);
    const float alpha = 1.0f, beta = 0.0f;
    hipblasStatus_t st = hipblasSgemm(
        blas, HIPBLAS_OP_T, HIPBLAS_OP_N,
        n_out, T, n_in,
        &alpha,
        W_f32, n_in,
        X_f32, n_in,
        &beta,
        Y_f32, n_out);
    return st == HIPBLAS_STATUS_SUCCESS;
}

}  // namespace

extern "C" {

int tkn_vision_load(const char* mmproj_path, void** out_ctx, char* err_buf, size_t err_cap) {
    if (!mmproj_path || !out_ctx) {
        set_err(err_buf, err_cap, "null argument to tkn_vision_load");
        return static_cast<int>(hipErrorInvalidValue);
    }
    MmprojMeta meta;
    std::unordered_map<std::string, GgufTensorInfo> tmap;
    uint64_t data_off = 0;
    std::string perr;
    if (!parse_mmproj_gguf(mmproj_path, meta, tmap, data_off, perr)) {
        set_err(err_buf, err_cap, perr);
        return -1;
    }

    // Plan required tensors
    std::vector<std::string> names = {
        "v.patch_embd.weight", "v.pre_ln.weight",
        "mm.input_norm.weight", "mm.patch_merger.weight",
        "mm.1.weight", "mm.2.weight", "v.token_embd.img_break"
    };
    for (int i = 0; i < meta.n_layers; ++i) {
        std::string p = "v.blk." + std::to_string(i) + ".";
        for (const char* s : {"ln1.weight", "ln2.weight", "attn_q.weight", "attn_k.weight",
                              "attn_v.weight", "attn_out.weight",
                              "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"}) {
            names.push_back(p + s);
        }
    }

    auto align_up = [](size_t v) { return (v + 255) & ~size_t(255); };
    size_t total_bytes = 0;
    for (const auto& name : names) {
        auto it = tmap.find(name);
        if (it == tmap.end()) {
            set_err(err_buf, err_cap, "mmproj missing tensor: " + name);
            return -1;
        }
        total_bytes = align_up(total_bytes) + it->second.byte_size();
    }

    auto* ctx = new PixtralCtx();
    ctx->meta = meta;
    ctx->weight_bytes = total_bytes;
    if (hipStreamCreate(&ctx->stream) != hipSuccess ||
        hipblasCreate(&ctx->blas) != HIPBLAS_STATUS_SUCCESS ||
        hipMalloc(&ctx->weight_arena, total_bytes) != hipSuccess) {
        set_err(err_buf, err_cap, "HIP allocation failed for mmproj");
        delete ctx;
        return static_cast<int>(hipErrorOutOfMemory);
    }

    std::ifstream f(mmproj_path, std::ios::binary);
    if (!f) {
        set_err(err_buf, err_cap, "cannot reopen mmproj");
        delete ctx;
        return -1;
    }
    std::vector<uint8_t> stage(64 * 1024 * 1024);
    std::unordered_map<std::string, const void*> ptrs;
    size_t cur_off = 0;
    for (const auto& name : names) {
        const auto& ti = tmap[name];
        cur_off = align_up(cur_off);
        const size_t sz = ti.byte_size();
        uint8_t* dst = static_cast<uint8_t*>(ctx->weight_arena) + cur_off;
        f.seekg(static_cast<std::streamoff>(data_off + ti.offset), std::ios::beg);
        size_t done = 0;
        while (done < sz) {
            const size_t n = std::min(sz - done, stage.size());
            if (!f.read(reinterpret_cast<char*>(stage.data()), n)) {
                set_err(err_buf, err_cap, "read error on mmproj tensor " + name);
                delete ctx;
                return -1;
            }
            if (hipMemcpy(dst + done, stage.data(), n, hipMemcpyHostToDevice) != hipSuccess) {
                set_err(err_buf, err_cap, "hipMemcpy failed on mmproj tensor " + name);
                delete ctx;
                return -1;
            }
            done += n;
        }
        ptrs[name] = dst;
        cur_off += sz;
    }

    ctx->patch_embd      = static_cast<const float*>(ptrs["v.patch_embd.weight"]);
    ctx->pre_ln          = static_cast<const float*>(ptrs["v.pre_ln.weight"]);
    ctx->mm_input_norm   = static_cast<const float*>(ptrs["mm.input_norm.weight"]);
    ctx->mm_patch_merger = static_cast<const float*>(ptrs["mm.patch_merger.weight"]);
    ctx->mm_1            = static_cast<const uint16_t*>(ptrs["mm.1.weight"]);
    ctx->mm_2            = static_cast<const uint16_t*>(ptrs["mm.2.weight"]);
    ctx->img_break       = static_cast<const float*>(ptrs["v.token_embd.img_break"]);
    ctx->layers.resize(meta.n_layers);
    for (int i = 0; i < meta.n_layers; ++i) {
        std::string p = "v.blk." + std::to_string(i) + ".";
        auto& l = ctx->layers[i];
        l.ln1   = static_cast<const float*>(ptrs[p + "ln1.weight"]);
        l.ln2   = static_cast<const float*>(ptrs[p + "ln2.weight"]);
        l.wq    = static_cast<const uint16_t*>(ptrs[p + "attn_q.weight"]);
        l.wk    = static_cast<const uint16_t*>(ptrs[p + "attn_k.weight"]);
        l.wv    = static_cast<const uint16_t*>(ptrs[p + "attn_v.weight"]);
        l.wo    = static_cast<const uint16_t*>(ptrs[p + "attn_out.weight"]);
        l.wgate = static_cast<const uint16_t*>(ptrs[p + "ffn_gate.weight"]);
        l.wup   = static_cast<const uint16_t*>(ptrs[p + "ffn_up.weight"]);
        l.wdown = static_cast<const uint16_t*>(ptrs[p + "ffn_down.weight"]);
    }

    *out_ctx = ctx;
    return 0;
}

void tkn_vision_destroy(void* ctx) {
    delete static_cast<PixtralCtx*>(ctx);
}

size_t tkn_vision_mem_bytes(const void* ctx) {
    const auto* c = static_cast<const PixtralCtx*>(ctx);
    return c ? c->weight_bytes : 0;
}

void tkn_vision_geom(const void* ctx, int* align, int* longest_edge, int* max_tokens, int* proj_dim) {
    const auto* c = static_cast<const PixtralCtx*>(ctx);
    if (!c) return;
    const int al = c->meta.patch_size * c->meta.merge_size;
    const int side = (c->meta.longest_edge + al - 1) / al;
    if (align) *align = al;
    if (longest_edge) *longest_edge = c->meta.longest_edge;
    if (max_tokens) *max_tokens = side * side + side - 1;
    if (proj_dim) *proj_dim = c->meta.proj_dim;
}

int tkn_vision_predict_rows(const void* ctx, int w, int h, int* out_w, int* out_h, int* out_rows) {
    const auto* c = static_cast<const PixtralCtx*>(ctx);
    if (!c || w <= 0 || h <= 0) return -1;
    int rw = 0, rh = 0;
    pixtral_target_size(c->meta, w, h, rw, rh);
    const int px = rw / (c->meta.patch_size * c->meta.merge_size);
    const int py = rh / (c->meta.patch_size * c->meta.merge_size);
    if (out_w) *out_w = rw;
    if (out_h) *out_h = rh;
    if (out_rows) *out_rows = px * py + py - 1;
    return 0;
}

int tkn_vision_encode(void* vctx, const uint8_t* img_bytes, size_t img_len,
                      float* out_rows_host, int max_rows, int* out_n_rows,
                      double* out_prep_ms, double* out_tower_ms,
                      char* err_buf, size_t err_cap) {
    auto* ctx = static_cast<PixtralCtx*>(vctx);
    if (!ctx || !img_bytes || img_len == 0 || !out_rows_host || !out_n_rows) {
        set_err(err_buf, err_cap, "invalid arguments to tkn_vision_encode");
        return -1;
    }

    const auto t0 = std::chrono::steady_clock::now();
    int sw = 0, sh = 0, comp = 0;
    unsigned char* rgb = stbi_load_from_memory(
        img_bytes, static_cast<int>(img_len), &sw, &sh, &comp, 3);
    if (!rgb || sw <= 0 || sh <= 0) {
        set_err(err_buf, err_cap, "stb_image failed to decode image");
        return -1;
    }

    int dw = 0, dh = 0;
    pixtral_target_size(ctx->meta, sw, sh, dw, dh);
    const int ps = ctx->meta.patch_size;
    const int ms = ctx->meta.merge_size;
    const int nx = dw / ps;
    const int ny = dh / ps;
    const int n_patches = nx * ny;
    const int p_x = nx / ms;
    const int p_y = ny / ms;
    const int n_merged = p_x * p_y;
    const int n_out = n_merged + p_y - 1;
    if (n_out > max_rows) {
        stbi_image_free(rgb);
        set_err(err_buf, err_cap, "image rows exceed max_rows");
        return -1;
    }

    // OpenCV bicubic float32 resize + normalize + pack patches [n_patches][3 * 14 * 14]
    auto fimg = resize_bicubic_opencv_rgb(rgb, sw, sh, dw, dh);
    stbi_image_free(rgb);

    const int patch_dim = 3 * ps * ps;  // 588
    std::vector<float> patches_h(static_cast<size_t>(n_patches) * patch_dim);
    for (int py_i = 0; py_i < ny; ++py_i) {
        for (int px_i = 0; px_i < nx; ++px_i) {
            float* dst = patches_h.data() + static_cast<size_t>(py_i * nx + px_i) * patch_dim;
            for (int c = 0; c < 3; ++c) {
                const float mean_c = ctx->meta.mean[c];
                const float inv_std = 1.0f / ctx->meta.std[c];
                for (int ky = 0; ky < ps; ++ky) {
                    const int iy = py_i * ps + ky;
                    for (int kx = 0; kx < ps; ++kx) {
                        const int ix = px_i * ps + kx;
                        const float v = fimg[(static_cast<size_t>(iy) * dw + ix) * 3 + c];
                        dst[(c * ps + ky) * ps + kx] = (v - mean_c) * inv_std;
                    }
                }
            }
        }
    }
    const auto t1 = std::chrono::steady_clock::now();

    // Allocate transient GPU scratch for this image
    const int D = ctx->meta.v_dim;       // 2048
    const int FF = ctx->meta.v_ff;       // 6144
    const int H = ctx->meta.v_heads;     // 16
    const int HD = D / H;                // 128
    const int TD = ctx->meta.proj_dim;   // 3072
    const float eps = ctx->meta.eps;

    auto d_alloc = [](size_t bytes) -> void* {
        void* p = nullptr;
        if (hipMalloc(&p, std::max<size_t>(bytes, 256)) != hipSuccess) return nullptr;
        return p;
    };
    float* d_patches = static_cast<float*>(d_alloc(patches_h.size() * 4));
    float* d_cur     = static_cast<float*>(d_alloc(static_cast<size_t>(n_patches) * D * 4));
    float* d_norm    = static_cast<float*>(d_alloc(static_cast<size_t>(n_patches) * D * 4));
    float* d_q       = static_cast<float*>(d_alloc(static_cast<size_t>(n_patches) * D * 4));
    float* d_k       = static_cast<float*>(d_alloc(static_cast<size_t>(n_patches) * D * 4));
    float* d_v       = static_cast<float*>(d_alloc(static_cast<size_t>(n_patches) * D * 4));
    float* d_attn    = static_cast<float*>(d_alloc(static_cast<size_t>(n_patches) * D * 4));
    float* d_gate    = static_cast<float*>(d_alloc(static_cast<size_t>(n_patches) * FF * 4));
    float* d_up      = static_cast<float*>(d_alloc(static_cast<size_t>(n_patches) * FF * 4));
    uint16_t* d_bf16  = static_cast<uint16_t*>(d_alloc(static_cast<size_t>(n_patches) * std::max(FF, TD) * 2));
    uint16_t* d_ybf16 = static_cast<uint16_t*>(d_alloc(static_cast<size_t>(n_patches) * std::max(FF, TD) * 2));
    float* d_unfold   = static_cast<float*>(d_alloc(static_cast<size_t>(n_merged) * 4 * D * 4));
    float* d_merged   = static_cast<float*>(d_alloc(static_cast<size_t>(n_merged) * D * 4));
    float* d_proj1    = static_cast<float*>(d_alloc(static_cast<size_t>(n_merged) * TD * 4));
    float* d_proj2    = static_cast<float*>(d_alloc(static_cast<size_t>(n_merged) * TD * 4));
    float* d_out      = static_cast<float*>(d_alloc(static_cast<size_t>(n_out) * TD * 4));
    // Tiled strided-batched hipBLASLt BF16->BF16 (FP32 compute, ~41 TFLOPS on gfx1151, zero overflow!)
    const int BQ = (n_patches > 4096) ? 256 : 512;
    uint16_t* d_qh     = static_cast<uint16_t*>(d_alloc(static_cast<size_t>(n_patches) * D * 2));
    uint16_t* d_kh     = static_cast<uint16_t*>(d_alloc(static_cast<size_t>(n_patches) * D * 2));
    uint16_t* d_vh     = static_cast<uint16_t*>(d_alloc(static_cast<size_t>(n_patches) * D * 2));
    uint16_t* d_oh     = static_cast<uint16_t*>(d_alloc(static_cast<size_t>(n_patches) * D * 2));
    uint16_t* d_scores = static_cast<uint16_t*>(d_alloc(static_cast<size_t>(H) * BQ * n_patches * 2));
    uint16_t* d_prob   = static_cast<uint16_t*>(d_alloc(static_cast<size_t>(H) * BQ * n_patches * 2));

    auto free_all = [&]() {
        for (void* p : {static_cast<void*>(d_patches), static_cast<void*>(d_cur),
                        static_cast<void*>(d_norm), static_cast<void*>(d_q),
                        static_cast<void*>(d_k), static_cast<void*>(d_v),
                        static_cast<void*>(d_attn), static_cast<void*>(d_gate),
                        static_cast<void*>(d_up), static_cast<void*>(d_bf16),
                        static_cast<void*>(d_ybf16),
                        static_cast<void*>(d_unfold), static_cast<void*>(d_merged),
                        static_cast<void*>(d_proj1), static_cast<void*>(d_proj2),
                        static_cast<void*>(d_out), static_cast<void*>(d_qh),
                        static_cast<void*>(d_kh), static_cast<void*>(d_vh),
                        static_cast<void*>(d_oh), static_cast<void*>(d_scores),
                        static_cast<void*>(d_prob)}) {
            if (p) (void)hipFree(p);
        }
    };
    if (!d_patches || !d_cur || !d_norm || !d_q || !d_k || !d_v || !d_attn ||
        !d_gate || !d_up || !d_bf16 || !d_ybf16 || !d_unfold || !d_merged || !d_proj1 || !d_proj2 || !d_out ||
        !d_qh || !d_kh || !d_vh || !d_oh || !d_scores || !d_prob) {
        free_all();
        set_err(err_buf, err_cap, "HIP scratch OOM during Pixtral vision encode");
        return -1;
    }

    auto st = ctx->stream;
    bool ok = hipMemcpyAsync(d_patches, patches_h.data(), patches_h.size() * 4,
                             hipMemcpyHostToDevice, st) == hipSuccess;
    // Patch conv2d + pre_ln
    if (ok) ok = gemm_f32(ctx->blas, st, ctx->patch_embd, d_patches, d_cur, patch_dim, D, n_patches);
    if (ok) ok = tkn_rms_norm(d_cur, ctx->pre_ln, d_cur, n_patches, D, eps, st) == 0;

    // 30 Pixtral ViT blocks
    const float attn_scale = 1.0f / std::sqrt(float(HD));
    const dim3 rope_grid(H, n_patches, 1);
    const int64_t norm_elems = static_cast<int64_t>(n_patches) * D;
    const long long stride_qkv = static_cast<long long>(n_patches) * HD;
    for (int il = 0; ok && il < ctx->meta.n_layers; ++il) {
        const auto& l = ctx->layers[il];
        ok = tkn_rms_norm(d_cur, l.ln1, d_norm, n_patches, D, eps, st) == 0;
        if (ok) {
            k_f32_to_bf16<<<(norm_elems + 255) / 256, 256, 0, st>>>(d_norm, d_bf16, norm_elems);
            ok = hipGetLastError() == hipSuccess;
        }
        if (ok) ok = gemm_bf16_precast(ctx->blas, st, l.wq, d_bf16, d_ybf16, d_q, D, D, n_patches);
        if (ok) ok = gemm_bf16_precast(ctx->blas, st, l.wk, d_bf16, d_ybf16, d_k, D, D, n_patches);
        if (ok) ok = gemm_bf16_precast(ctx->blas, st, l.wv, d_bf16, d_ybf16, d_v, D, D, n_patches);
        if (ok) {
            k_pixtral_rope_2d<<<rope_grid, HD / 2, 0, st>>>(d_q, n_patches, nx, H, HD, ctx->meta.rope_theta);
            k_pixtral_rope_2d<<<rope_grid, HD / 2, 0, st>>>(d_k, n_patches, nx, H, HD, ctx->meta.rope_theta);
            k_nhd_f32_to_hnd_bf16<<<rope_grid, HD, 0, st>>>(d_q, d_qh, n_patches, H, HD);
            k_nhd_f32_to_hnd_bf16<<<rope_grid, HD, 0, st>>>(d_k, d_kh, n_patches, H, HD);
            k_nhd_f32_to_hnd_bf16<<<rope_grid, HD, 0, st>>>(d_v, d_vh, n_patches, H, HD);
            ok = hipGetLastError() == hipSuccess;
        }
        for (int q0 = 0; ok && q0 < n_patches; q0 += BQ) {
            const int bq = std::min(BQ, n_patches - q0);
            const long long stride_sp = static_cast<long long>(bq) * n_patches;
            if (!tkn_lt::gemm_bf16_bf16_acc32(
                    ctx->blas, st, true, false, n_patches, bq, HD,
                    attn_scale, d_kh, HD, stride_qkv,
                    d_qh + static_cast<size_t>(q0) * HD, HD, stride_qkv,
                    0.0f, d_scores, n_patches, stride_sp, H)) {
                ok = false; break;
            }
            k_softmax_bf16_to_bf16<<<H * bq, 256, 0, st>>>(d_scores, d_prob, n_patches);
            if (hipGetLastError() != hipSuccess) { ok = false; break; }
            if (!tkn_lt::gemm_bf16_bf16_acc32(
                    ctx->blas, st, false, false, HD, bq, n_patches,
                    1.0f, d_vh, HD, stride_qkv,
                    d_prob, n_patches, stride_sp,
                    0.0f, d_oh + static_cast<size_t>(q0) * HD, HD, stride_qkv, H)) {
                ok = false; break;
            }
        }
        if (ok) {
            k_hnd_to_nhd_bf16<<<rope_grid, HD, 0, st>>>(d_oh, d_bf16, n_patches, H, HD);
            ok = hipGetLastError() == hipSuccess;
        }
        if (ok) ok = gemm_bf16_precast(ctx->blas, st, l.wo, d_bf16, d_ybf16, d_norm, D, D, n_patches);
        if (ok) ok = tkn_add(d_cur, d_norm, n_patches * D, st) == 0;

        if (ok) ok = tkn_rms_norm(d_cur, l.ln2, d_norm, n_patches, D, eps, st) == 0;
        if (ok) {
            k_f32_to_bf16<<<(norm_elems + 255) / 256, 256, 0, st>>>(d_norm, d_bf16, norm_elems);
            ok = hipGetLastError() == hipSuccess;
        }
        if (ok) ok = gemm_bf16_precast(ctx->blas, st, l.wgate, d_bf16, d_ybf16, d_gate, D, FF, n_patches);
        if (ok) ok = gemm_bf16_precast(ctx->blas, st, l.wup, d_bf16, d_ybf16, d_up, D, FF, n_patches);
        if (ok) {
            const int64_t nff = static_cast<int64_t>(n_patches) * FF;
            k_swiglu_mul<<<(nff + 255) / 256, 256, 0, st>>>(d_gate, d_up, d_gate, nff);
            ok = hipGetLastError() == hipSuccess;
        }
        if (ok) ok = gemm_bf16_f32out(ctx->blas, st, l.wdown, d_gate, d_bf16, d_ybf16, d_norm, FF, D, n_patches);
        if (ok) ok = tkn_add(d_cur, d_norm, n_patches * D, st) == 0;
    }

    // 2x2 Patch merger + multimodal projector + [IMG_BREAK] insertion
    if (ok) ok = tkn_rms_norm(d_cur, ctx->mm_input_norm, d_cur, n_patches, D, eps, st) == 0;
    if (ok) {
        k_pixtral_unfold_2x2<<<n_merged, 256, 0, st>>>(d_cur, d_unfold, nx, p_x, p_y, D);
        ok = hipGetLastError() == hipSuccess;
    }
    if (ok) ok = gemm_f32(ctx->blas, st, ctx->mm_patch_merger, d_unfold, d_merged, 4 * D, D, n_merged);
    if (ok) ok = gemm_bf16_f32out(ctx->blas, st, ctx->mm_1, d_merged, d_bf16, d_ybf16, d_proj1, D, TD, n_merged);
    if (ok) {
        const int64_t np = static_cast<int64_t>(n_merged) * TD;
        k_gelu_tanh<<<(np + 255) / 256, 256, 0, st>>>(d_proj1, np);
        ok = hipGetLastError() == hipSuccess;
    }
    if (ok) ok = gemm_bf16_f32out(ctx->blas, st, ctx->mm_2, d_proj1, d_bf16, d_ybf16, d_proj2, TD, TD, n_merged);
    if (ok) {
        k_pixtral_insert_breaks<<<n_out, 256, 0, st>>>(d_proj2, ctx->img_break, d_out, p_x, p_y, TD);
        ok = hipGetLastError() == hipSuccess;
    }
    if (ok) {
        ok = hipMemcpyAsync(out_rows_host, d_out, static_cast<size_t>(n_out) * TD * 4,
                            hipMemcpyDeviceToHost, st) == hipSuccess;
    }
    if (ok) ok = hipStreamSynchronize(st) == hipSuccess;

    free_all();
    if (!ok) {
        set_err(err_buf, err_cap, "HIP error during Pixtral vision forward pass");
        return -1;
    }

    const auto t2 = std::chrono::steady_clock::now();
    *out_n_rows = n_out;
    if (out_prep_ms)  *out_prep_ms  = std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (out_tower_ms) *out_tower_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    return 0;
}

}  // extern "C"
