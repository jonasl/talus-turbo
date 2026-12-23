// GDP (Gated Delta Product, r = 3 Householder updates per token) HIP kernels for NemoChonk.
//
// Semantics follow llama.cpp src/models/nemochonk.cpp::build_gdp and ggml gated_delta_net:
// - Causal depthwise conv1d (k=4) + SiLU across concatenated [q(3072), k(9216), v(4608)] = 16896 channels
// - L2 norm on q and k with eps = 1e-6: x / sqrt(sum(x^2) + eps)
// - Rectangular transposed state S[H=24][d_v=64][d_k=128]:
//     decay exp(g) applied on update u = 0 only;
//     rank-1 Householder delta updates for u = 0, 1, 2;
//     output read on u = 2 only, scaled by 1/sqrt(d_k) (= 1/sqrt(128))
// - Mamba2 output gate * silu(gate_raw), followed by per-head RMSNorm(d_v=64, eps=1e-5) * ssm_norm
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <cmath>
#include <cstdint>

#include "talus_nemochonk_kernels.h"

namespace {

constexpr int WS = 32;

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
#define TKN_GDP_GFX11 1
#else
#define TKN_GDP_GFX11 0
#endif

inline int last() { return static_cast<int>(hipGetLastError()); }
inline hipStream_t S(void* s) { return reinterpret_cast<hipStream_t>(s); }

__device__ __forceinline__ float warp_sum(float v) {
#if TKN_GDP_GFX11
#define TKN_DPP(val, c) __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(val), c, 0xf, 0xf, false))
    v += TKN_DPP(v, 0x161);
    v += TKN_DPP(v, 0x162);
    v += TKN_DPP(v, 0x164);
    v += TKN_DPP(v, 0x168);
    v += __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(v), 0x76543210, 0xfedcba98, false, false));
#undef TKN_DPP
    return v;
#else
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, WS);
    return v;
#endif
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor(v, o, WS));
    return v;
}

typedef _Float16 f16x16 __attribute__((ext_vector_type(16)));
typedef float f32x8 __attribute__((ext_vector_type(8)));

__device__ __forceinline__ _Float16 hf_sat_f16(float v) {
    return static_cast<_Float16>(isnan(v) ? v : fminf(fmaxf(v, -65504.0f), 65504.0f));
}

struct block_q8_1 {
    __half2 ds;
    int8_t qs[32];
};

__device__ __forceinline__ float siluf_(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sigmoidf_(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float softplusf_(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

// Causal depthwise conv1d (kernel_size = 4) + SiLU on [q | k | v] without materializing concat.
__global__ void k_gdp_conv_silu(const float* __restrict__ q_raw,
                                const float* __restrict__ k_raw,
                                const float* __restrict__ v_raw,
                                float* __restrict__ conv_state,
                                const float* __restrict__ conv_w,
                                float* __restrict__ q_out,
                                float* __restrict__ k_out,
                                float* __restrict__ v_out,
                                int T, int c_q, int c_k, int c_v) {
    const int C = c_q + c_k + c_v;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    float* st = conv_state + static_cast<size_t>(c) * 3;
    float h0 = st[0];
    float h1 = st[1];
    float h2 = st[2];

    const float* w = conv_w + static_cast<size_t>(c) * 4;
    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];

    const float* src_base;
    float* dst_base;
    int stride;
    if (c < c_q) {
        src_base = q_raw + c;
        dst_base = q_out + c;
        stride = c_q;
    } else if (c < c_q + c_k) {
        const int lc = c - c_q;
        src_base = k_raw + lc;
        dst_base = k_out + lc;
        stride = c_k;
    } else {
        const int lc = c - c_q - c_k;
        src_base = v_raw + lc;
        dst_base = v_out + lc;
        stride = c_v;
    }

    for (int t = 0; t < T; ++t) {
        const float x = src_base[static_cast<size_t>(t) * stride];
        const float conv = fmaf(w0, h0, fmaf(w1, h1, fmaf(w2, h2, w3 * x)));
        dst_base[static_cast<size_t>(t) * stride] = siluf_(conv);
        h0 = h1;
        h1 = h2;
        h2 = x;
    }

    st[0] = h0;
    st[1] = h1;
    st[2] = h2;
}

// 2D T-parallel depthwise conv1d (k=4) + SiLU for prefill (T >= 32):
// Grid: ((C + 255) / 256, (T + 15) / 16), Block: 256. Eliminates the T=2048 sequential loop!
// Each thread processes up to 16 consecutive timesteps for one channel with registers h0,h1,h2.
__global__ void __launch_bounds__(256) k_gdp_conv_silu_prefill(
    const float* __restrict__ q_raw,
    const float* __restrict__ k_raw,
    const float* __restrict__ v_raw,
    float* __restrict__ conv_state,
    const float* __restrict__ conv_w,
    float* __restrict__ q_out,
    float* __restrict__ k_out,
    float* __restrict__ v_out,
    int T, int c_q, int c_k, int c_v) {
    const int C = c_q + c_k + c_v;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    const int t0 = blockIdx.y * 16;
    if (t0 >= T) return;
    const int t1 = min(T, t0 + 16);

    const float* src_base;
    float* dst_base;
    int stride;
    if (c < c_q) {
        src_base = q_raw + c;
        dst_base = q_out + c;
        stride = c_q;
    } else if (c < c_q + c_k) {
        const int lc = c - c_q;
        src_base = k_raw + lc;
        dst_base = k_out + lc;
        stride = c_k;
    } else {
        const int lc = c - c_q - c_k;
        src_base = v_raw + lc;
        dst_base = v_out + lc;
        stride = c_v;
    }

    const float* st = conv_state + static_cast<size_t>(c) * 3;
    float h0, h1, h2;
    if (t0 == 0) {
        h0 = st[0];
        h1 = st[1];
        h2 = st[2];
    } else {
        h0 = (t0 >= 3) ? src_base[static_cast<size_t>(t0 - 3) * stride] : st[t0];
        h1 = (t0 >= 2) ? src_base[static_cast<size_t>(t0 - 2) * stride] : st[t0 + 1];
        h2 = src_base[static_cast<size_t>(t0 - 1) * stride];
    }

    const float* w = conv_w + static_cast<size_t>(c) * 4;
    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];

    for (int t = t0; t < t1; ++t) {
        const float x = src_base[static_cast<size_t>(t) * stride];
        const float conv = fmaf(w0, h0, fmaf(w1, h1, fmaf(w2, h2, w3 * x)));
        dst_base[static_cast<size_t>(t) * stride] = siluf_(conv);
        h0 = h1;
        h1 = h2;
        h2 = x;
    }
}

__global__ void __launch_bounds__(256) k_gdp_conv_state_update(
    const float* __restrict__ q_raw,
    const float* __restrict__ k_raw,
    const float* __restrict__ v_raw,
    float* __restrict__ conv_state,
    int T, int c_q, int c_k, int c_v) {
    const int C = c_q + c_k + c_v;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    const float* src_base;
    int stride;
    if (c < c_q) {
        src_base = q_raw + c;
        stride = c_q;
    } else if (c < c_q + c_k) {
        src_base = k_raw + (c - c_q);
        stride = c_k;
    } else {
        src_base = v_raw + (c - c_q - c_k);
        stride = c_v;
    }
    float* st = conv_state + static_cast<size_t>(c) * 3;
    st[0] = src_base[static_cast<size_t>(T - 3) * stride];
    st[1] = src_base[static_cast<size_t>(T - 2) * stride];
    st[2] = src_base[static_cast<size_t>(T - 1) * stride];
}

// Fast register-resident GDP recurrence specialized for d_k = 128, d_v = 64 (NemoChonk Nano & Flash).
// Grid: H blocks. Block: 256 threads = 8 warps. Each warp owns 8 rows of S (32 regs/thread).
__global__ void k_gdp_step_128x64(const float* __restrict__ q_mixed,
                                  const float* __restrict__ k_mixed,
                                  const float* __restrict__ v_mixed,
                                  const float* __restrict__ alpha_raw,
                                  const float* __restrict__ beta_raw,
                                  const float* __restrict__ ssm_a,
                                  const float* __restrict__ dt_b,
                                  float* __restrict__ state,
                                  float* __restrict__ out,
                                  int T, int H, int r,
                                  float l2_eps, float decay_min) {
    constexpr int DK = 128;
    constexpr int DV = 64;
    constexpr int ROWS_PER_WARP = DV / 8;  // 8

    __shared__ float vec_sh[DK];
    __shared__ float norm_sh[8];

    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float* s_head = state + static_cast<size_t>(h) * DV * DK;
    float s_reg[ROWS_PER_WARP][4];
#pragma unroll
    for (int rloc = 0; rloc < ROWS_PER_WARP; ++rloc) {
        const int j = warp * ROWS_PER_WARP + rloc;
        const float* row = s_head + j * DK;
        s_reg[rloc][0] = row[lane];
        s_reg[rloc][1] = row[lane + 32];
        s_reg[rloc][2] = row[lane + 64];
        s_reg[rloc][3] = row[lane + 96];
    }

    const float a_val = ssm_a[h];
    const float dtb_val = dt_b[h];
    const float out_scale = rsqrtf(static_cast<float>(DK));

    for (int t = 0; t < T; ++t) {
        // Compute scalar decay g = softplus(alpha + dt_b) * ssm_a
        float g = softplusf_(alpha_raw[static_cast<size_t>(t) * H + h] + dtb_val) * a_val;
        if (decay_min < 0.0f) {
            g = fminf(fmaxf(g, decay_min), 0.0f);
        }
        const float decay = expf(g);

        // r Householder updates
        for (int u = 0; u < r; ++u) {
            // Load and L2-normalize k[t, u, h, 0..127]
            const float* k_src = k_mixed + (static_cast<size_t>(t) * r * H + static_cast<size_t>(u) * H + h) * DK;
            float sq = 0.0f;
            if (tid < DK) {
                const float kv = k_src[tid];
                vec_sh[tid] = kv;
                sq = kv * kv;
            }
            sq = warp_sum(sq);
            if (lane == 0) norm_sh[warp] = sq;
            __syncthreads();
            const float k_inv = rsqrtf(norm_sh[0] + norm_sh[1] + norm_sh[2] + norm_sh[3] + l2_eps);
            if (tid < DK) {
                vec_sh[tid] *= k_inv;
            }
            __syncthreads();

            const float k0 = vec_sh[lane];
            const float k1 = vec_sh[lane + 32];
            const float k2 = vec_sh[lane + 64];
            const float k3 = vec_sh[lane + 96];
            const float beta = sigmoidf_(beta_raw[(static_cast<size_t>(t) * r + u) * H + h]);
            const float* v_src = v_mixed + (static_cast<size_t>(t) * r * H + static_cast<size_t>(u) * H + h) * DV;

#pragma unroll
            for (int rloc = 0; rloc < ROWS_PER_WARP; ++rloc) {
                const int j = warp * ROWS_PER_WARP + rloc;
                if (u == 0) {
                    s_reg[rloc][0] *= decay;
                    s_reg[rloc][1] *= decay;
                    s_reg[rloc][2] *= decay;
                    s_reg[rloc][3] *= decay;
                }
                float pred = fmaf(s_reg[rloc][0], k0,
                             fmaf(s_reg[rloc][1], k1,
                             fmaf(s_reg[rloc][2], k2, s_reg[rloc][3] * k3)));
                pred = warp_sum(pred);
                const float delta = (v_src[j] - pred) * beta;
                s_reg[rloc][0] = fmaf(delta, k0, s_reg[rloc][0]);
                s_reg[rloc][1] = fmaf(delta, k1, s_reg[rloc][1]);
                s_reg[rloc][2] = fmaf(delta, k2, s_reg[rloc][2]);
                s_reg[rloc][3] = fmaf(delta, k3, s_reg[rloc][3]);
            }
            __syncthreads();
        }

        // Load and L2-normalize q[t, h, 0..127] and read output on final update
        const float* q_src = q_mixed + (static_cast<size_t>(t) * H + h) * DK;
        float sq = 0.0f;
        if (tid < DK) {
            const float qv = q_src[tid];
            vec_sh[tid] = qv;
            sq = qv * qv;
        }
        sq = warp_sum(sq);
        if (lane == 0) norm_sh[warp] = sq;
        __syncthreads();
        const float q_inv = rsqrtf(norm_sh[0] + norm_sh[1] + norm_sh[2] + norm_sh[3] + l2_eps);
        if (tid < DK) {
            vec_sh[tid] *= q_inv;
        }
        __syncthreads();

        const float q0 = vec_sh[lane];
        const float q1 = vec_sh[lane + 32];
        const float q2 = vec_sh[lane + 64];
        const float q3 = vec_sh[lane + 96];
        float* o_dst = out + (static_cast<size_t>(t) * H + h) * DV;

#pragma unroll
        for (int rloc = 0; rloc < ROWS_PER_WARP; ++rloc) {
            const int j = warp * ROWS_PER_WARP + rloc;
            float dot_q = fmaf(s_reg[rloc][0], q0,
                          fmaf(s_reg[rloc][1], q1,
                          fmaf(s_reg[rloc][2], q2, s_reg[rloc][3] * q3)));
            dot_q = warp_sum(dot_q);
            if (lane == 0) {
                o_dst[j] = dot_q * out_scale;
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int rloc = 0; rloc < ROWS_PER_WARP; ++rloc) {
        const int j = warp * ROWS_PER_WARP + rloc;
        float* row = s_head + j * DK;
        row[lane]      = s_reg[rloc][0];
        row[lane + 32] = s_reg[rloc][1];
        row[lane + 64] = s_reg[rloc][2];
        row[lane + 96] = s_reg[rloc][3];
    }
}

// Mamba2 output gate * silu(gate_raw), then per-head RMSNorm(d_v) * ssm_norm
// Grid: T * H blocks. Block: 64 threads (or 32 if d_v <= 32).
__global__ void k_gdp_gate_norm(const float* __restrict__ out,
                                const float* __restrict__ gate_raw,
                                const float* __restrict__ ssm_norm,
                                float* __restrict__ y,
                                int H, int d_v, float eps) {
    __shared__ float sh[8];
    const int blk = blockIdx.x;
    const int t = blk / H;
    const int h = blk - t * H;
    const int lane = threadIdx.x & 31;
    const int w = threadIdx.x >> 5;
    const int nw = (blockDim.x + 31) >> 5;

    const size_t base = (static_cast<size_t>(t) * H + h) * d_v;
    const float* o_row = out + base;
    const float* g_row = gate_raw + base;
    const float* n_row = ssm_norm + static_cast<size_t>(h) * d_v;
    float* y_row = y + base;

    float ss = 0.0f;
    for (int j = threadIdx.x; j < d_v; j += blockDim.x) {
        const float v = o_row[j] * siluf_(g_row[j]);
        y_row[j] = v;
        ss += v * v;
    }
    ss = warp_sum(ss);
    if (lane == 0) sh[w] = ss;
    __syncthreads();
    float tot = 0.0f;
    for (int i = 0; i < nw; ++i) tot += sh[i];
    const float inv = rsqrtf(tot / static_cast<float>(d_v) + eps);
    for (int j = threadIdx.x; j < d_v; j += blockDim.x) {
        y_row[j] = y_row[j] * inv * n_row[j];
    }
}

// Fused Mamba2 output gate * silu(gate_raw) + per-head RMSNorm(d_v) * ssm_norm + direct Q8_1 output!
// Grid: T * H blocks. Block: d_v threads (64 = 2 warps -> 2 exact Q8_1 blocks per head).
__global__ void k_gdp_gate_norm_q8(const float* __restrict__ out,
                                   const float* __restrict__ gate_raw,
                                   const float* __restrict__ ssm_norm,
                                   block_q8_1* __restrict__ out_q8,
                                   int H, int d_v, float eps) {
    __shared__ float sh[8];
    const int blk = blockIdx.x;
    const int t = blk / H;
    const int h = blk - t * H;
    const int lane = threadIdx.x & 31;
    const int w = threadIdx.x >> 5;
    const int nw = (blockDim.x + 31) >> 5;

    const size_t base = (static_cast<size_t>(t) * H + h) * d_v;
    const float* o_row = out + base;
    const float* g_row = gate_raw + base;
    const float* n_row = ssm_norm + static_cast<size_t>(h) * d_v;

    const int j = threadIdx.x;
    const float gated = o_row[j] * siluf_(g_row[j]);
    float ss = warp_sum(gated * gated);
    if (lane == 0) sh[w] = ss;
    __syncthreads();
    float tot = 0.0f;
    for (int i = 0; i < nw; ++i) tot += sh[i];
    const float inv = rsqrtf(tot / static_cast<float>(d_v) + eps);
    const float val = gated * inv * n_row[j];

    const float amax = warp_max(fabsf(val));
    const float d = amax / 127.0f;
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(val * inv_d);
    q = max(-127, min(127, q));
    const float s = d * warp_sum(static_cast<float>(q));

    const int nb_per_head = d_v >> 5;
    block_q8_1* dst = out_q8 + (static_cast<size_t>(t) * H + h) * nb_per_head + w;
    dst->qs[lane] = static_cast<int8_t>(q);
    if (lane == 0) dst->ds = __floats2half2_rn(d, s);
}

// Multi-slot batched conv1d + SiLU (1 token per slot across B independent slots).
// Grid: (ceil(C / 256), B).
__global__ void k_gdp_conv_silu_batch(const float* __restrict__ q_raw,
                                      const float* __restrict__ k_raw,
                                      const float* __restrict__ v_raw,
                                      float* const* __restrict__ conv_states_ptrs,
                                      const float* __restrict__ conv_w,
                                      float* __restrict__ q_out,
                                      float* __restrict__ k_out,
                                      float* __restrict__ v_out,
                                      int c_q, int c_k, int c_v) {
    const int C = c_q + c_k + c_v;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (c >= C) return;

    float* st = conv_states_ptrs[b] + static_cast<size_t>(c) * 3;
    const float h0 = st[0], h1 = st[1], h2 = st[2];
    const float* w = conv_w + static_cast<size_t>(c) * 4;

    float x;
    float* dst;
    if (c < c_q) {
        x = q_raw[static_cast<size_t>(b) * c_q + c];
        dst = &q_out[static_cast<size_t>(b) * c_q + c];
    } else if (c < c_q + c_k) {
        const int lc = c - c_q;
        x = k_raw[static_cast<size_t>(b) * c_k + lc];
        dst = &k_out[static_cast<size_t>(b) * c_k + lc];
    } else {
        const int lc = c - c_q - c_k;
        x = v_raw[static_cast<size_t>(b) * c_v + lc];
        dst = &v_out[static_cast<size_t>(b) * c_v + lc];
    }

    const float conv = fmaf(w[0], h0, fmaf(w[1], h1, fmaf(w[2], h2, w[3] * x)));
    *dst = siluf_(conv);
    st[0] = h1;
    st[1] = h2;
    st[2] = x;
}

// Multi-slot batched GDP step (1 token per slot across B independent slots).
// Grid: (H, B). Block: 256 threads = 8 warps.
__global__ void k_gdp_step_128x64_batch(const float* __restrict__ q_mixed,
                                        const float* __restrict__ k_mixed,
                                        const float* __restrict__ v_mixed,
                                        const float* __restrict__ alpha_raw,
                                        const float* __restrict__ beta_raw,
                                        const float* __restrict__ ssm_a,
                                        const float* __restrict__ dt_b,
                                        float* const* __restrict__ ssm_states_ptrs,
                                        float* __restrict__ out,
                                        int H, int r,
                                        float l2_eps, float decay_min) {
    constexpr int DK = 128;
    constexpr int DV = 64;
    constexpr int ROWS_PER_WARP = DV / 8;

    __shared__ float vec_sh[DK];
    __shared__ float norm_sh[8];

    const int h = blockIdx.x;
    const int b = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float* s_head = ssm_states_ptrs[b] + static_cast<size_t>(h) * DV * DK;
    float s_reg[ROWS_PER_WARP][4];
#pragma unroll
    for (int rloc = 0; rloc < ROWS_PER_WARP; ++rloc) {
        const int j = warp * ROWS_PER_WARP + rloc;
        const float* row = s_head + j * DK;
        s_reg[rloc][0] = row[lane];
        s_reg[rloc][1] = row[lane + 32];
        s_reg[rloc][2] = row[lane + 64];
        s_reg[rloc][3] = row[lane + 96];
    }

    float g = softplusf_(alpha_raw[static_cast<size_t>(b) * H + h] + dt_b[h]) * ssm_a[h];
    if (decay_min < 0.0f) {
        g = fminf(fmaxf(g, decay_min), 0.0f);
    }
    const float decay = expf(g);

    for (int u = 0; u < r; ++u) {
        const float* k_src = k_mixed + (static_cast<size_t>(b) * r * H + static_cast<size_t>(u) * H + h) * DK;
        float sq = 0.0f;
        if (tid < DK) {
            const float kv = k_src[tid];
            vec_sh[tid] = kv;
            sq = kv * kv;
        }
        sq = warp_sum(sq);
        if (lane == 0) norm_sh[warp] = sq;
        __syncthreads();
        const float k_inv = rsqrtf(norm_sh[0] + norm_sh[1] + norm_sh[2] + norm_sh[3] + l2_eps);
        if (tid < DK) vec_sh[tid] *= k_inv;
        __syncthreads();

        const float k0 = vec_sh[lane];
        const float k1 = vec_sh[lane + 32];
        const float k2 = vec_sh[lane + 64];
        const float k3 = vec_sh[lane + 96];
        const float beta = sigmoidf_(beta_raw[(static_cast<size_t>(b) * r + u) * H + h]);
        const float* v_src = v_mixed + (static_cast<size_t>(b) * r * H + static_cast<size_t>(u) * H + h) * DV;

#pragma unroll
        for (int rloc = 0; rloc < ROWS_PER_WARP; ++rloc) {
            const int j = warp * ROWS_PER_WARP + rloc;
            if (u == 0) {
                s_reg[rloc][0] *= decay;
                s_reg[rloc][1] *= decay;
                s_reg[rloc][2] *= decay;
                s_reg[rloc][3] *= decay;
            }
            float pred = fmaf(s_reg[rloc][0], k0,
                         fmaf(s_reg[rloc][1], k1,
                         fmaf(s_reg[rloc][2], k2, s_reg[rloc][3] * k3)));
            pred = warp_sum(pred);
            const float delta = (v_src[j] - pred) * beta;
            s_reg[rloc][0] = fmaf(delta, k0, s_reg[rloc][0]);
            s_reg[rloc][1] = fmaf(delta, k1, s_reg[rloc][1]);
            s_reg[rloc][2] = fmaf(delta, k2, s_reg[rloc][2]);
            s_reg[rloc][3] = fmaf(delta, k3, s_reg[rloc][3]);
        }
        __syncthreads();
    }

    const float* q_src = q_mixed + (static_cast<size_t>(b) * H + h) * DK;
    float sq = 0.0f;
    if (tid < DK) {
        const float qv = q_src[tid];
        vec_sh[tid] = qv;
        sq = qv * qv;
    }
    sq = warp_sum(sq);
    if (lane == 0) norm_sh[warp] = sq;
    __syncthreads();
    const float q_inv = rsqrtf(norm_sh[0] + norm_sh[1] + norm_sh[2] + norm_sh[3] + l2_eps);
    if (tid < DK) vec_sh[tid] *= q_inv;
    __syncthreads();

    const float q0 = vec_sh[lane];
    const float q1 = vec_sh[lane + 32];
    const float q2 = vec_sh[lane + 64];
    const float q3 = vec_sh[lane + 96];
    const float out_scale = rsqrtf(static_cast<float>(DK));
    float* o_dst = out + (static_cast<size_t>(b) * H + h) * DV;

#pragma unroll
    for (int rloc = 0; rloc < ROWS_PER_WARP; ++rloc) {
        const int j = warp * ROWS_PER_WARP + rloc;
        float dot_q = fmaf(s_reg[rloc][0], q0,
                      fmaf(s_reg[rloc][1], q1,
                      fmaf(s_reg[rloc][2], q2, s_reg[rloc][3] * q3)));
        dot_q = warp_sum(dot_q);
        if (lane == 0) o_dst[j] = dot_q * out_scale;
        float* row = s_head + j * DK;
        row[lane]      = s_reg[rloc][0];
        row[lane + 32] = s_reg[rloc][1];
        row[lane + 64] = s_reg[rloc][2];
        row[lane + 96] = s_reg[rloc][3];
    }
}

// Verify-window conv1d + SiLU saving post-token conv_state after every token t in 0..T-1.
__device__ __forceinline__ void d_gdp_conv_silu_snaps(
    const float* __restrict__ q_raw,
    const float* __restrict__ k_raw,
    const float* __restrict__ v_raw,
    float* __restrict__ conv_state,
    float* __restrict__ conv_snaps,
    const float* __restrict__ conv_w,
    float* __restrict__ q_out,
    float* __restrict__ k_out,
    float* __restrict__ v_out,
    int T, int c_q, int c_k, int c_v) {
    const int C = c_q + c_k + c_v;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    float* st = conv_state + static_cast<size_t>(c) * 3;
    float h0 = st[0], h1 = st[1], h2 = st[2];
    const float* w = conv_w + static_cast<size_t>(c) * 4;
    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];

    const float* src_base;
    float* dst_base;
    int stride;
    if (c < c_q) {
        src_base = q_raw + c;
        dst_base = q_out + c;
        stride = c_q;
    } else if (c < c_q + c_k) {
        const int lc = c - c_q;
        src_base = k_raw + lc;
        dst_base = k_out + lc;
        stride = c_k;
    } else {
        const int lc = c - c_q - c_k;
        src_base = v_raw + lc;
        dst_base = v_out + lc;
        stride = c_v;
    }

    const size_t snap_stride = static_cast<size_t>(C) * 3;
    for (int t = 0; t < T; ++t) {
        const float x = src_base[static_cast<size_t>(t) * stride];
        const float conv = fmaf(w0, h0, fmaf(w1, h1, fmaf(w2, h2, w3 * x)));
        dst_base[static_cast<size_t>(t) * stride] = siluf_(conv);
        h0 = h1;
        h1 = h2;
        h2 = x;
        float* sn = conv_snaps + static_cast<size_t>(t) * snap_stride + static_cast<size_t>(c) * 3;
        sn[0] = h0;
        sn[1] = h1;
        sn[2] = h2;
    }

    st[0] = h0;
    st[1] = h1;
    st[2] = h2;
}

__global__ void k_gdp_conv_silu_snaps(const float* __restrict__ q_raw,
                                      const float* __restrict__ k_raw,
                                      const float* __restrict__ v_raw,
                                      float* __restrict__ conv_state,
                                      float* __restrict__ conv_snaps,
                                      const float* __restrict__ conv_w,
                                      float* __restrict__ q_out,
                                      float* __restrict__ k_out,
                                      float* __restrict__ v_out,
                                      int T, int c_q, int c_k, int c_v) {
    d_gdp_conv_silu_snaps(q_raw, k_raw, v_raw, conv_state, conv_snaps, conv_w, q_out, k_out, v_out, T, c_q, c_k, c_v);
}

__global__ void k_gdp_conv_silu_snaps_view(const float* __restrict__ q_raw,
                                           const float* __restrict__ k_raw,
                                           const float* __restrict__ v_raw,
                                           const tkn_slot_view_t* __restrict__ view,
                                           int layer_idx,
                                           float* __restrict__ conv_snaps,
                                           const float* __restrict__ conv_w,
                                           float* __restrict__ q_out,
                                           float* __restrict__ k_out,
                                           float* __restrict__ v_out,
                                           int T, int c_q, int c_k, int c_v) {
    d_gdp_conv_silu_snaps(q_raw, k_raw, v_raw, view->gdp_conv[layer_idx], conv_snaps, conv_w, q_out, k_out, v_out, T, c_q, c_k, c_v);
}

// Verify-window GDP step saving post-token ssm_state after every token t in 0..T-1.
__device__ __forceinline__ void d_gdp_step_128x64_snaps(
    const float* __restrict__ q_mixed,
    const float* __restrict__ k_mixed,
    const float* __restrict__ v_mixed,
    const float* __restrict__ alpha_raw,
    const float* __restrict__ beta_raw,
    const float* __restrict__ ssm_a,
    const float* __restrict__ dt_b,
    float* __restrict__ state,
    float* __restrict__ ssm_snaps,
    float* __restrict__ out,
    int T, int H, int r,
    float l2_eps, float decay_min) {
    constexpr int DK = 128;
    constexpr int DV = 64;
    constexpr int ROWS_PER_WARP = DV / 8;

    __shared__ float vec_sh[DK];
    __shared__ float norm_sh[8];

    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float* s_head = state + static_cast<size_t>(h) * DV * DK;
    float s_reg[ROWS_PER_WARP][4];
#pragma unroll
    for (int rloc = 0; rloc < ROWS_PER_WARP; ++rloc) {
        const int j = warp * ROWS_PER_WARP + rloc;
        const float* row = s_head + j * DK;
        s_reg[rloc][0] = row[lane];
        s_reg[rloc][1] = row[lane + 32];
        s_reg[rloc][2] = row[lane + 64];
        s_reg[rloc][3] = row[lane + 96];
    }

    const float a_val = ssm_a[h];
    const float dtb_val = dt_b[h];
    const float out_scale = rsqrtf(static_cast<float>(DK));
    const size_t snap_stride = static_cast<size_t>(H) * DV * DK;

    for (int t = 0; t < T; ++t) {
        float g = softplusf_(alpha_raw[static_cast<size_t>(t) * H + h] + dtb_val) * a_val;
        if (decay_min < 0.0f) {
            g = fminf(fmaxf(g, decay_min), 0.0f);
        }
        const float decay = expf(g);

        for (int u = 0; u < r; ++u) {
            const float* k_src = k_mixed + (static_cast<size_t>(t) * r * H + static_cast<size_t>(u) * H + h) * DK;
            float sq = 0.0f;
            if (tid < DK) {
                const float kv = k_src[tid];
                vec_sh[tid] = kv;
                sq = kv * kv;
            }
            sq = warp_sum(sq);
            if (lane == 0) norm_sh[warp] = sq;
            __syncthreads();
            const float k_inv = rsqrtf(norm_sh[0] + norm_sh[1] + norm_sh[2] + norm_sh[3] + l2_eps);
            if (tid < DK) vec_sh[tid] *= k_inv;
            __syncthreads();

            const float k0 = vec_sh[lane];
            const float k1 = vec_sh[lane + 32];
            const float k2 = vec_sh[lane + 64];
            const float k3 = vec_sh[lane + 96];
            const float beta = sigmoidf_(beta_raw[(static_cast<size_t>(t) * r + u) * H + h]);
            const float* v_src = v_mixed + (static_cast<size_t>(t) * r * H + static_cast<size_t>(u) * H + h) * DV;

#pragma unroll
            for (int rloc = 0; rloc < ROWS_PER_WARP; ++rloc) {
                const int j = warp * ROWS_PER_WARP + rloc;
                if (u == 0) {
                    s_reg[rloc][0] *= decay;
                    s_reg[rloc][1] *= decay;
                    s_reg[rloc][2] *= decay;
                    s_reg[rloc][3] *= decay;
                }
                float pred = fmaf(s_reg[rloc][0], k0,
                             fmaf(s_reg[rloc][1], k1,
                             fmaf(s_reg[rloc][2], k2, s_reg[rloc][3] * k3)));
                pred = warp_sum(pred);
                const float delta = (v_src[j] - pred) * beta;
                s_reg[rloc][0] = fmaf(delta, k0, s_reg[rloc][0]);
                s_reg[rloc][1] = fmaf(delta, k1, s_reg[rloc][1]);
                s_reg[rloc][2] = fmaf(delta, k2, s_reg[rloc][2]);
                s_reg[rloc][3] = fmaf(delta, k3, s_reg[rloc][3]);
            }
            __syncthreads();
        }

        const float* q_src = q_mixed + (static_cast<size_t>(t) * H + h) * DK;
        float sq = 0.0f;
        if (tid < DK) {
            const float qv = q_src[tid];
            vec_sh[tid] = qv;
            sq = qv * qv;
        }
        sq = warp_sum(sq);
        if (lane == 0) norm_sh[warp] = sq;
        __syncthreads();
        const float q_inv = rsqrtf(norm_sh[0] + norm_sh[1] + norm_sh[2] + norm_sh[3] + l2_eps);
        if (tid < DK) vec_sh[tid] *= q_inv;
        __syncthreads();

        const float q0 = vec_sh[lane];
        const float q1 = vec_sh[lane + 32];
        const float q2 = vec_sh[lane + 64];
        const float q3 = vec_sh[lane + 96];
        float* o_dst = out + (static_cast<size_t>(t) * H + h) * DV;
        float* sn_head = ssm_snaps + static_cast<size_t>(t) * snap_stride + static_cast<size_t>(h) * DV * DK;

#pragma unroll
        for (int rloc = 0; rloc < ROWS_PER_WARP; ++rloc) {
            const int j = warp * ROWS_PER_WARP + rloc;
            float dot_q = fmaf(s_reg[rloc][0], q0,
                          fmaf(s_reg[rloc][1], q1,
                          fmaf(s_reg[rloc][2], q2, s_reg[rloc][3] * q3)));
            dot_q = warp_sum(dot_q);
            if (lane == 0) o_dst[j] = dot_q * out_scale;
            float* srow = sn_head + j * DK;
            srow[lane]      = s_reg[rloc][0];
            srow[lane + 32] = s_reg[rloc][1];
            srow[lane + 64] = s_reg[rloc][2];
            srow[lane + 96] = s_reg[rloc][3];
        }
        __syncthreads();
    }

#pragma unroll
    for (int rloc = 0; rloc < ROWS_PER_WARP; ++rloc) {
        const int j = warp * ROWS_PER_WARP + rloc;
        float* row = s_head + j * DK;
        row[lane]      = s_reg[rloc][0];
        row[lane + 32] = s_reg[rloc][1];
        row[lane + 64] = s_reg[rloc][2];
        row[lane + 96] = s_reg[rloc][3];
    }
}

__global__ void k_gdp_step_128x64_snaps(const float* __restrict__ q_mixed,
                                        const float* __restrict__ k_mixed,
                                        const float* __restrict__ v_mixed,
                                        const float* __restrict__ alpha_raw,
                                        const float* __restrict__ beta_raw,
                                        const float* __restrict__ ssm_a,
                                        const float* __restrict__ dt_b,
                                        float* __restrict__ state,
                                        float* __restrict__ ssm_snaps,
                                        float* __restrict__ out,
                                        int T, int H, int r,
                                        float l2_eps, float decay_min) {
    d_gdp_step_128x64_snaps(q_mixed, k_mixed, v_mixed, alpha_raw, beta_raw, ssm_a, dt_b,
                            state, ssm_snaps, out, T, H, r, l2_eps, decay_min);
}

__global__ void k_gdp_step_128x64_snaps_view(const float* __restrict__ q_mixed,
                                             const float* __restrict__ k_mixed,
                                             const float* __restrict__ v_mixed,
                                             const float* __restrict__ alpha_raw,
                                             const float* __restrict__ beta_raw,
                                             const float* __restrict__ ssm_a,
                                             const float* __restrict__ dt_b,
                                             const tkn_slot_view_t* __restrict__ view,
                                             int layer_idx,
                                             float* __restrict__ ssm_snaps,
                                             float* __restrict__ out,
                                             int T, int H, int r,
                                             float l2_eps, float decay_min) {
    d_gdp_step_128x64_snaps(q_mixed, k_mixed, v_mixed, alpha_raw, beta_raw, ssm_a, dt_b,
                            view->gdp_ssm[layer_idx], ssm_snaps, out, T, H, r, l2_eps, decay_min);
}

// Tree-verification conv1d + SiLU saving post-node conv_state for every topological tree node t in 0..T-1.
// `parent_d[0] = -1`, `0 <= parent_d[t] < t`; reloads parent snapshot only when `parent_d[t] != t - 1`.
// Does not mutate `conv_state` in place (caller commits winning leaf snapshot on accept).
__device__ __forceinline__ void d_gdp_conv_silu_tree_snaps(
    const float* __restrict__ q_raw,
    const float* __restrict__ k_raw,
    const float* __restrict__ v_raw,
    const float* __restrict__ conv_state,
    float* __restrict__ conv_snaps,
    const float* __restrict__ conv_w,
    const int32_t* __restrict__ parent_d,
    float* __restrict__ q_out,
    float* __restrict__ k_out,
    float* __restrict__ v_out,
    int T, int c_q, int c_k, int c_v) {
    const int C = c_q + c_k + c_v;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    const float* st0 = conv_state + static_cast<size_t>(c) * 3;
    float h0 = st0[0], h1 = st0[1], h2 = st0[2];
    const float* w = conv_w + static_cast<size_t>(c) * 4;
    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];

    const float* src_base;
    float* dst_base;
    int stride;
    if (c < c_q) {
        src_base = q_raw + c;
        dst_base = q_out + c;
        stride = c_q;
    } else if (c < c_q + c_k) {
        const int lc = c - c_q;
        src_base = k_raw + lc;
        dst_base = k_out + lc;
        stride = c_k;
    } else {
        const int lc = c - c_q - c_k;
        src_base = v_raw + lc;
        dst_base = v_out + lc;
        stride = c_v;
    }

    const size_t snap_stride = static_cast<size_t>(C) * 3;
    for (int t = 0; t < T; ++t) {
        if (t > 0) {
            const int p = parent_d[t];
            if (p != t - 1) {
                const float* psrc = (p < 0) ? st0 : (conv_snaps + static_cast<size_t>(p) * snap_stride + static_cast<size_t>(c) * 3);
                h0 = psrc[0];
                h1 = psrc[1];
                h2 = psrc[2];
            }
        }
        const float x = src_base[static_cast<size_t>(t) * stride];
        const float conv = fmaf(w0, h0, fmaf(w1, h1, fmaf(w2, h2, w3 * x)));
        dst_base[static_cast<size_t>(t) * stride] = siluf_(conv);
        h0 = h1;
        h1 = h2;
        h2 = x;
        float* sn = conv_snaps + static_cast<size_t>(t) * snap_stride + static_cast<size_t>(c) * 3;
        sn[0] = h0;
        sn[1] = h1;
        sn[2] = h2;
    }
}

__global__ void k_gdp_conv_silu_tree_snaps(
    const float* __restrict__ q_raw, const float* __restrict__ k_raw, const float* __restrict__ v_raw,
    const float* __restrict__ conv_state, float* __restrict__ conv_snaps, const float* __restrict__ conv_w,
    const int32_t* __restrict__ parent_d, float* __restrict__ q_out, float* __restrict__ k_out,
    float* __restrict__ v_out, int T, int c_q, int c_k, int c_v) {
    d_gdp_conv_silu_tree_snaps(q_raw, k_raw, v_raw, conv_state, conv_snaps, conv_w, parent_d,
                               q_out, k_out, v_out, T, c_q, c_k, c_v);
}

__global__ void k_gdp_conv_silu_tree_snaps_view(
    const float* __restrict__ q_raw, const float* __restrict__ k_raw, const float* __restrict__ v_raw,
    const tkn_slot_view_t* __restrict__ view, int layer_idx, float* __restrict__ conv_snaps,
    const float* __restrict__ conv_w, const int32_t* __restrict__ parent_d,
    float* __restrict__ q_out, float* __restrict__ k_out, float* __restrict__ v_out,
    int T, int c_q, int c_k, int c_v) {
    d_gdp_conv_silu_tree_snaps(q_raw, k_raw, v_raw, view->gdp_conv[layer_idx], conv_snaps, conv_w,
                               parent_d, q_out, k_out, v_out, T, c_q, c_k, c_v);
}

// Tree-verification GDP step saving post-node ssm_state for every topological tree node t in 0..T-1.
// Keeps `s_reg` in registers along contiguous DFS chains (`parent_d[t] == t - 1`) and reloads from
// `ssm_snaps[parent_d[t]]` only on branch backtracks. Does not mutate `state` in place.
__device__ __forceinline__ void d_gdp_step_128x64_tree_snaps(
    const float* __restrict__ q_mixed,
    const float* __restrict__ k_mixed,
    const float* __restrict__ v_mixed,
    const float* __restrict__ alpha_raw,
    const float* __restrict__ beta_raw,
    const float* __restrict__ ssm_a,
    const float* __restrict__ dt_b,
    const float* __restrict__ state,
    float* __restrict__ ssm_snaps,
    const int32_t* __restrict__ parent_d,
    float* __restrict__ out,
    int T, int H, int r,
    float l2_eps, float decay_min) {
    constexpr int DK = 128;
    constexpr int DV = 64;
    constexpr int ROWS_PER_WARP = DV / 8;

    __shared__ float vec_sh[DK];
    __shared__ float norm_sh[8];

    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float* s_head = state + static_cast<size_t>(h) * DV * DK;
    float s_reg[ROWS_PER_WARP][4];
#pragma unroll
    for (int rloc = 0; rloc < ROWS_PER_WARP; ++rloc) {
        const int j = warp * ROWS_PER_WARP + rloc;
        const float* row = s_head + j * DK;
        s_reg[rloc][0] = row[lane];
        s_reg[rloc][1] = row[lane + 32];
        s_reg[rloc][2] = row[lane + 64];
        s_reg[rloc][3] = row[lane + 96];
    }

    const float a_val = ssm_a[h];
    const float dtb_val = dt_b[h];
    const float out_scale = rsqrtf(static_cast<float>(DK));
    const size_t snap_stride = static_cast<size_t>(H) * DV * DK;

    for (int t = 0; t < T; ++t) {
        if (t > 0) {
            const int p = parent_d[t];
            if (p != t - 1) {
                const float* p_head = (p < 0)
                    ? s_head
                    : (ssm_snaps + static_cast<size_t>(p) * snap_stride + static_cast<size_t>(h) * DV * DK);
#pragma unroll
                for (int rloc = 0; rloc < ROWS_PER_WARP; ++rloc) {
                    const int j = warp * ROWS_PER_WARP + rloc;
                    const float* row = p_head + j * DK;
                    s_reg[rloc][0] = row[lane];
                    s_reg[rloc][1] = row[lane + 32];
                    s_reg[rloc][2] = row[lane + 64];
                    s_reg[rloc][3] = row[lane + 96];
                }
            }
        }

        float g = softplusf_(alpha_raw[static_cast<size_t>(t) * H + h] + dtb_val) * a_val;
        if (decay_min < 0.0f) {
            g = fminf(fmaxf(g, decay_min), 0.0f);
        }
        const float decay = expf(g);

        for (int u = 0; u < r; ++u) {
            const float* k_src = k_mixed + (static_cast<size_t>(t) * r * H + static_cast<size_t>(u) * H + h) * DK;
            float sq = 0.0f;
            if (tid < DK) {
                const float kv = k_src[tid];
                vec_sh[tid] = kv;
                sq = kv * kv;
            }
            sq = warp_sum(sq);
            if (lane == 0) norm_sh[warp] = sq;
            __syncthreads();
            const float k_inv = rsqrtf(norm_sh[0] + norm_sh[1] + norm_sh[2] + norm_sh[3] + l2_eps);
            if (tid < DK) vec_sh[tid] *= k_inv;
            __syncthreads();

            const float k0 = vec_sh[lane];
            const float k1 = vec_sh[lane + 32];
            const float k2 = vec_sh[lane + 64];
            const float k3 = vec_sh[lane + 96];
            const float beta = sigmoidf_(beta_raw[(static_cast<size_t>(t) * r + u) * H + h]);
            const float* v_src = v_mixed + (static_cast<size_t>(t) * r * H + static_cast<size_t>(u) * H + h) * DV;

#pragma unroll
            for (int rloc = 0; rloc < ROWS_PER_WARP; ++rloc) {
                const int j = warp * ROWS_PER_WARP + rloc;
                if (u == 0) {
                    s_reg[rloc][0] *= decay;
                    s_reg[rloc][1] *= decay;
                    s_reg[rloc][2] *= decay;
                    s_reg[rloc][3] *= decay;
                }
                float pred = fmaf(s_reg[rloc][0], k0,
                             fmaf(s_reg[rloc][1], k1,
                             fmaf(s_reg[rloc][2], k2, s_reg[rloc][3] * k3)));
                pred = warp_sum(pred);
                const float delta = (v_src[j] - pred) * beta;
                s_reg[rloc][0] = fmaf(delta, k0, s_reg[rloc][0]);
                s_reg[rloc][1] = fmaf(delta, k1, s_reg[rloc][1]);
                s_reg[rloc][2] = fmaf(delta, k2, s_reg[rloc][2]);
                s_reg[rloc][3] = fmaf(delta, k3, s_reg[rloc][3]);
            }
            __syncthreads();
        }

        const float* q_src = q_mixed + (static_cast<size_t>(t) * H + h) * DK;
        float sq = 0.0f;
        if (tid < DK) {
            const float qv = q_src[tid];
            vec_sh[tid] = qv;
            sq = qv * qv;
        }
        sq = warp_sum(sq);
        if (lane == 0) norm_sh[warp] = sq;
        __syncthreads();
        const float q_inv = rsqrtf(norm_sh[0] + norm_sh[1] + norm_sh[2] + norm_sh[3] + l2_eps);
        if (tid < DK) vec_sh[tid] *= q_inv;
        __syncthreads();

        const float q0 = vec_sh[lane];
        const float q1 = vec_sh[lane + 32];
        const float q2 = vec_sh[lane + 64];
        const float q3 = vec_sh[lane + 96];
        float* o_dst = out + (static_cast<size_t>(t) * H + h) * DV;
        float* sn_head = ssm_snaps + static_cast<size_t>(t) * snap_stride + static_cast<size_t>(h) * DV * DK;

#pragma unroll
        for (int rloc = 0; rloc < ROWS_PER_WARP; ++rloc) {
            const int j = warp * ROWS_PER_WARP + rloc;
            float dot_q = fmaf(s_reg[rloc][0], q0,
                          fmaf(s_reg[rloc][1], q1,
                          fmaf(s_reg[rloc][2], q2, s_reg[rloc][3] * q3)));
            dot_q = warp_sum(dot_q);
            if (lane == 0) o_dst[j] = dot_q * out_scale;
            float* srow = sn_head + j * DK;
            srow[lane]      = s_reg[rloc][0];
            srow[lane + 32] = s_reg[rloc][1];
            srow[lane + 64] = s_reg[rloc][2];
            srow[lane + 96] = s_reg[rloc][3];
        }
        __syncthreads();
    }
}

__global__ void k_gdp_step_128x64_tree_snaps(
    const float* __restrict__ q_mixed, const float* __restrict__ k_mixed, const float* __restrict__ v_mixed,
    const float* __restrict__ alpha_raw, const float* __restrict__ beta_raw,
    const float* __restrict__ ssm_a, const float* __restrict__ dt_b,
    const float* __restrict__ state, float* __restrict__ ssm_snaps, const int32_t* __restrict__ parent_d,
    float* __restrict__ out, int T, int H, int r, float l2_eps, float decay_min) {
    d_gdp_step_128x64_tree_snaps(q_mixed, k_mixed, v_mixed, alpha_raw, beta_raw, ssm_a, dt_b,
                                 state, ssm_snaps, parent_d, out, T, H, r, l2_eps, decay_min);
}

__global__ void k_gdp_step_128x64_tree_snaps_view(
    const float* __restrict__ q_mixed, const float* __restrict__ k_mixed, const float* __restrict__ v_mixed,
    const float* __restrict__ alpha_raw, const float* __restrict__ beta_raw,
    const float* __restrict__ ssm_a, const float* __restrict__ dt_b,
    const tkn_slot_view_t* __restrict__ view, int layer_idx,
    float* __restrict__ ssm_snaps, const int32_t* __restrict__ parent_d,
    float* __restrict__ out, int T, int H, int r, float l2_eps, float decay_min) {
    d_gdp_step_128x64_tree_snaps(q_mixed, k_mixed, v_mixed, alpha_raw, beta_raw, ssm_a, dt_b,
                                 view->gdp_ssm[layer_idx], ssm_snaps, parent_d, out, T, H, r,
                                 l2_eps, decay_min);
}

// ---- Chunked WY + Wave32 FP16 WMMA GDP Prefill (d_k=128, d_v=64, r=3, chunk C=16 -> L=48) ----
// Parallelizes intra-chunk WY prep across all (T/16)*H blocks, then scans only T/16 chunks via WMMA!

constexpr int WY_C = 16;
constexpr int WY_L = 48;  // 3 * 16

struct GdpWyScratch {
    _Float16* W = nullptr;        // [cap][48][128]
    _Float16* U = nullptr;        // [cap][48][64]
    _Float16* Q_inter = nullptr;  // [cap][16][128]
    _Float16* P_intra = nullptr;  // [cap][16][48]
    _Float16* K_tail = nullptr;   // [cap][48][128]
    float*    gamma_end = nullptr;// [cap]
    size_t    cap_chunks = 0;

    bool ensure(size_t need) {
        if (need <= cap_chunks && W != nullptr) return true;
        const size_t alloc = (need > 1536) ? need : 1536;
        if (W) (void)hipFree(W);
        if (U) (void)hipFree(U);
        if (Q_inter) (void)hipFree(Q_inter);
        if (P_intra) (void)hipFree(P_intra);
        if (K_tail) (void)hipFree(K_tail);
        if (gamma_end) (void)hipFree(gamma_end);
        W = U = Q_inter = P_intra = K_tail = nullptr;
        gamma_end = nullptr;
        cap_chunks = 0;
        if (hipMalloc(&W,         alloc * WY_L * 128 * sizeof(_Float16)) != hipSuccess ||
            hipMalloc(&U,         alloc * WY_L * 64  * sizeof(_Float16)) != hipSuccess ||
            hipMalloc(&Q_inter,   alloc * WY_C * 128 * sizeof(_Float16)) != hipSuccess ||
            hipMalloc(&P_intra,   alloc * WY_C * WY_L * sizeof(_Float16)) != hipSuccess ||
            hipMalloc(&K_tail,    alloc * WY_L * 128 * sizeof(_Float16)) != hipSuccess ||
            hipMalloc(&gamma_end, alloc * sizeof(float)) != hipSuccess) {
            return false;
        }
        cap_chunks = alloc;
        return true;
    }
};

static GdpWyScratch g_gdp_wy;

__global__ void __launch_bounds__(128) k_gdp_wy_prep(
    const float* __restrict__ q_mixed,
    const float* __restrict__ k_mixed,
    const float* __restrict__ v_mixed,
    const float* __restrict__ alpha_raw,
    const float* __restrict__ beta_raw,
    const float* __restrict__ ssm_a,
    const float* __restrict__ dt_b,
    _Float16* __restrict__ W_out,
    _Float16* __restrict__ U_out,
    _Float16* __restrict__ Q_inter_out,
    _Float16* __restrict__ P_intra_out,
    _Float16* __restrict__ K_tail_out,
    float* __restrict__ gamma_end_out,
    int n_chunks, int H, float l2_eps, float decay_min) {
#if TKN_GDP_GFX11
    constexpr int DK = 128;
    constexpr int DV = 64;
    constexpr int DS = 136;  // 16B-aligned stride for WMMA + low bank conflict
    constexpr int MS = 56;   // 16B-aligned stride for 48x48 _Float16 matrix
    __shared__ __attribute__((aligned(16))) _Float16 s_k[WY_L][DS];     // 13.1 KiB (K, then K_scaled, then V_scaled)
    __shared__ __attribute__((aligned(16))) _Float16 s_q[WY_C][DS];     //  4.4 KiB
    __shared__ __attribute__((aligned(16))) _Float16 s_Minv[WY_L][MS];  //  5.4 KiB
    __shared__ float s_A[WY_L][WY_L + 1];                               //  9.4 KiB (A, then tmp M^{-1})
    __shared__ float s_G[WY_C];
    __shared__ float s_beta[WY_L];

    const int c = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    const int wv = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int t0 = c * WY_C;
    const size_t cid = static_cast<size_t>(h) * n_chunks + c;
    const float out_scale = rsqrtf(static_cast<float>(DK));

    // 1. Compute cumulative log-decay s_G[0..15] and s_beta[0..47]
    if (tid == 0) {
        const float a_val = ssm_a[h];
        const float dtb_val = dt_b[h];
        float g_acc = 0.0f;
        for (int tc = 0; tc < WY_C; ++tc) {
            float g = softplusf_(alpha_raw[static_cast<size_t>(t0 + tc) * H + h] + dtb_val) * a_val;
            if (decay_min < 0.0f) g = fminf(fmaxf(g, decay_min), 0.0f);
            g_acc += g;
            s_G[tc] = g_acc;
        }
        gamma_end_out[cid] = expf(g_acc);
    }
    if (tid < WY_L) {
        const int tc = tid / 3;
        const int u = tid - tc * 3;
        s_beta[tid] = sigmoidf_(beta_raw[(static_cast<size_t>(t0 + tc) * 3 + u) * H + h]);
    }
    __syncthreads();

    // 2. Load and L2-normalize K[48][128] -> s_k + K_tail (coalesced float4 loads + uint2 stores!)
    const float g_end = s_G[WY_C - 1];
    _Float16* kt_dst = K_tail_out + cid * WY_L * DK;
    for (int i = wv; i < WY_L; i += 4) {
        const int tc = i / 3;
        const int u = i - tc * 3;
        const float* ks = k_mixed + (static_cast<size_t>(t0 + tc) * 3 * H + static_cast<size_t>(u) * H + h) * DK;
        const float4 kv = reinterpret_cast<const float4*>(ks)[lane];
        const float sq = warp_sum(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w);
        const float inv = rsqrtf(sq + l2_eps);
        const float n0 = kv.x * inv, n1 = kv.y * inv, n2 = kv.z * inv, n3 = kv.w * inv;
        const int c4 = lane * 4;
        _Float16* sk_row = &s_k[i][c4];
        sk_row[0] = static_cast<_Float16>(n0);
        sk_row[1] = static_cast<_Float16>(n1);
        sk_row[2] = static_cast<_Float16>(n2);
        sk_row[3] = static_cast<_Float16>(n3);
        const float sc = expf(g_end - s_G[tc]);
        __half2 h01 = __floats2half2_rn(n0 * sc, n1 * sc);
        __half2 h23 = __floats2half2_rn(n2 * sc, n3 * sc);
        uint2 out4;
        out4.x = *reinterpret_cast<const uint32_t*>(&h01);
        out4.y = *reinterpret_cast<const uint32_t*>(&h23);
        reinterpret_cast<uint2*>(kt_dst + i * DK)[lane] = out4;
    }

    // 3. Load and L2-normalize Q[16][128] -> s_q + Q_inter (coalesced float4 loads + uint2 stores!)
    _Float16* qi_dst = Q_inter_out + cid * WY_C * DK;
    for (int tc = wv; tc < WY_C; tc += 4) {
        const float* qs = q_mixed + (static_cast<size_t>(t0 + tc) * H + h) * DK;
        const float4 qv = reinterpret_cast<const float4*>(qs)[lane];
        const float sq = warp_sum(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w);
        const float inv = rsqrtf(sq + l2_eps);
        const float n0 = qv.x * inv, n1 = qv.y * inv, n2 = qv.z * inv, n3 = qv.w * inv;
        const int c4 = lane * 4;
        _Float16* sq_row = &s_q[tc][c4];
        sq_row[0] = static_cast<_Float16>(n0);
        sq_row[1] = static_cast<_Float16>(n1);
        sq_row[2] = static_cast<_Float16>(n2);
        sq_row[3] = static_cast<_Float16>(n3);
        const float sc = expf(s_G[tc]) * out_scale;
        __half2 h01 = __floats2half2_rn(n0 * sc, n1 * sc);
        __half2 h23 = __floats2half2_rn(n2 * sc, n3 * sc);
        uint2 out4;
        out4.x = *reinterpret_cast<const uint32_t*>(&h01);
        out4.y = *reinterpret_cast<const uint32_t*>(&h23);
        reinterpret_cast<uint2*>(qi_dst + tc * DK)[lane] = out4;
    }
    __syncthreads();

    // 4. Compute strictly lower-triangular s_A[48][48] = beta[i]*exp(G[i/3]-G[j/3])*<k_i,k_j> via FP16 WMMA
    constexpr int TI[6] = {0, 1, 1, 2, 2, 2};
    constexpr int TJ[6] = {0, 0, 1, 0, 1, 2};
    for (int idx = wv; idx < 6; idx += 4) {
        const int bi = TI[idx] * 16;
        const int bj = TJ[idx] * 16;
        f32x8 acc = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int d = 0; d < DK; d += 16) {
            const f16x16 A = *reinterpret_cast<const f16x16*>(&s_k[bi + l16][d]);
            const f16x16 B = *reinterpret_cast<const f16x16*>(&s_k[bj + l16][d]);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A, B, acc);
        }
        const int j = bj + l16;
        const float gj = s_G[j / 3];
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            const int i = bi + 2 * kk + hi;
            const float gi = s_G[i / 3];
            s_A[i][j] = (i > j) ? (s_beta[i] * expf(gi - gj) * acc[kk]) : 0.0f;
        }
    }

    // 5. Compute P_intra[16][48] staged in s_Minv[0..15][0..47] (unused until step 6) -> coalesced uint4 store!
    _Float16* pi_dst = P_intra_out + cid * WY_C * WY_L;
    if (wv < 3) {
        const int bj = wv * 16;
        f32x8 acc = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int d = 0; d < DK; d += 16) {
            const f16x16 A = *reinterpret_cast<const f16x16*>(&s_q[l16][d]);
            const f16x16 B = *reinterpret_cast<const f16x16*>(&s_k[bj + l16][d]);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A, B, acc);
        }
        const int j = bj + l16;
        const float gj = s_G[j / 3];
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            const int tc = 2 * kk + hi;
            const float v = (j <= 3 * tc + 2) ? (expf(s_G[tc] - gj) * out_scale * acc[kk]) : 0.0f;
            s_Minv[tc][j] = static_cast<_Float16>(v);
        }
    }
    __syncthreads();
    if (tid < 96) {  // 16 * 48 / 8 = 96 uint4 stores
        const int r = tid / 6;
        const int c8 = (tid % 6) * 8;
        *reinterpret_cast<uint4*>(pi_dst + r * WY_L + c8) = *reinterpret_cast<const uint4*>(&s_Minv[r][c8]);
    }
    __syncthreads();

    // 6. Invert (I + A) [48x48] -> s_Minv[48][48] (_Float16) in 3 parallel 16x16 diagonal blocks + WMMA!
    //    6a. Zero s_Minv and invert the 3 diagonal 16x16 blocks M00, M11, M22 in parallel (waves 0..2, max depth 15!)
    for (int idx = tid; idx < WY_L * WY_L; idx += 128) {
        const int r = idx / WY_L;
        const int col = idx - r * WY_L;
        s_Minv[r][col] = static_cast<_Float16>((r == col) ? 1.0f : 0.0f);
    }
    __syncthreads();

    if (wv < 3 && lane < 16) {
        const int b0 = wv * 16;
        const int col = lane;
        float mcol[16];
        for (int r = 0; r < 16; ++r) mcol[r] = (r == col) ? 1.0f : 0.0f;
        for (int r = col + 1; r < 16; ++r) {
            float v = -s_A[b0 + r][b0 + col];
            for (int j = col + 1; j < r; ++j) {
                v = fmaf(-s_A[b0 + r][b0 + j], mcol[j], v);
            }
            mcol[r] = v;
            s_Minv[b0 + r][b0 + col] = hf_sat_f16(v);
        }
    }
    // Meanwhile scale s_k in-place: K_scaled[i][d] = beta[i] * exp(G[i/3]) * K[i][d]
    for (int i = wv; i < WY_L; i += 4) {
        const float sc = s_beta[i] * expf(s_G[i / 3]);
        s_k[i][lane]      = static_cast<_Float16>(static_cast<float>(s_k[i][lane]) * sc);
        s_k[i][lane + 32] = static_cast<_Float16>(static_cast<float>(s_k[i][lane + 32]) * sc);
        s_k[i][lane + 64] = static_cast<_Float16>(static_cast<float>(s_k[i][lane + 64]) * sc);
        s_k[i][lane + 96] = static_cast<_Float16>(static_cast<float>(s_k[i][lane + 96]) * sc);
    }
    __syncthreads();

    //    6b. Off-diagonal 16x16 blocks of M^{-1}:
    //        T10 = A10 @ M00^{-1}, T21 = A21 @ M11^{-1}, T20 = A20 @ M00^{-1} (waves 0, 1, 2 in parallel!)
    //        Store temporarily in upper-triangle scratch of s_q (dead after step 5, [16][136] = 8 blocks of 16x16!)
    if (wv < 3) {
        const int ai = (wv == 0) ? 16 : 32;
        const int aj = (wv == 1) ? 16 : 0;
        const int mb = (wv == 1) ? 16 : 0;
        f16x16 A, B;
#pragma unroll
        for (int jj = 0; jj < 16; ++jj) {
            A[jj] = static_cast<_Float16>(s_A[ai + l16][aj + jj]);
            B[jj] = s_Minv[mb + jj][mb + l16];
        }
        f32x8 acc = {0, 0, 0, 0, 0, 0, 0, 0};
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A, B, acc);
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            s_q[2 * kk + hi][wv * 16 + l16] = hf_sat_f16(acc[kk]);
        }
    }
    __syncthreads();

    //    6c. L10 = -M11^{-1} @ T10 (wv=0), L21 = -M22^{-1} @ T21 (wv=1)
    if (wv < 2) {
        const int bi = (wv == 0) ? 16 : 32;
        const int bj = (wv == 0) ? 0 : 16;
        const f16x16 A = *reinterpret_cast<const f16x16*>(&s_Minv[bi + l16][bi]);
        f16x16 B;
#pragma unroll
        for (int jj = 0; jj < 16; ++jj) B[jj] = s_q[jj][wv * 16 + l16];
        f32x8 acc = {0, 0, 0, 0, 0, 0, 0, 0};
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A, B, acc);
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            s_Minv[bi + 2 * kk + hi][bj + l16] = hf_sat_f16(-acc[kk]);
        }
    }
    __syncthreads();

    //    6d. T20_full = T20 + A21 @ L10 (wv=0), then L20 = -M22^{-1} @ T20_full (wv=0)
    if (wv == 0) {
        f16x16 A, B;
#pragma unroll
        for (int jj = 0; jj < 16; ++jj) {
            A[jj] = static_cast<_Float16>(s_A[32 + l16][16 + jj]);
            B[jj] = s_Minv[16 + jj][l16];
        }
        f32x8 acc = {0, 0, 0, 0, 0, 0, 0, 0};
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A, B, acc);
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            const int r = 2 * kk + hi;
            s_q[r][32 + l16] = hf_sat_f16(static_cast<float>(s_q[r][32 + l16]) + acc[kk]);
        }
    }
    __syncthreads();
    if (wv == 0) {
        const f16x16 A = *reinterpret_cast<const f16x16*>(&s_Minv[32 + l16][32]);
        f16x16 B;
#pragma unroll
        for (int jj = 0; jj < 16; ++jj) B[jj] = s_q[jj][32 + l16];
        f32x8 acc = {0, 0, 0, 0, 0, 0, 0, 0};
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A, B, acc);
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            s_Minv[32 + 2 * kk + hi][l16] = hf_sat_f16(-acc[kk]);
        }
    }
    __syncthreads();

    // 7. W[48][128] = s_Minv[48][48] @ K_scaled[48][128] via WMMA, staged in dead s_q[16][136] -> coalesced uint4 stores!
    _Float16* w_dst = W_out + cid * WY_L * DK;
    for (int ib = 0; ib < 3; ++ib) {
        for (int db_idx = wv; db_idx < 8; db_idx += 4) {
            const int db = db_idx * 16;
            const int d_col = db + l16;
            f32x8 acc = {0, 0, 0, 0, 0, 0, 0, 0};
            for (int kb = 0; kb <= ib; ++kb) {
                const f16x16 A = *reinterpret_cast<const f16x16*>(&s_Minv[ib * 16 + l16][kb * 16]);
                f16x16 B;
#pragma unroll
                for (int jj = 0; jj < 16; ++jj) B[jj] = s_k[kb * 16 + jj][d_col];
                acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A, B, acc);
            }
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                s_q[2 * kk + hi][d_col] = hf_sat_f16(acc[kk]);
            }
        }
        __syncthreads();
        // 16 * 128 / 8 = 256 uint4 stores across 128 threads = 2 per thread
        for (int idx = tid; idx < 256; idx += 128) {
            const int r = idx >> 4;
            const int c8 = (idx & 15) * 8;
            *reinterpret_cast<uint4*>(w_dst + (ib * 16 + r) * DK + c8) =
                *reinterpret_cast<const uint4*>(&s_q[r][c8]);
        }
        __syncthreads();
    }

    // 8. Load V_scaled[48][64] (coalesced float2 loads) -> s_k[48][64], then U[48][64] staged in s_q -> coalesced uint4 stores!
    for (int i = wv; i < WY_L; i += 4) {
        const int tc = i / 3;
        const int u = i - tc * 3;
        const float* vs = v_mixed + (static_cast<size_t>(t0 + tc) * 3 * H + static_cast<size_t>(u) * H + h) * DV;
        const float b = s_beta[i];
        const float2 vv = reinterpret_cast<const float2*>(vs)[lane];
        s_k[i][lane * 2 + 0] = hf_sat_f16(b * vv.x);
        s_k[i][lane * 2 + 1] = hf_sat_f16(b * vv.y);
    }
    __syncthreads();

    _Float16* u_dst = U_out + cid * WY_L * DV;
    for (int ib = 0; ib < 3; ++ib) {
        const int db = wv * 16;  // 4 waves cover all 4 tiles (0, 16, 32, 48) in parallel!
        const int d_col = db + l16;
        f32x8 acc = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int kb = 0; kb <= ib; ++kb) {
            const f16x16 A = *reinterpret_cast<const f16x16*>(&s_Minv[ib * 16 + l16][kb * 16]);
            f16x16 B;
#pragma unroll
            for (int jj = 0; jj < 16; ++jj) B[jj] = s_k[kb * 16 + jj][d_col];
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A, B, acc);
        }
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            s_q[2 * kk + hi][d_col] = static_cast<_Float16>(acc[kk]);
        }
        __syncthreads();
        // 16 * 64 / 8 = 128 uint4 stores across 128 threads = 1 per thread
        const int r = tid >> 3;
        const int c8 = (tid & 7) * 8;
        *reinterpret_cast<uint4*>(u_dst + (ib * 16 + r) * DV + c8) =
            *reinterpret_cast<const uint4*>(&s_q[r][c8]);
        __syncthreads();
    }
#else
    (void)q_mixed; (void)k_mixed; (void)v_mixed; (void)alpha_raw; (void)beta_raw;
    (void)ssm_a; (void)dt_b; (void)W_out; (void)U_out; (void)Q_inter_out;
    (void)P_intra_out; (void)K_tail_out; (void)gamma_end_out;
    (void)n_chunks; (void)H; (void)l2_eps; (void)decay_min;
#endif
}

__global__ void __launch_bounds__(256) k_gdp_wy_scan(
    const _Float16* __restrict__ W_in,
    const _Float16* __restrict__ U_in,
    const _Float16* __restrict__ Q_inter_in,
    const _Float16* __restrict__ P_intra_in,
    const _Float16* __restrict__ K_tail_in,
    const float* __restrict__ gamma_end_in,
    float* __restrict__ state,
    float* __restrict__ out,
    int n_chunks, int H) {
#if TKN_GDP_GFX11
    constexpr int DK = 128;
    constexpr int DV = 64;
    constexpr int DS = 136;
    constexpr int DT_STR = 56;  // 48 + 8 pad (112 B, 16-byte aligned for transposed s_Dt[DV][48])
    __shared__ __attribute__((aligned(16))) _Float16 s_S[DV][DS];         // 17.4 KiB
    __shared__ __attribute__((aligned(16))) _Float16 s_WK[WY_L][DS];      // 13.1 KiB (W then K_tail)
    __shared__ __attribute__((aligned(16))) _Float16 s_Dt[DV][DT_STR];    //  7.2 KiB (Delta^T[64][48])
    __shared__ __attribute__((aligned(16))) _Float16 s_U[WY_L][DV + 8];   //  6.9 KiB (U[48][64] coalesced)
    __shared__ __attribute__((aligned(16))) _Float16 s_Q[WY_C][DS];       //  4.4 KiB (Q_inter)
    __shared__ __attribute__((aligned(16))) _Float16 s_P[WY_C][WY_L];     //  1.5 KiB (P_intra)
    __shared__ float s_O[WY_C][DV];                                       //  4.0 KiB (partial O)

    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int wv = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int wr = wv >> 1;  // 0..3 -> rows [wr*16 .. wr*16+15]
    const int wc = wv & 1;   // 0..1 -> cols [wc*64 .. wc*64+63]

    float* s_head = state + static_cast<size_t>(h) * DV * DK;
    f32x8 s_reg[4];
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        const int d = wc * 64 + m * 16 + l16;
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            const int j = wr * 16 + 2 * kk + hi;
            s_reg[m][kk] = s_head[j * DK + d];
        }
    }

    for (int c = 0; c < n_chunks; ++c) {
        const size_t cid = static_cast<size_t>(h) * n_chunks + c;
        const _Float16* Wc = W_in + cid * WY_L * DK;
        const _Float16* Uc = U_in + cid * WY_L * DV;
        const _Float16* Qc = Q_inter_in + cid * WY_C * DK;
        const _Float16* Pc = P_intra_in + cid * WY_C * WY_L;
        const _Float16* Kc = K_tail_in + cid * WY_L * DK;
        const float g_end = gamma_end_in[cid];

        // 1. Cast persistent FP32 s_reg -> s_S[64][128] FP16 and load W, Q_inter, P_intra into LDS
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const int d = wc * 64 + m * 16 + l16;
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                const int j = wr * 16 + 2 * kk + hi;
                s_S[j][d] = hf_sat_f16(s_reg[m][kk]);
            }
        }
        for (int idx = tid; idx < WY_L * (DK / 8); idx += 256) {
            const int r = idx / (DK / 8);
            const int d8 = (idx % (DK / 8)) * 8;
            *reinterpret_cast<uint4*>(&s_WK[r][d8]) = *reinterpret_cast<const uint4*>(Wc + r * DK + d8);
        }
        for (int idx = tid; idx < WY_C * (DK / 8); idx += 256) {
            const int r = idx / (DK / 8);
            const int d8 = (idx % (DK / 8)) * 8;
            *reinterpret_cast<uint4*>(&s_Q[r][d8]) = *reinterpret_cast<const uint4*>(Qc + r * DK + d8);
        }
        for (int idx = tid; idx < WY_C * (WY_L / 8); idx += 256) {
            const int r = idx / (WY_L / 8);
            const int c8 = (idx % (WY_L / 8)) * 8;
            *reinterpret_cast<uint4*>(&s_P[r][c8]) = *reinterpret_cast<const uint4*>(Pc + r * WY_L + c8);
        }
        for (int idx = tid; idx < WY_L * (DV / 8); idx += 256) {
            const int r = idx / (DV / 8);
            const int c8 = (idx % (DV / 8)) * 8;
            *reinterpret_cast<uint4*>(&s_U[r][c8]) = *reinterpret_cast<const uint4*>(Uc + r * DV + c8);
        }
        __syncthreads();

        // 2. Delta^T[64][48] = (U[48][64] - W[48][128] @ S[64][128]^T)^T (12 tiles: wv 0..3 do 2, wv 4..7 do 1)
        for (int tile = wv; tile < 12; tile += 8) {
            const int ib = (tile >> 2) * 16;  // 0, 16, 32
            const int jb = (tile & 3) * 16;   // 0, 16, 32, 48
            f32x8 acc = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int d = 0; d < DK; d += 16) {
                const f16x16 A = *reinterpret_cast<const f16x16*>(&s_WK[ib + l16][d]);
                const f16x16 B = *reinterpret_cast<const f16x16*>(&s_S[jb + l16][d]);
                acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A, B, acc);
            }
            const int j = jb + l16;
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                const int i = ib + 2 * kk + hi;
                const float u_val = static_cast<float>(s_U[i][j]);
                s_Dt[j][i] = hf_sat_f16(u_val - acc[kk]);
            }
        }
        // Waves 4..7 compute O_inter = Q_inter[16][128] @ S[64][128]^T (4 tiles -> 2 tiles/wave balanced!)
        if (wv >= 4) {
            const int jb = (wv - 4) * 16;
            f32x8 acc = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int d = 0; d < DK; d += 16) {
                const f16x16 A = *reinterpret_cast<const f16x16*>(&s_Q[l16][d]);
                const f16x16 B = *reinterpret_cast<const f16x16*>(&s_S[jb + l16][d]);
                acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A, B, acc);
            }
            const int j = jb + l16;
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                s_O[2 * kk + hi][j] = acc[kk];
            }
        }
        __syncthreads();

        // 3. Load K_tail -> s_WK[48][128] AND compute O_intra = P_intra[16][48] @ Delta[48][64] (coalesced s_Dt!)
        for (int idx = tid; idx < WY_L * (DK / 8); idx += 256) {
            const int r = idx / (DK / 8);
            const int d8 = (idx % (DK / 8)) * 8;
            *reinterpret_cast<uint4*>(&s_WK[r][d8]) = *reinterpret_cast<const uint4*>(Kc + r * DK + d8);
        }
        if (wv < 4) {
            const int jb = wv * 16;
            const int j = jb + l16;
            f32x8 acc = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int lb = 0; lb < WY_L; lb += 16) {
                const f16x16 A = *reinterpret_cast<const f16x16*>(&s_P[l16][lb]);
                const f16x16 B = *reinterpret_cast<const f16x16*>(&s_Dt[j][lb]);
                acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A, B, acc);
            }
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                const int tc = 2 * kk + hi;
                out[(static_cast<size_t>(c * WY_C + tc) * H + h) * DV + j] = s_O[tc][j] + acc[kk];
            }
        }
        __syncthreads();

        // 4. S_reg = g_end * S_reg + Delta^T[64][48] @ K_tail[48][128] (all 8 waves in parallel!)
#pragma unroll
        for (int m = 0; m < 4; ++m) {
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) s_reg[m][kk] *= g_end;
        }
#pragma unroll
        for (int lb = 0; lb < WY_L; lb += 16) {
            const int j_row = wr * 16 + l16;
            const f16x16 A = *reinterpret_cast<const f16x16*>(&s_Dt[j_row][lb]);
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const int d_col = wc * 64 + m * 16 + l16;
                f16x16 B;
#pragma unroll
                for (int jj = 0; jj < 16; ++jj) B[jj] = s_WK[lb + jj][d_col];
                s_reg[m] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A, B, s_reg[m]);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int m = 0; m < 4; ++m) {
        const int d = wc * 64 + m * 16 + l16;
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            const int j = wr * 16 + 2 * kk + hi;
            s_head[j * DK + d] = s_reg[m][kk];
        }
    }
#else
    (void)W_in; (void)U_in; (void)Q_inter_in; (void)P_intra_in; (void)K_tail_in;
    (void)gamma_end_in; (void)state; (void)out; (void)n_chunks; (void)H;
#endif
}

// Split-DV Chunked WY Scan: grid = (H=24, 4) = 96 CTAs on 40 CUs (100% CU saturation, 28.5 KiB LDS -> 2 CTAs/CU!).
// Each CTA owns 16 rows of S[64][128] (j0 = blockIdx.y * 16), 4 waves (128 threads), perfectly balanced!
__global__ void __launch_bounds__(128) k_gdp_wy_scan_dv16(
    const _Float16* __restrict__ W_in,
    const _Float16* __restrict__ U_in,
    const _Float16* __restrict__ Q_inter_in,
    const _Float16* __restrict__ P_intra_in,
    const _Float16* __restrict__ K_tail_in,
    const float* __restrict__ gamma_end_in,
    float* __restrict__ state,
    float* __restrict__ out,
    int n_chunks, int H) {
#if TKN_GDP_GFX11
    constexpr int DK = 128;
    constexpr int DV = 64;
    constexpr int DV_T = 16;
    constexpr int DS = 136;
    constexpr int DT_STR = 56;  // 48 + 8 pad (16-byte aligned)
    __shared__ __attribute__((aligned(16))) _Float16 s_S[DV_T][DS];       //  4.4 KiB
    __shared__ __attribute__((aligned(16))) _Float16 s_WK[WY_L][DS];      // 13.1 KiB (W then K_tail)
    __shared__ __attribute__((aligned(16))) _Float16 s_Dt[DV_T][DT_STR];  //  1.8 KiB (Delta^T[16][48])
    __shared__ __attribute__((aligned(16))) _Float16 s_U[WY_L][DV_T + 8]; //  2.3 KiB (our 16 cols of U)
    __shared__ __attribute__((aligned(16))) _Float16 s_Q[WY_C][DS];       //  4.4 KiB
    __shared__ __attribute__((aligned(16))) _Float16 s_P[WY_C][WY_L];     //  1.5 KiB
    __shared__ float s_O[WY_C][DV_T];                                     //  1.0 KiB

    const int h = blockIdx.x;
    const int j0 = blockIdx.y * DV_T;  // 0, 16, 32, 48
    const int tid = threadIdx.x;
    const int wv = tid >> 5;           // 0..3 -> cols [wv*32 .. wv*32+31]
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;

    float* s_head = state + static_cast<size_t>(h) * DV * DK + static_cast<size_t>(j0) * DK;
    f32x8 s_reg[2];
#pragma unroll
    for (int m = 0; m < 2; ++m) {
        const int d = wv * 32 + m * 16 + l16;
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            const int j = 2 * kk + hi;
            s_reg[m][kk] = s_head[j * DK + d];
        }
    }

    for (int c = 0; c < n_chunks; ++c) {
        const size_t cid = static_cast<size_t>(h) * n_chunks + c;
        const _Float16* Wc = W_in + cid * WY_L * DK;
        const _Float16* Uc = U_in + cid * WY_L * DV + j0;
        const _Float16* Qc = Q_inter_in + cid * WY_C * DK;
        const _Float16* Pc = P_intra_in + cid * WY_C * WY_L;
        const _Float16* Kc = K_tail_in + cid * WY_L * DK;
        const float g_end = gamma_end_in[cid];

        // 1. Cast persistent FP32 s_reg -> s_S[16][128] FP16 and load W, Q_inter, P_intra, U[:, j0..j0+15]
#pragma unroll
        for (int m = 0; m < 2; ++m) {
            const int d = wv * 32 + m * 16 + l16;
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                const int j = 2 * kk + hi;
                s_S[j][d] = hf_sat_f16(s_reg[m][kk]);
            }
        }
        // W: 48 * 16 = 768 uint4s / 128 threads = 6 uint4s/thread
        for (int idx = tid; idx < WY_L * (DK / 8); idx += 128) {
            const int r = idx >> 4;
            const int d8 = (idx & 15) << 3;
            *reinterpret_cast<uint4*>(&s_WK[r][d8]) = *reinterpret_cast<const uint4*>(Wc + r * DK + d8);
        }
        // Q: 16 * 16 = 256 uint4s / 128 threads = 2 uint4s/thread
        for (int idx = tid; idx < WY_C * (DK / 8); idx += 128) {
            const int r = idx >> 4;
            const int d8 = (idx & 15) << 3;
            *reinterpret_cast<uint4*>(&s_Q[r][d8]) = *reinterpret_cast<const uint4*>(Qc + r * DK + d8);
        }
        // P: 16 * 6 = 96 uint4s
        if (tid < WY_C * (WY_L / 8)) {
            const int r = tid / (WY_L / 8);
            const int c8 = (tid % (WY_L / 8)) * 8;
            *reinterpret_cast<uint4*>(&s_P[r][c8]) = *reinterpret_cast<const uint4*>(Pc + r * WY_L + c8);
        }
        // U[:, j0..j0+15]: 48 * 2 = 96 uint4s
        if (tid < WY_L * 2) {
            const int r = tid >> 1;
            const int c8 = (tid & 1) << 3;
            *reinterpret_cast<uint4*>(&s_U[r][c8]) = *reinterpret_cast<const uint4*>(Uc + r * DV + c8);
        }
        __syncthreads();

        // 2. Perfectly balanced across all 4 waves:
        //    wv 0..2 -> Delta^T[16][ib..ib+15] = (U - W @ S^T)^T
        //    wv 3    -> O_inter[16][16] = Q_inter @ S^T
        if (wv < 3) {
            const int ib = wv * 16;
            f32x8 acc = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int d = 0; d < DK; d += 16) {
                const f16x16 A = *reinterpret_cast<const f16x16*>(&s_WK[ib + l16][d]);
                const f16x16 B = *reinterpret_cast<const f16x16*>(&s_S[l16][d]);
                acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A, B, acc);
            }
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                const int i = ib + 2 * kk + hi;
                s_Dt[l16][i] = hf_sat_f16(static_cast<float>(s_U[i][l16]) - acc[kk]);
            }
        } else {
            f32x8 acc = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int d = 0; d < DK; d += 16) {
                const f16x16 A = *reinterpret_cast<const f16x16*>(&s_Q[l16][d]);
                const f16x16 B = *reinterpret_cast<const f16x16*>(&s_S[l16][d]);
                acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A, B, acc);
            }
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                s_O[2 * kk + hi][l16] = acc[kk];
            }
        }
        __syncthreads();

        // 3. Load K_tail -> s_WK[48][128] AND wv 0 computes O_intra = P_intra[16][48] @ Delta[48][16]
        for (int idx = tid; idx < WY_L * (DK / 8); idx += 128) {
            const int r = idx >> 4;
            const int d8 = (idx & 15) << 3;
            *reinterpret_cast<uint4*>(&s_WK[r][d8]) = *reinterpret_cast<const uint4*>(Kc + r * DK + d8);
        }
        if (wv == 0) {
            f32x8 acc = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int lb = 0; lb < WY_L; lb += 16) {
                const f16x16 A = *reinterpret_cast<const f16x16*>(&s_P[l16][lb]);
                const f16x16 B = *reinterpret_cast<const f16x16*>(&s_Dt[l16][lb]);
                acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A, B, acc);
            }
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                const int tc = 2 * kk + hi;
                out[(static_cast<size_t>(c * WY_C + tc) * H + h) * DV + (j0 + l16)] = s_O[tc][l16] + acc[kk];
            }
        }
        __syncthreads();

        // 4. S_reg = g_end * S_reg + Delta^T[16][48] @ K_tail[48][128] (all 4 waves in parallel!)
#pragma unroll
        for (int m = 0; m < 2; ++m) {
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) s_reg[m][kk] *= g_end;
        }
#pragma unroll
        for (int lb = 0; lb < WY_L; lb += 16) {
            const f16x16 A = *reinterpret_cast<const f16x16*>(&s_Dt[l16][lb]);
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                const int d_col = wv * 32 + m * 16 + l16;
                f16x16 B;
#pragma unroll
                for (int jj = 0; jj < 16; ++jj) B[jj] = s_WK[lb + jj][d_col];
                s_reg[m] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A, B, s_reg[m]);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int m = 0; m < 2; ++m) {
        const int d = wv * 32 + m * 16 + l16;
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            const int j = 2 * kk + hi;
            s_head[j * DK + d] = s_reg[m][kk];
        }
    }
#else
    (void)W_in; (void)U_in; (void)Q_inter_in; (void)P_intra_in; (void)K_tail_in;
    (void)gamma_end_in; (void)state; (void)out; (void)n_chunks; (void)H;
#endif
}

}  // namespace

extern "C" {

int tkn_gdp_conv_silu(const float* q_raw, const float* k_raw, const float* v_raw,
                      float* conv_state, const float* conv_w,
                      float* q_out, float* k_out, float* v_out,
                      int T, int c_q, int c_k, int c_v, void* stream) {
    if (T <= 0) return 0;
    const int C = c_q + c_k + c_v;
    if (C <= 0) return 0;
    if (T >= 32) {
        const dim3 grid((C + 255) / 256, (T + 15) / 16, 1);
        k_gdp_conv_silu_prefill<<<grid, 256, 0, S(stream)>>>(
            q_raw, k_raw, v_raw, conv_state, conv_w, q_out, k_out, v_out, T, c_q, c_k, c_v);
        int rc = last();
        if (rc != 0) return rc;
        k_gdp_conv_state_update<<<(C + 255) / 256, 256, 0, S(stream)>>>(
            q_raw, k_raw, v_raw, conv_state, T, c_q, c_k, c_v);
        return last();
    }
    k_gdp_conv_silu<<<(C + 255) / 256, 256, 0, S(stream)>>>(
        q_raw, k_raw, v_raw, conv_state, conv_w, q_out, k_out, v_out, T, c_q, c_k, c_v);
    return last();
}

int tkn_gdp_step(const float* q_mixed, const float* k_mixed, const float* v_mixed,
                 const float* alpha_raw, const float* beta_raw,
                 const float* ssm_a, const float* dt_b,
                 float* state, float* out,
                 int T, int H, int d_k, int d_v, int r,
                 float l2_eps, float decay_min, void* stream) {
    if (T <= 0 || H <= 0) return 0;
    if (d_k != 128 || d_v != 64 || r <= 0) {
        return static_cast<int>(hipErrorInvalidValue);
    }
#if defined(__HIP_PLATFORM_AMD__)
    if (T >= 32 && r == 3) {
        const int n_chunks = T / WY_C;
        const int t_wy = n_chunks * WY_C;
        if (n_chunks > 0 && g_gdp_wy.ensure(static_cast<size_t>(n_chunks) * H)) {
            const dim3 g1(n_chunks, H, 1);
            k_gdp_wy_prep<<<g1, 128, 0, S(stream)>>>(
                q_mixed, k_mixed, v_mixed, alpha_raw, beta_raw, ssm_a, dt_b,
                g_gdp_wy.W, g_gdp_wy.U, g_gdp_wy.Q_inter, g_gdp_wy.P_intra,
                g_gdp_wy.K_tail, g_gdp_wy.gamma_end,
                n_chunks, H, l2_eps, decay_min);
            int rc = last();
            if (rc != 0) return rc;
            const dim3 g2(H, 4, 1);
            k_gdp_wy_scan_dv16<<<g2, 128, 0, S(stream)>>>(
                g_gdp_wy.W, g_gdp_wy.U, g_gdp_wy.Q_inter, g_gdp_wy.P_intra,
                g_gdp_wy.K_tail, g_gdp_wy.gamma_end,
                state, out, n_chunks, H);
            rc = last();
            if (rc != 0) return rc;
            const int t_rem = T - t_wy;
            if (t_rem > 0) {
                k_gdp_step_128x64<<<H, 256, 0, S(stream)>>>(
                    q_mixed + static_cast<size_t>(t_wy) * H * 128,
                    k_mixed + static_cast<size_t>(t_wy) * r * H * 128,
                    v_mixed + static_cast<size_t>(t_wy) * r * H * 64,
                    alpha_raw + static_cast<size_t>(t_wy) * H,
                    beta_raw + static_cast<size_t>(t_wy) * r * H,
                    ssm_a, dt_b, state,
                    out + static_cast<size_t>(t_wy) * H * 64,
                    t_rem, H, r, l2_eps, decay_min);
                return last();
            }
            return 0;
        }
    }
#endif
    k_gdp_step_128x64<<<H, 256, 0, S(stream)>>>(
        q_mixed, k_mixed, v_mixed, alpha_raw, beta_raw, ssm_a, dt_b,
        state, out, T, H, r, l2_eps, decay_min);
    return last();
}

int tkn_gdp_gate_norm(const float* out, const float* gate_raw, const float* ssm_norm,
                      float* y, int T, int H, int d_v, float eps, void* stream) {
    if (T <= 0 || H <= 0 || d_v <= 0) return 0;
    const int threads = (d_v <= 32) ? 32 : 64;
    k_gdp_gate_norm<<<T * H, threads, 0, S(stream)>>>(out, gate_raw, ssm_norm, y, H, d_v, eps);
    return last();
}

int tkn_gdp_gate_norm_q8(const float* out, const float* gate_raw, const float* ssm_norm,
                         void* out_q8, int T, int H, int d_v, float eps, void* stream) {
    if (T <= 0 || H <= 0 || d_v <= 0) return 0;
    if ((d_v % 32) != 0 || d_v > 256) return static_cast<int>(hipErrorInvalidValue);
    k_gdp_gate_norm_q8<<<T * H, d_v, 0, S(stream)>>>(
        out, gate_raw, ssm_norm, static_cast<block_q8_1*>(out_q8), H, d_v, eps);
    return last();
}

int tkn_gdp_conv_silu_batch(const float* q_raw, const float* k_raw, const float* v_raw,
                            float* const* conv_states_ptrs, const float* conv_w,
                            float* q_out, float* k_out, float* v_out,
                            int B, int c_q, int c_k, int c_v, void* stream) {
    if (B <= 0) return 0;
    const int C = c_q + c_k + c_v;
    if (C <= 0) return 0;
    const dim3 grid((C + 255) / 256, B, 1);
    k_gdp_conv_silu_batch<<<grid, 256, 0, S(stream)>>>(
        q_raw, k_raw, v_raw, conv_states_ptrs, conv_w, q_out, k_out, v_out, c_q, c_k, c_v);
    return last();
}

int tkn_gdp_step_batch(const float* q_mixed, const float* k_mixed, const float* v_mixed,
                       const float* alpha_raw, const float* beta_raw,
                       const float* ssm_a, const float* dt_b,
                       float* const* ssm_states_ptrs, float* out,
                       int B, int H, int d_k, int d_v, int r,
                       float l2_eps, float decay_min, void* stream) {
    if (B <= 0 || H <= 0) return 0;
    if (d_k != 128 || d_v != 64 || r <= 0) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    const dim3 grid(H, B, 1);
    k_gdp_step_128x64_batch<<<grid, 256, 0, S(stream)>>>(
        q_mixed, k_mixed, v_mixed, alpha_raw, beta_raw, ssm_a, dt_b,
        ssm_states_ptrs, out, H, r, l2_eps, decay_min);
    return last();
}

int tkn_gdp_conv_silu_snaps(const float* q_raw, const float* k_raw, const float* v_raw,
                            float* conv_state, float* conv_snaps, const float* conv_w,
                            float* q_out, float* k_out, float* v_out,
                            int T, int c_q, int c_k, int c_v, void* stream) {
    if (T <= 0) return 0;
    const int C = c_q + c_k + c_v;
    if (C <= 0) return 0;
    k_gdp_conv_silu_snaps<<<(C + 255) / 256, 256, 0, S(stream)>>>(
        q_raw, k_raw, v_raw, conv_state, conv_snaps, conv_w, q_out, k_out, v_out, T, c_q, c_k, c_v);
    return last();
}

int tkn_gdp_step_snaps(const float* q_mixed, const float* k_mixed, const float* v_mixed,
                       const float* alpha_raw, const float* beta_raw,
                       const float* ssm_a, const float* dt_b,
                       float* state, float* ssm_snaps, float* out,
                       int T, int H, int d_k, int d_v, int r,
                       float l2_eps, float decay_min, void* stream) {
    if (T <= 0 || H <= 0) return 0;
    if (d_k != 128 || d_v != 64 || r <= 0) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    k_gdp_step_128x64_snaps<<<H, 256, 0, S(stream)>>>(
        q_mixed, k_mixed, v_mixed, alpha_raw, beta_raw, ssm_a, dt_b,
        state, ssm_snaps, out, T, H, r, l2_eps, decay_min);
    return last();
}

int tkn_gdp_conv_silu_snaps_view(const float* q_raw, const float* k_raw, const float* v_raw,
                                 const tkn_slot_view_t* view, int layer_idx,
                                 float* conv_snaps, const float* conv_w,
                                 float* q_out, float* k_out, float* v_out,
                                 int T, int c_q, int c_k, int c_v, void* stream) {
    if (T <= 0) return 0;
    const int C = c_q + c_k + c_v;
    if (C <= 0 || !view || layer_idx < 0 || layer_idx >= TKN_MAX_GDP_LAYERS) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    k_gdp_conv_silu_snaps_view<<<(C + 255) / 256, 256, 0, S(stream)>>>(
        q_raw, k_raw, v_raw, view, layer_idx, conv_snaps, conv_w, q_out, k_out, v_out, T, c_q, c_k, c_v);
    return last();
}

int tkn_gdp_step_snaps_view(const float* q_mixed, const float* k_mixed, const float* v_mixed,
                            const float* alpha_raw, const float* beta_raw,
                            const float* ssm_a, const float* dt_b,
                            const tkn_slot_view_t* view, int layer_idx,
                            float* ssm_snaps, float* out,
                            int T, int H, int d_k, int d_v, int r,
                            float l2_eps, float decay_min, void* stream) {
    if (T <= 0 || H <= 0) return 0;
    if (!view || layer_idx < 0 || layer_idx >= TKN_MAX_GDP_LAYERS || d_k != 128 || d_v != 64 || r <= 0) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    k_gdp_step_128x64_snaps_view<<<H, 256, 0, S(stream)>>>(
        q_mixed, k_mixed, v_mixed, alpha_raw, beta_raw, ssm_a, dt_b,
        view, layer_idx, ssm_snaps, out, T, H, r, l2_eps, decay_min);
    return last();
}

int tkn_gdp_conv_silu_tree_snaps(const float* q_raw, const float* k_raw, const float* v_raw,
                                 const float* conv_state, float* conv_snaps, const float* conv_w,
                                 const int32_t* parent_d,
                                 float* q_out, float* k_out, float* v_out,
                                 int T, int c_q, int c_k, int c_v, void* stream) {
    if (T <= 0) return 0;
    const int C = c_q + c_k + c_v;
    if (C <= 0 || !parent_d) return static_cast<int>(hipErrorInvalidValue);
    k_gdp_conv_silu_tree_snaps<<<(C + 255) / 256, 256, 0, S(stream)>>>(
        q_raw, k_raw, v_raw, conv_state, conv_snaps, conv_w, parent_d,
        q_out, k_out, v_out, T, c_q, c_k, c_v);
    return last();
}

int tkn_gdp_step_tree_snaps(const float* q_mixed, const float* k_mixed, const float* v_mixed,
                            const float* alpha_raw, const float* beta_raw,
                            const float* ssm_a, const float* dt_b,
                            const float* state, float* ssm_snaps, const int32_t* parent_d,
                            float* out, int T, int H, int d_k, int d_v, int r,
                            float l2_eps, float decay_min, void* stream) {
    if (T <= 0 || H <= 0) return 0;
    if (!parent_d || d_k != 128 || d_v != 64 || r <= 0) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    k_gdp_step_128x64_tree_snaps<<<H, 256, 0, S(stream)>>>(
        q_mixed, k_mixed, v_mixed, alpha_raw, beta_raw, ssm_a, dt_b,
        state, ssm_snaps, parent_d, out, T, H, r, l2_eps, decay_min);
    return last();
}

int tkn_gdp_conv_silu_tree_snaps_view(const float* q_raw, const float* k_raw, const float* v_raw,
                                      const tkn_slot_view_t* view, int layer_idx,
                                      float* conv_snaps, const float* conv_w,
                                      const int32_t* parent_d,
                                      float* q_out, float* k_out, float* v_out,
                                      int T, int c_q, int c_k, int c_v, void* stream) {
    if (T <= 0) return 0;
    const int C = c_q + c_k + c_v;
    if (C <= 0 || !view || !parent_d || layer_idx < 0 || layer_idx >= TKN_MAX_GDP_LAYERS) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    k_gdp_conv_silu_tree_snaps_view<<<(C + 255) / 256, 256, 0, S(stream)>>>(
        q_raw, k_raw, v_raw, view, layer_idx, conv_snaps, conv_w, parent_d,
        q_out, k_out, v_out, T, c_q, c_k, c_v);
    return last();
}

int tkn_gdp_step_tree_snaps_view(const float* q_mixed, const float* k_mixed, const float* v_mixed,
                                 const float* alpha_raw, const float* beta_raw,
                                 const float* ssm_a, const float* dt_b,
                                 const tkn_slot_view_t* view, int layer_idx,
                                 float* ssm_snaps, const int32_t* parent_d,
                                 float* out, int T, int H, int d_k, int d_v, int r,
                                 float l2_eps, float decay_min, void* stream) {
    if (T <= 0 || H <= 0) return 0;
    if (!view || !parent_d || layer_idx < 0 || layer_idx >= TKN_MAX_GDP_LAYERS || d_k != 128 || d_v != 64 || r <= 0) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    k_gdp_step_128x64_tree_snaps_view<<<H, 256, 0, S(stream)>>>(
        q_mixed, k_mixed, v_mixed, alpha_raw, beta_raw, ssm_a, dt_b,
        view, layer_idx, ssm_snaps, parent_d, out, T, H, r, l2_eps, decay_min);
    return last();
}

}  // extern "C"
