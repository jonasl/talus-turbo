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

// Verify-window GDP step saving post-token ssm_state after every token t in 0..T-1.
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

}  // namespace

extern "C" {

int tkn_gdp_conv_silu(const float* q_raw, const float* k_raw, const float* v_raw,
                      float* conv_state, const float* conv_w,
                      float* q_out, float* k_out, float* v_out,
                      int T, int c_q, int c_k, int c_v, void* stream) {
    if (T <= 0) return 0;
    const int C = c_q + c_k + c_v;
    if (C <= 0) return 0;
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

}  // extern "C"
