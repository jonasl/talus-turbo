// Generic HIP kernels for DSpark Block-8 Recurrent Markov speculative drafters
// (mainline llama.cpp #32218 `general.architecture == "dflash"` with `dflash.has_markov_context`).
//
// Wave32-native for AMD RDNA 3.5 (gfx1151); parameterized by hidden/n_head/n_kv/head_dim/rank/vocab.

#include "talus_inkling2_kernels.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

static __device__ __forceinline__ float dspark_bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    return __uint_as_float(u);
}

static __device__ __forceinline__ float dspark_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        v += __shfl_xor(v, off, 32);
    }
    return v;
}

static __device__ __forceinline__ float dspark_block_sum_256(float v, float* sh) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    v = dspark_warp_sum(v);
    if (lane == 0) sh[warp] = v;
    __syncthreads();
    if (warp == 0) {
        v = (lane < 8) ? sh[lane] : 0.0f;
        v = dspark_warp_sum(v);
        if (lane == 0) sh[0] = v;
    }
    __syncthreads();
    return sh[0];
}

static __device__ __forceinline__ uint32_t dspark_f2key(float f) {
    uint32_t b = __float_as_uint(f);
    return b ^ ((b >> 31) ? 0xFFFFFFFFu : 0x80000000u);
}

__global__ void __launch_bounds__(256) k_dspark_mix_taps(
    const float* __restrict__ tap0,
    const float* __restrict__ tap1,
    const float* __restrict__ tap2,
    const float* __restrict__ tap3,
    const float* __restrict__ mix_w,
    const float* __restrict__ norm_w,
    float* __restrict__ out,
    const int32_t* __restrict__ pos_arr,
    int ring_cap,
    int n_tok,
    int hidden,
    float rms_eps) {
    const int m = blockIdx.x;
    if (m >= n_tok) return;
    const int tid = threadIdx.x;
    __shared__ float sh[8];
    const float w0 = mix_w[0];
    const float w1 = mix_w[1];
    const float w2 = mix_w[2];
    const float w3 = mix_w[3];

    const size_t src_off = static_cast<size_t>(m) * hidden;
    const int dst_row = (pos_arr != nullptr && ring_cap > 0) ? (pos_arr[m] % ring_cap) : m;
    float* dst = out + static_cast<size_t>(dst_row) * hidden;

    float ss = 0.0f;
    for (int d = tid; d < hidden; d += 256) {
        const float v = w0 * tap0[src_off + d] + w1 * tap1[src_off + d] +
                        w2 * tap2[src_off + d] + w3 * tap3[src_off + d];
        dst[d] = v;
        ss += v * v;
    }
    ss = dspark_block_sum_256(ss, sh);
    const float inv = rsqrtf(ss / static_cast<float>(hidden) + rms_eps);
    for (int d = tid; d < hidden; d += 256) {
        dst[d] = dst[d] * inv * norm_w[d];
    }
}

__global__ void __launch_bounds__(128) k_dspark_rmsnorm_rope(
    float* __restrict__ x,
    const float* __restrict__ norm_w,
    const int32_t* __restrict__ pos_arr,
    float rope_theta,
    float rms_eps,
    int n_tok,
    int n_heads,
    int head_dim) {
    const int m = blockIdx.y;
    const int h = blockIdx.x;
    const int d = threadIdx.x;
    if (m >= n_tok || h >= n_heads || d >= head_dim) return;

    __shared__ float s_x[256];
    __shared__ float sh[8];
    float* xp = x + (static_cast<size_t>(m) * n_heads + h) * head_dim;
    const float v = xp[d];
    const int warp = d >> 5;
    const int lane = d & 31;
    float wsum = dspark_warp_sum(v * v);
    if (lane == 0) sh[warp] = wsum;
    __syncthreads();
    const int n_warps = (head_dim + 31) >> 5;
    if (warp == 0) {
        float tot = (lane < n_warps) ? sh[lane] : 0.0f;
        tot = dspark_warp_sum(tot);
        if (lane == 0) sh[0] = tot;
    }
    __syncthreads();
    const float inv = rsqrtf(sh[0] / static_cast<float>(head_dim) + rms_eps);
    s_x[d] = v * inv * norm_w[d];
    __syncthreads();

    const int half = head_dim >> 1;
    if (d < half) {
        const float freq = 1.0f / powf(rope_theta, static_cast<float>(2 * d) / static_cast<float>(head_dim));
        const float ang = static_cast<float>(pos_arr[m]) * freq;
        float s_val, c_val;
        __sincosf(ang, &s_val, &c_val);
        const float x0 = s_x[d];
        const float x1 = s_x[d + half];
        xp[d]        = x0 * c_val - x1 * s_val;
        xp[d + half] = x0 * s_val + x1 * c_val;
    }
}

__global__ void __launch_bounds__(256) k_dspark_kv_store_f16(
    const float* __restrict__ k_f32,
    const float* __restrict__ v_f32,
    __half* __restrict__ k_cache,
    __half* __restrict__ v_cache,
    const int32_t* __restrict__ pos_arr,
    int n_tok,
    int kv_dim,
    int cap,
    int is_swa) {
    const int m = blockIdx.y;
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (m >= n_tok || c >= kv_dim) return;
    const int pos = pos_arr[m];
    const int dst_row = is_swa ? (pos % cap) : pos;
    if (dst_row < 0 || dst_row >= cap) return;
    const size_t src = static_cast<size_t>(m) * kv_dim + c;
    const size_t dst = static_cast<size_t>(dst_row) * kv_dim + c;
    k_cache[dst] = __float2half_rn(k_f32[src]);
    v_cache[dst] = __float2half_rn(v_f32[src]);
}

__global__ void __launch_bounds__(256) k_dspark_fill_mask(
    const float* __restrict__ mask_embd,
    float* __restrict__ cur,
    int block_size,
    int hidden) {
    const int s = blockIdx.x + 1;
    if (s >= block_size) return;
    const int tid = threadIdx.x;
    const float* src = mask_embd + static_cast<size_t>(s - 1) * hidden;
    float* dst = cur + static_cast<size_t>(s) * hidden;
    for (int d = tid; d < hidden; d += 256) {
        dst[d] = src[d];
    }
}

// Non-causal Block-B attention: 4 warps (128 threads) per (draft_slot, q_head).
// Supports head_dim == 128 (4 elements per lane in a 32-lane wave).
__global__ void __launch_bounds__(128) k_dspark_block_attn_128(
    const float* __restrict__ q,
    const float* __restrict__ kd,
    const float* __restrict__ vd,
    const __half* __restrict__ ctx_k,
    const __half* __restrict__ ctx_v,
    const int32_t* __restrict__ apos_dev,
    int is_swa,
    int swa_win,
    int ctx_cap,
    int block_size,
    int n_head,
    int n_kv,
    float* __restrict__ out) {
    const int b = blockIdx.y;
    const int h = blockIdx.x;
    if (b >= block_size || h >= n_head) return;
    const int apos = *apos_dev;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kh = h / (n_head / n_kv);
    const float scale = 0.08838834764831845f;  // 1 / sqrt(128)

    const float4 qv = *reinterpret_cast<const float4*>(
        q + (static_cast<size_t>(b) * n_head + h) * 128 + lane * 4);

    const int c0 = is_swa ? max(0, apos - swa_win + 1) : 0;
    const int c_end = is_swa ? apos : min(apos, ctx_cap);

    float mw = -1e30f;
    float lw = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    auto attend = [&](float4 kv4, float4 vv4) {
        float dot = qv.x * kv4.x + qv.y * kv4.y + qv.z * kv4.z + qv.w * kv4.w;
        dot = dspark_warp_sum(dot) * scale;
        const float mn = fmaxf(mw, dot);
        const float al = __expf(mw - mn);
        const float p  = __expf(dot - mn);
        lw = lw * al + p;
        a0 = a0 * al + p * vv4.x;
        a1 = a1 * al + p * vv4.y;
        a2 = a2 * al + p * vv4.z;
        a3 = a3 * al + p * vv4.w;
        mw = mn;
    };

    for (int kp = c0 + warp; kp < c_end; kp += 4) {
        const int p_idx = is_swa ? (kp % ctx_cap) : kp;
        const size_t base = (static_cast<size_t>(p_idx) * n_kv + kh) * 128 + lane * 4;
        const uint2 k2 = *reinterpret_cast<const uint2*>(ctx_k + base);
        const uint2 v2 = *reinterpret_cast<const uint2*>(ctx_v + base);
        const float2 kf0 = __half22float2(*reinterpret_cast<const __half2*>(&k2.x));
        const float2 kf1 = __half22float2(*reinterpret_cast<const __half2*>(&k2.y));
        const float2 vf0 = __half22float2(*reinterpret_cast<const __half2*>(&v2.x));
        const float2 vf1 = __half22float2(*reinterpret_cast<const __half2*>(&v2.y));
        attend(make_float4(kf0.x, kf0.y, kf1.x, kf1.y),
               make_float4(vf0.x, vf0.y, vf1.x, vf1.y));
    }
    for (int j = warp; j < block_size; j += 4) {
        const size_t base = (static_cast<size_t>(j) * n_kv + kh) * 128 + lane * 4;
        attend(*reinterpret_cast<const float4*>(kd + base),
               *reinterpret_cast<const float4*>(vd + base));
    }

    __shared__ float sm_m[4], sm_l[4], sm_a[4][128];
    if (lane == 0) {
        sm_m[warp] = mw;
        sm_l[warp] = lw;
    }
    sm_a[warp][lane * 4 + 0] = a0;
    sm_a[warp][lane * 4 + 1] = a1;
    sm_a[warp][lane * 4 + 2] = a2;
    sm_a[warp][lane * 4 + 3] = a3;
    __syncthreads();

    if (warp == 0) {
        const float mg = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
        const float w0 = sm_l[0] > 0.0f ? __expf(sm_m[0] - mg) : 0.0f;
        const float w1 = sm_l[1] > 0.0f ? __expf(sm_m[1] - mg) : 0.0f;
        const float w2 = sm_l[2] > 0.0f ? __expf(sm_m[2] - mg) : 0.0f;
        const float w3 = sm_l[3] > 0.0f ? __expf(sm_m[3] - mg) : 0.0f;
        const float denom = sm_l[0] * w0 + sm_l[1] * w1 + sm_l[2] * w2 + sm_l[3] * w3;
        const float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        const size_t ob = (static_cast<size_t>(b) * n_head + h) * 128 + lane * 4;
        *reinterpret_cast<float4*>(out + ob) = make_float4(
            (sm_a[0][lane * 4 + 0] * w0 + sm_a[1][lane * 4 + 0] * w1 +
             sm_a[2][lane * 4 + 0] * w2 + sm_a[3][lane * 4 + 0] * w3) * inv,
            (sm_a[0][lane * 4 + 1] * w0 + sm_a[1][lane * 4 + 1] * w1 +
             sm_a[2][lane * 4 + 1] * w2 + sm_a[3][lane * 4 + 1] * w3) * inv,
            (sm_a[0][lane * 4 + 2] * w0 + sm_a[1][lane * 4 + 2] * w1 +
             sm_a[2][lane * 4 + 2] * w2 + sm_a[3][lane * 4 + 2] * w3) * inv,
            (sm_a[0][lane * 4 + 3] * w0 + sm_a[1][lane * 4 + 3] * w1 +
             sm_a[2][lane * 4 + 3] * w2 + sm_a[3][lane * 4 + 3] * w3) * inv);
    }
}

__global__ void __launch_bounds__(256) k_dspark_swiglu(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    int n) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) {
        const float g = gate[i];
        out[i] = (g / (1.0f + __expf(-g))) * up[i];
    }
}

// Build compact per-row symmetric INT4 screening plane [vocab, hidden/2] + F32 scales [vocab] from Q8_0 lm_head.
// Grid: (vocab), Block: 256 (1 block per vocab row -> runs in ~8 ms once at startup!)
__global__ void __launch_bounds__(256) k_dspark_build_screen_i4(
    const uint8_t* __restrict__ w_q8_0,
    uint8_t* __restrict__ out_i4,
    float* __restrict__ out_scales,
    int vocab, int hidden) {
    const int row = blockIdx.x;
    if (row >= vocab) return;
    const int tid = threadIdx.x;
    const int n_blk = hidden >> 5;
    const uint8_t* row_p = w_q8_0 + static_cast<size_t>(row) * static_cast<size_t>(n_blk) * 34u;

    float amax = 0.0f;
    for (int b = tid; b < n_blk; b += 256) {
        const uint8_t* bp = row_p + static_cast<size_t>(b) * 34u;
        uint16_t d_bits;
        memcpy(&d_bits, bp, 2);
        const float d = fabsf(__half2float(*reinterpret_cast<const __half*>(&d_bits)));
        const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 2);
        int32_t m_q = 0;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            int32_t v = static_cast<int32_t>(qs[j]);
            v = (v < 0) ? -v : v;
            if (v > m_q) m_q = v;
        }
        amax = fmaxf(amax, static_cast<float>(m_q) * d);
    }
    // Block max reduction
    __shared__ float s_mx[8];
    const int warp = tid >> 5;
    const int lane = tid & 31;
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor(amax, off, 32));
    }
    if (lane == 0) s_mx[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_mx[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off >= 1; off >>= 1) v = fmaxf(v, __shfl_xor(v, off, 32));
        if (lane == 0) s_mx[0] = v;
    }
    __syncthreads();

    const float row_amax = s_mx[0];
    const float sc = row_amax * (1.0f / 7.0f);
    const float inv = (row_amax > 0.0f) ? (7.0f / row_amax) : 0.0f;
    if (tid == 0) out_scales[row] = sc;

    uint8_t* dst = out_i4 + static_cast<size_t>(row) * (hidden >> 1);
    for (int b = tid; b < n_blk; b += 256) {
        const uint8_t* bp = row_p + static_cast<size_t>(b) * 34u;
        uint16_t d_bits;
        memcpy(&d_bits, bp, 2);
        const float d = __half2float(*reinterpret_cast<const __half*>(&d_bits)) * inv;
        const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 2);
        uint8_t* out_b = dst + b * 16;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            int q0 = max(-7, min(7, __float2int_rn(static_cast<float>(qs[2 * j + 0]) * d)));
            int q1 = max(-7, min(7, __float2int_rn(static_cast<float>(qs[2 * j + 1]) * d)));
            out_b[j] = static_cast<uint8_t>((q0 & 0xF) | ((q1 & 0xF) << 4));
        }
    }
}

// Fast 7-slot INT4 Screening GEMM (220 MiB vs 492 MiB Q8_0 lm_head -> 2.2x less traffic!)
// Grid: ((vocab + 3) / 4), Block: 128 (4 waves = 4 vocab rows; caches all n_dr<=7 FP16 h rows in 32 KB LDS)
__global__ void __launch_bounds__(128) k_dspark_screen_i4(
    const uint8_t* __restrict__ w_i4,
    const float* __restrict__ w_scales,
    const float* __restrict__ h_f32,
    float* __restrict__ base_logits,
    int vocab, int hidden, int n_dr) {
    __shared__ __half2 s_h[7][1152];  // 7 x 2304 halfs = 32,256 bytes!
    const int tid = threadIdx.x;
    const int h2 = hidden >> 1;
    for (int m = 0; m < n_dr; ++m) {
        const float2* src2 = reinterpret_cast<const float2*>(h_f32 + static_cast<size_t>(m) * hidden);
        for (int i = tid; i < h2; i += 128) {
            const float2 v = src2[i];
            s_h[m][i] = __halves2half2(__float2half_rn(v.x), __float2half_rn(v.y));
        }
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= vocab) return;

    const uint4* w16 = reinterpret_cast<const uint4*>(w_i4 + static_cast<size_t>(row) * h2);
    const int n_u4 = h2 >> 4;  // 1152 / 16 = 72
    __half2 acc[7];
#pragma unroll
    for (int m = 0; m < 7; ++m) acc[m] = __float2half2_rn(0.0f);

    auto unpack_i4_h2 = [](uint32_t byte) -> __half2 {
        int q0 = static_cast<int>(byte & 0xFu);
        int q1 = static_cast<int>((byte >> 4) & 0xFu);
        if (q0 >= 8) q0 -= 16;
        if (q1 >= 8) q1 -= 16;
        return __halves2half2(__int2half_rn(q0), __int2half_rn(q1));
    };

    for (int i = lane; i < n_u4; i += 32) {
        const uint4 v = w16[i];
        __half2 ws[16];
        ws[0]  = unpack_i4_h2(v.x >>  0); ws[1]  = unpack_i4_h2(v.x >>  8);
        ws[2]  = unpack_i4_h2(v.x >> 16); ws[3]  = unpack_i4_h2(v.x >> 24);
        ws[4]  = unpack_i4_h2(v.y >>  0); ws[5]  = unpack_i4_h2(v.y >>  8);
        ws[6]  = unpack_i4_h2(v.y >> 16); ws[7]  = unpack_i4_h2(v.y >> 24);
        ws[8]  = unpack_i4_h2(v.z >>  0); ws[9]  = unpack_i4_h2(v.z >>  8);
        ws[10] = unpack_i4_h2(v.z >> 16); ws[11] = unpack_i4_h2(v.z >> 24);
        ws[12] = unpack_i4_h2(v.w >>  0); ws[13] = unpack_i4_h2(v.w >>  8);
        ws[14] = unpack_i4_h2(v.w >> 16); ws[15] = unpack_i4_h2(v.w >> 24);
        const int base = i * 16;
#pragma unroll
        for (int m = 0; m < 7; ++m) {
            if (m < n_dr) {
                const __half2* hp = &s_h[m][base];
                __half2 a = acc[m];
#pragma unroll
                for (int j = 0; j < 16; ++j) a = __hfma2(ws[j], hp[j], a);
                acc[m] = a;
            }
        }
    }
    const float sc_r = w_scales[row];
#pragma unroll
    for (int m = 0; m < 7; ++m) {
        if (m < n_dr) {
            const float2 f2 = __half22float2(acc[m]);
            const float sum = dspark_warp_sum(f2.x + f2.y);
            if (lane == 0) base_logits[static_cast<size_t>(m) * vocab + row] = sum * sc_r;
        }
    }
}

__global__ void __launch_bounds__(256) k_dspark_top_cand_s1(
    const float* __restrict__ base_logits,
    int vocab,
    int ld,
    int32_t* __restrict__ tmp_ids,
    float* __restrict__ tmp_vals) {
    const int s = blockIdx.y;
    const int ch = blockIdx.x;  // 0..127
    const int tid = threadIdx.x;
    const float* lg = base_logits + static_cast<size_t>(s) * ld;

    float b0 = -3e38f, b1 = -3e38f;
    int32_t i0 = 0, i1 = 0;
    for (int base = ch * 256; base < vocab; base += 128 * 256) {
        const int idx = base + tid;
        if (idx < vocab) {
            const float v = lg[idx];
            if (v > b0) {
                b1 = b0; i1 = i0;
                b0 = v;  i0 = idx;
            } else if (v > b1) {
                b1 = v;  i1 = idx;
            }
        }
    }
    const int warp = tid >> 5;
    const int lane = tid & 31;
    float wv0 = b0; int32_t wi0 = i0;
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) {
        const float ov = __shfl_xor(wv0, o, 32);
        const int32_t oi = __shfl_xor(wi0, o, 32);
        if (ov > wv0 || (ov == wv0 && oi < wi0)) { wv0 = ov; wi0 = oi; }
    }
    float wv1 = (i0 == wi0) ? b1 : b0;
    int32_t wi1 = (i0 == wi0) ? i1 : i0;
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) {
        const float ov = __shfl_xor(wv1, o, 32);
        const int32_t oi = __shfl_xor(wi1, o, 32);
        if (ov > wv1 || (ov == wv1 && oi < wi1)) { wv1 = ov; wi1 = oi; }
    }
    if (lane == 0) {
        const size_t ob = static_cast<size_t>(s) * 2048 + ch * 16 + warp * 2;
        tmp_ids[ob + 0] = wi0; tmp_vals[ob + 0] = wv0;
        tmp_ids[ob + 1] = wi1; tmp_vals[ob + 1] = wv1;
    }
}

__global__ void __launch_bounds__(256) k_dspark_top_cand_s2(
    const int32_t* __restrict__ tmp_ids,
    const float* __restrict__ tmp_vals,
    int k_cand,
    int32_t* __restrict__ cand_ids,
    float* __restrict__ cand_base) {
    __shared__ int32_t s_id[2048];
    __shared__ float   s_val[2048];
    __shared__ int     hist[256];
    __shared__ uint32_t prefix_s, thr_s;
    __shared__ int need_s, cnt;

    const int s = blockIdx.x;
    const int tid = threadIdx.x;
    for (int i = tid; i < 2048; i += 256) {
        s_id[i]  = tmp_ids[static_cast<size_t>(s) * 2048 + i];
        s_val[i] = tmp_vals[static_cast<size_t>(s) * 2048 + i];
    }
    if (tid == 0) { prefix_s = 0; need_s = k_cand; }
    __syncthreads();

    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        hist[tid] = 0;
        __syncthreads();
        const uint32_t pre = prefix_s;
        for (int i = tid; i < 2048; i += 256) {
            const uint32_t k = dspark_f2key(s_val[i]);
            if (pass == 0 || (k >> (shift + 8)) == (pre >> (shift + 8))) {
                atomicAdd(&hist[(k >> shift) & 255u], 1);
            }
        }
        __syncthreads();
        if (tid == 0) {
            int acc = 0, d = 255;
            const int need = need_s;
            for (; d > 0; --d) {
                if (acc + hist[d] >= need) break;
                acc += hist[d];
            }
            need_s = need - acc;
            prefix_s = pre | (static_cast<uint32_t>(d) << shift);
        }
        __syncthreads();
    }
    if (tid == 0) { thr_s = prefix_s; cnt = 0; }
    __syncthreads();

    const uint32_t thr = thr_s;
    int32_t* o_id = cand_ids + static_cast<size_t>(s) * k_cand;
    float* o_val  = cand_base + static_cast<size_t>(s) * k_cand;
    for (int i = tid; i < 2048; i += 256) {
        if (dspark_f2key(s_val[i]) > thr) {
            const int p = atomicAdd(&cnt, 1);
            if (p < k_cand) { o_id[p] = s_id[i]; o_val[p] = s_val[i]; }
        }
    }
    __syncthreads();
    if (cnt < k_cand) {
        for (int i = tid; i < 2048; i += 256) {
            if (dspark_f2key(s_val[i]) == thr) {
                const int p = atomicAdd(&cnt, 1);
                if (p < k_cand) { o_id[p] = s_id[i]; o_val[p] = s_val[i]; }
            }
        }
    }
}

__global__ void __launch_bounds__(256) k_dspark_markov_prep(
    const int32_t* __restrict__ prev_tok_dev,
    const float* __restrict__ state,
    const float* __restrict__ hidden_s,
    const float* __restrict__ f_rnn_ring,
    const int32_t* __restrict__ apos_dev,
    int frnn_cap,
    const uint16_t* __restrict__ markov_w1_bf16,
    float* __restrict__ joint_out,
    int rank,
    int hidden) {
    const int tid = threadIdx.x;
    const int32_t pt = *prev_tok_dev;
    const int apos = *apos_dev;
    const int fidx = (apos > 0 ? (apos - 1) : 0) % frnn_cap;
    const float* ctx = f_rnn_ring + static_cast<size_t>(fidx) * hidden;

    for (int r = tid; r < rank; r += 256) {
        joint_out[r] = state[r];
        joint_out[rank + r] = dspark_bf16_to_f32(markov_w1_bf16[static_cast<size_t>(pt) * rank + r]);
    }
    for (int d = tid; d < hidden; d += 256) {
        joint_out[2 * rank + d] = hidden_s[d];
        joint_out[2 * rank + hidden + d] = ctx[d];
    }
}

// 1 wave32 per output row, 4 waves (128 threads) per block.
__global__ void __launch_bounds__(128) k_dspark_bf16_matvec_bias(
    const uint16_t* __restrict__ w_bf16,
    const float* __restrict__ bias,
    const float* __restrict__ x,
    float* __restrict__ y,
    int n_in,
    int n_out) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= n_out) return;

    const uint16_t* wr = w_bf16 + static_cast<size_t>(row) * n_in;
    float acc = 0.0f;
    for (int k = lane * 4; k + 3 < n_in; k += 128) {
        const float4 xv = *reinterpret_cast<const float4*>(x + k);
        acc = fmaf(dspark_bf16_to_f32(wr[k + 0]), xv.x, acc);
        acc = fmaf(dspark_bf16_to_f32(wr[k + 1]), xv.y, acc);
        acc = fmaf(dspark_bf16_to_f32(wr[k + 2]), xv.z, acc);
        acc = fmaf(dspark_bf16_to_f32(wr[k + 3]), xv.w, acc);
    }
    acc = dspark_warp_sum(acc);
    if (lane == 0) {
        y[row] = acc + (bias ? bias[row] : 0.0f);
    }
}

__global__ void __launch_bounds__(256) k_dspark_markov_gru_upd(
    const float* __restrict__ proj,
    float* __restrict__ state,
    float* __restrict__ lat_out,
    int rank) {
    const int tid = threadIdx.x;
    for (int r = tid; r < rank; r += 256) {
        const float p0 = proj[r];
        const float p1 = proj[rank + r];
        const float p2 = proj[2 * rank + r];
        const float g = 1.0f / (1.0f + __expf(-p0));
        const float cand = tanhf(p1);
        state[r] = cand + g * (state[r] - cand);
        lat_out[r] = tanhf(p2);
    }
}

// Single-block 256-thread scorer + top-1 selector for k_cand <= 512, rank <= 256.
// Loads lat[0..rank] into shared memory once; each thread scores 1..2 candidate rows.
__global__ void __launch_bounds__(256) k_dspark_markov_score_top1(
    const uint16_t* __restrict__ markov_w2_bf16,
    const float* __restrict__ markov_w2_bias,
    const float* __restrict__ lat,
    const int32_t* __restrict__ cand_ids,
    const float* __restrict__ cand_base,
    int k_cand,
    int rank,
    float softcap,
    int32_t* __restrict__ prev_tok_dev,
    int32_t* __restrict__ out_id_slot,
    float* __restrict__ out_conf_slot) {
    __shared__ float s_lat[256];
    __shared__ float s_scores[512];
    __shared__ int32_t s_ids[512];
    const int tid = threadIdx.x;
    if (tid < rank) s_lat[tid] = lat[tid];
    __syncthreads();

    const float inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
    for (int k = tid; k < k_cand; k += 256) {
        const int32_t row = cand_ids[k];
        const uint16_t* wr = markov_w2_bf16 + static_cast<size_t>(row) * rank;
        float acc = 0.0f;
        for (int r = 0; r < rank; ++r) {
            acc = fmaf(dspark_bf16_to_f32(wr[r]), s_lat[r], acc);
        }
        float raw = cand_base[k] + acc + markov_w2_bias[row];
        if (softcap > 0.0f) {
            raw = softcap * tanhf(raw * inv_cap);
        }
        s_scores[k] = raw;
        s_ids[k] = row;
    }
    __syncthreads();

    if (tid == 0) {
        float best_v = -3e38f;
        int32_t best_id = 0;
        for (int k = 0; k < k_cand; ++k) {
            const float v = s_scores[k];
            const int32_t id = s_ids[k];
            if (v > best_v || (v == best_v && id < best_id)) {
                best_v = v;
                best_id = id;
            }
        }
        float z = 0.0f;
        for (int k = 0; k < k_cand; ++k) {
            z += expf(s_scores[k] - best_v);
        }
        *prev_tok_dev = best_id;
        *out_id_slot = best_id;
        *out_conf_slot = (z > 0.0f) ? (1.0f / z) : 0.0f;
    }
}

}  // namespace

extern "C" {

int tki_dspark_mix_taps(const float* tap0, const float* tap1,
                        const float* tap2, const float* tap3,
                        const float* mix_w_4, const float* norm_w,
                        float* out, const int32_t* pos_arr, int ring_cap,
                        int n_tok, int hidden, float rms_eps, void* stream) {
    if (n_tok <= 0) return 0;
    k_dspark_mix_taps<<<n_tok, 256, 0, static_cast<hipStream_t>(stream)>>>(
        tap0, tap1, tap2, tap3, mix_w_4, norm_w, out, pos_arr, ring_cap, n_tok, hidden, rms_eps);
    return (hipGetLastError() == hipSuccess) ? 0 : -1;
}

int tki_dspark_rmsnorm_rope(float* x, const float* norm_w, const int32_t* pos_arr,
                            float rope_theta, float rms_eps,
                            int n_tok, int n_heads, int head_dim, void* stream) {
    if (n_tok <= 0 || n_heads <= 0) return 0;
    dim3 grid(n_heads, n_tok);
    k_dspark_rmsnorm_rope<<<grid, head_dim, 0, static_cast<hipStream_t>(stream)>>>(
        x, norm_w, pos_arr, rope_theta, rms_eps, n_tok, n_heads, head_dim);
    return (hipGetLastError() == hipSuccess) ? 0 : -1;
}

int tki_dspark_kv_store_f16(const float* k_f32, const float* v_f32,
                            void* k_cache, void* v_cache,
                            const int32_t* pos_arr, int n_tok,
                            int n_kv, int head_dim, int cap, int is_swa, void* stream) {
    if (n_tok <= 0) return 0;
    const int kv_dim = n_kv * head_dim;
    dim3 grid((kv_dim + 255) / 256, n_tok);
    k_dspark_kv_store_f16<<<grid, 256, 0, static_cast<hipStream_t>(stream)>>>(
        k_f32, v_f32, static_cast<__half*>(k_cache), static_cast<__half*>(v_cache),
        pos_arr, n_tok, kv_dim, cap, is_swa);
    return (hipGetLastError() == hipSuccess) ? 0 : -1;
}

int tki_dspark_fill_mask(const float* mask_embd, float* cur,
                         int block_size, int hidden, void* stream) {
    if (block_size <= 1) return 0;
    k_dspark_fill_mask<<<block_size - 1, 256, 0, static_cast<hipStream_t>(stream)>>>(
        mask_embd, cur, block_size, hidden);
    return (hipGetLastError() == hipSuccess) ? 0 : -1;
}

int tki_dspark_block_attn(const float* q, const float* kd, const float* vd,
                          const void* ctx_k_f16, const void* ctx_v_f16,
                          const int32_t* apos_dev, int is_swa, int swa_win, int ctx_cap,
                          int block_size, int n_head, int n_kv, int head_dim,
                          float* out, void* stream) {
    if (head_dim != 128) return -2;
    dim3 grid(n_head, block_size);
    k_dspark_block_attn_128<<<grid, 128, 0, static_cast<hipStream_t>(stream)>>>(
        q, kd, vd, static_cast<const __half*>(ctx_k_f16), static_cast<const __half*>(ctx_v_f16),
        apos_dev, is_swa, swa_win, ctx_cap, block_size, n_head, n_kv, out);
    return (hipGetLastError() == hipSuccess) ? 0 : -1;
}

int tki_dspark_swiglu(const float* gate, const float* up, float* out, int n, void* stream) {
    if (n <= 0) return 0;
    k_dspark_swiglu<<<(n + 255) / 256, 256, 0, static_cast<hipStream_t>(stream)>>>(
        gate, up, out, n);
    return (hipGetLastError() == hipSuccess) ? 0 : -1;
}

int tki_dspark_build_screen_i4(const void* w_q8_0, uint8_t* out_i4, float* out_scales,
                               int vocab, int hidden, void* stream) {
    if (vocab <= 0 || hidden <= 0) return 0;
    k_dspark_build_screen_i4<<<static_cast<unsigned>(vocab), 256, 0, static_cast<hipStream_t>(stream)>>>(
        static_cast<const uint8_t*>(w_q8_0), out_i4, out_scales, vocab, hidden);
    return (hipGetLastError() == hipSuccess) ? 0 : -1;
}

int tki_dspark_screen_i4(const uint8_t* w_i4, const float* w_scales,
                         const float* h_f32, float* base_logits,
                         int vocab, int hidden, int n_dr, void* stream) {
    if (vocab <= 0 || n_dr <= 0 || n_dr > 7 || hidden > 2304) return -2;
    k_dspark_screen_i4<<<static_cast<unsigned>((vocab + 3) / 4), 128, 0, static_cast<hipStream_t>(stream)>>>(
        w_i4, w_scales, h_f32, base_logits, vocab, hidden, n_dr);
    return (hipGetLastError() == hipSuccess) ? 0 : -1;
}

int tki_dspark_top_cand(const float* base_logits, int vocab, int ld,
                        int n_slots, int k_cand,
                        int32_t* tmp_ids, float* tmp_vals,
                        int32_t* cand_ids, float* cand_base, void* stream) {
    if (n_slots <= 0 || k_cand <= 0) return 0;
    hipStream_t s = static_cast<hipStream_t>(stream);
    k_dspark_top_cand_s1<<<dim3(128, n_slots), 256, 0, s>>>(
        base_logits, vocab, ld, tmp_ids, tmp_vals);
    k_dspark_top_cand_s2<<<n_slots, 256, 0, s>>>(
        tmp_ids, tmp_vals, k_cand, cand_ids, cand_base);
    return (hipGetLastError() == hipSuccess) ? 0 : -1;
}

int tki_dspark_markov_prep(const int32_t* prev_tok_dev, const float* state,
                           const float* hidden_s, const float* f_rnn_ring,
                           const int32_t* apos_dev, int frnn_cap,
                           const uint16_t* markov_w1_bf16,
                           float* joint_out, int rank, int hidden, void* stream) {
    k_dspark_markov_prep<<<1, 256, 0, static_cast<hipStream_t>(stream)>>>(
        prev_tok_dev, state, hidden_s, f_rnn_ring, apos_dev, frnn_cap,
        markov_w1_bf16, joint_out, rank, hidden);
    return (hipGetLastError() == hipSuccess) ? 0 : -1;
}

int tki_dspark_bf16_matvec_bias(const uint16_t* w_bf16, const float* bias,
                                const float* x, float* y,
                                int n_in, int n_out, void* stream) {
    if (n_out <= 0) return 0;
    k_dspark_bf16_matvec_bias<<<(n_out + 3) / 4, 128, 0, static_cast<hipStream_t>(stream)>>>(
        w_bf16, bias, x, y, n_in, n_out);
    return (hipGetLastError() == hipSuccess) ? 0 : -1;
}

int tki_dspark_markov_gru_upd(const float* proj, float* state, float* lat_out,
                              int rank, void* stream) {
    k_dspark_markov_gru_upd<<<1, 256, 0, static_cast<hipStream_t>(stream)>>>(
        proj, state, lat_out, rank);
    return (hipGetLastError() == hipSuccess) ? 0 : -1;
}

int tki_dspark_markov_score_top1(const uint16_t* markov_w2_bf16,
                                 const float* markov_w2_bias,
                                 const float* lat,
                                 const int32_t* cand_ids,
                                 const float* cand_base,
                                 int k_cand, int rank, float softcap,
                                 int32_t* prev_tok_dev,
                                 int32_t* out_id_slot,
                                 float* out_conf_slot,
                                 void* stream) {
    k_dspark_markov_score_top1<<<1, 256, 0, static_cast<hipStream_t>(stream)>>>(
        markov_w2_bf16, markov_w2_bias, lat, cand_ids, cand_base,
        k_cand, rank, softcap, prev_tok_dev, out_id_slot, out_conf_slot);
    return (hipGetLastError() == hipSuccess) ? 0 : -1;
}

}  // extern "C"
