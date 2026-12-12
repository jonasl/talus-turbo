// src/kernels/cuda/gemma4_attn.cu - Gemma 4 26B A4B attention over FP32 KV
// pools (windowed ring + full context); see include/strata/kernels/gemma4_attn.hpp.
//
// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT

#include "strata/kernels/gemma4_attn.hpp"

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cfloat>
#include <cmath>

namespace strata::kernels {
namespace {

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// 8 elements [d0, d0+8) of physical row `phys`, KV head `kvh`, from an FP32
// pool of rows x n_kv x head_dim floats.
__device__ __forceinline__ void ld8(const float* pool, int kvh, int phys, int head_dim, int row_elems, int d0,
                                    float* out) {
    const float* p = pool + static_cast<long long>(phys) * row_elems + kvh * head_dim + d0;
#pragma unroll
    for (int i = 0; i < 8; ++i) out[i] = p[i];
}

// This lane's whole-head slice of one row: the NH tiling's guarded ld8 batch.
template <int NH>
__device__ __forceinline__ void ld8_head(const float* pool, int kvh, int phys, int head_dim, int row_elems, int d0,
                                          float (&out)[NH][8]) {
#pragma unroll
    for (int ih = 0; ih < NH; ++ih) {
        const int dd = d0 + (NH > 1 ? ih << 8 : 0);
        if (dd < head_dim) ld8(pool, kvh, phys, head_dim, row_elems, dd, out[ih]);
    }
}

// q·k over one row's slice — the serial loop's accumulation order exactly.
template <int NH>
__device__ __forceinline__ float dot_qk(const float (&kv)[NH][8], const float (&qv)[NH][8], int head_dim, int d0) {
    float s = 0.f;
#pragma unroll
    for (int ih = 0; ih < NH; ++ih) {
        const int dd = d0 + (NH > 1 ? ih << 8 : 0);
        if (dd >= head_dim) continue;
#pragma unroll
        for (int i = 0; i < 8; ++i) s += qv[ih][i] * kv[ih][i];
    }
    return s;
}

// ---- decode ----------------------------------------------------------------
// Warp = (token, head); lanes hold an 8-wide slice of the head dim.  Two
// passes over the (windowed) row set — scores to a fixed (m, l), then p
// recomputed bit-identically and folded into V — matching the engine's host
// oracle up to FP32 re-association.  Pools mask by absolute write count and
// modular row age X = (filled-1-r) % rows (see the decode kernel); a null
// `v_pool` means the pool is global
// (V ≡ K).  Block: (n_tok, n_kv, subgroup), 32·⌈G/n_sub⌉ threads; the warp
// at slot `s = threadIdx.x/32` takes head kvh·G + s (n_sub = 1 unless G ≥ 16).
template <int G, int NH>
__global__ void gemma4_decode_kernel(const float* __restrict__ q, const float* __restrict__ k_pool,
                                     const float* __restrict__ v_pool, float* __restrict__ out,
                                     const int32_t* __restrict__ pos_dev, const int n_head, const int n_kv,
                                     const int head_dim, const int rows, const int window, const int filled,
                                     const float scale) {
    const int lane = threadIdx.x & 31;
    const int b = blockIdx.x, kvh = blockIdx.y;
    const int d0 = lane * 8;
    const int h = kvh * G + static_cast<int>(blockIdx.z) * (static_cast<int>(blockDim.x) >> 5) +
                  static_cast<int>(threadIdx.x >> 5);  // heads ride blockIdx.z when blockDim can't host G warps  // lane-8 mapping: head_dim ≤ 256·NH

    const int row_elems = n_kv * head_dim;
    const bool full = (v_pool == nullptr);
    const float* const vp = full ? k_pool : v_pool;
    // `full` is the legacy V≡K pool sentinel; window <= 0 is the engine's
    // signal for a global (non-sliding) layer whose V pool is a distinct
    // allocation (HF k_eq_v values are norm-and-raw, K is roped — the two
    // never alias in the new pools, so aliasing must not imply windowing).
    const int hi = (full || window <= 0) ? rows - 1 : window;

    float qv[NH][8];
#pragma unroll
    for (int ih = 0; ih < NH; ++ih) {
        const int dd = d0 + (NH > 1 ? ih << 8 : 0);
        if (dd < head_dim) {
#pragma unroll
            for (int i = 0; i < 8; ++i) qv[ih][i] = q[(static_cast<long long>(b) * n_head + h) * head_dim + dd + i];
        }
    }

    const int pos = pos_dev[b];
    // Absolute-time ring mask.  `filled` is the ABSOLUTE stored count after
    // this chunk's store, so physical row r holds logical time
    // t(r) = filled-1-X with X = (filled-1-r) mod rows the row's age from the
    // newest write; the query sits at absolute position `pos`, i.e. D =
    // filled-1-pos writes back.  Causality is t <= pos (X >= D) and the
    // window pos-t <= hi (X-D <= hi).  Below the first ring fill this is
    // bitwise the old `(r-base)%rows` age mask (X = filled-1-r, D shifts with
    // it); past the fill the modular X recovers the true times the flat age
    // formula silently dropped — every SWA row was skipped once pos passed
    // ~2xwindow and decode degenerated to garbage.  Unwritten rows (r >=
    // filled) are excluded by the scan bound, which the old mask folded into
    // `age > pos`.
    const int D = filled - 1 - pos;
    const int lim = filled < rows ? filled : rows;
    float m = -FLT_MAX, l = 0.f;

    // Depth-2 software pipeline over the row scan: the serial loop paid a full
    // DRAM latency per row (the deep-context decode collapse: ~4.5us/row of
    // stall behind one dependent K load).  Rows are consumed in order and the
    // dots + online-softmax updates run in the serial loop's exact operation
    // order, so results stay bitwise identical; only the loads move ahead.
    // Out-of-range prefetch indices clamp into the pool — duplicates past the
    // scan bound are never consumed.
    float kA[NH][8], kB[NH][8];
    if (lim > 0) {
        ld8_head<NH>(k_pool, kvh, 0, head_dim, row_elems, d0, kA);
        ld8_head<NH>(k_pool, kvh, lim > 1 ? 1 : 0, head_dim, row_elems, d0, kB);
    }
    // One row's contribution to (m, l): the serial loop's body minus the load.
    auto apply_scores = [&](int r, float s) {
        const int X = (filled - 1 - r + rows) % rows;
        if (X < D || X - D > hi) return;
        s = warp_sum(s) * scale;
        const float mx = fmaxf(m, warp_max(s));
        l = l * __expf(m - mx) + __expf(s - mx);
        m = mx;
    };
    int r = 0;
    for (; r + 1 < lim; r += 2) {
        const float s0 = dot_qk<NH>(kA, qv, head_dim, d0);
        ld8_head<NH>(k_pool, kvh, r + 2 < lim ? r + 2 : lim - 1, head_dim, row_elems, d0, kA);
        const float s1 = dot_qk<NH>(kB, qv, head_dim, d0);
        ld8_head<NH>(k_pool, kvh, r + 3 < lim ? r + 3 : lim - 1, head_dim, row_elems, d0, kB);
        apply_scores(r, s0);
        apply_scores(r + 1, s1);
    }
    if (r < lim) {
        apply_scores(r, dot_qk<NH>(kA, qv, head_dim, d0));
    }
    if (l == 0.f) {  // empty causal set (fresh-sequence edge)
#pragma unroll
        for (int ih = 0; ih < NH; ++ih) {
            const int dd = d0 + (NH > 1 ? ih << 8 : 0);
            if (dd >= head_dim) continue;
#pragma unroll
            for (int i = 0; i < 8; ++i) out[(static_cast<long long>(b) * n_head + h) * head_dim + dd + i] = 0.f;
        }
        return;
    }
    float acc[NH][8];
#pragma unroll
    for (int ih = 0; ih < NH; ++ih)
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[ih][i] = 0.f;

    // Pass 2, same pipeline: K depth 2, V one row ahead (its load is
    // independent of the probability).  Per row the dot, the warp reduction,
    // the probability and the accumulation keep the serial loop's order.
    float vA[NH][8], vB[NH][8];
    if (lim > 0) {
        ld8_head<NH>(vp, kvh, 0, head_dim, row_elems, d0, vA);
        ld8_head<NH>(vp, kvh, lim > 1 ? 1 : 0, head_dim, row_elems, d0, vB);
    }
    auto fold_row = [&](int r, float s, const float (&v)[NH][8]) {
        const int X = (filled - 1 - r + rows) % rows;
        if (X < D || X - D > hi) return;
        const float p = __expf(warp_sum(s) * scale - m);
#pragma unroll
        for (int ih = 0; ih < NH; ++ih) {
            const int dd = d0 + (NH > 1 ? ih << 8 : 0);
            if (dd >= head_dim) continue;
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[ih][i] += p * v[ih][i];
        }
    };
    r = 0;
    for (; r + 1 < lim; r += 2) {
        const float s0 = dot_qk<NH>(kA, qv, head_dim, d0);
        ld8_head<NH>(k_pool, kvh, r + 2 < lim ? r + 2 : lim - 1, head_dim, row_elems, d0, kA);
        fold_row(r, s0, vA);
        const float s1 = dot_qk<NH>(kB, qv, head_dim, d0);
        ld8_head<NH>(k_pool, kvh, r + 3 < lim ? r + 3 : lim - 1, head_dim, row_elems, d0, kB);
        fold_row(r + 1, s1, vB);
        // V refills land after their consumers: vA served row r, vB row r+1.
        ld8_head<NH>(vp, kvh, r + 2 < lim ? r + 2 : lim - 1, head_dim, row_elems, d0, vA);
        ld8_head<NH>(vp, kvh, r + 3 < lim ? r + 3 : lim - 1, head_dim, row_elems, d0, vB);
    }
    if (r < lim) {
        fold_row(r, dot_qk<NH>(kA, qv, head_dim, d0), vA);
    }
    const float inv = 1.f / l;
#pragma unroll
    for (int ih = 0; ih < NH; ++ih) {
        const int dd = d0 + (NH > 1 ? ih << 8 : 0);
        if (dd >= head_dim) continue;
#pragma unroll
        for (int i = 0; i < 8; ++i) out[(static_cast<long long>(b) * n_head + h) * head_dim + dd + i] = acc[ih][i] * inv;
    }
}

// ---- prefill ---------------------------------------------------------------
// Query rows ARE part of the pool: their logical ages are the consecutive
// span `age0 + b`, `age0 = filled - n_tok`.  Causality and the window bind
// on ages — the ring scrambles physical order, so rows are scanned with
// `continue`, never `break`.  Online softmax per warp; optional
// [n_tok, n_tok] FP32 mask biases (null = pure causal).
// Block: (⌈n_tok/Q_TILE⌉, n_kv, subgroup), 32·Q_TILE·⌈G/n_sub⌉ threads; a
// warp takes the head kvh·G + (wid/Q_TILE) and the query row
// b = blockIdx.x·Q_TILE + wid%Q_TILE.
template <int G, int Q_TILE, int NH>
__global__ void gemma4_prefill_kernel(const float* __restrict__ q, const float* __restrict__ k_pool,
                                      const float* __restrict__ v_pool, float* __restrict__ out,
                                      const float* __restrict__ mask, const int n_tok, const int n_head,
                                      const int n_kv, const int head_dim, const int rows, const int window,
                                      const int filled, const int age0, const float scale) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int tile = blockIdx.x, kvh = blockIdx.y;
    const int d0 = lane * 8;
    const int head = kvh * G + (static_cast<int>(blockIdx.z) * (static_cast<int>(blockDim.x) >> 5) + wid) / Q_TILE;
    if (d0 >= head_dim || head >= (kvh + 1) * G) return;

    const int b = tile * Q_TILE + wid % Q_TILE;
    if (b >= n_tok) return;
    const int row_elems = n_kv * head_dim;
    const bool full = (v_pool == nullptr);
    const float* const vp = full ? k_pool : v_pool;
    // Absolute logical position of this query (`age0` counts absolute writes:
    // filled - n_tok + b) and the decode kernel's ring mask in X/D form —
    // see `gemma4_decode_kernel` for why the flat age formula fails past the
    // first ring fill.
    const int qpos = age0 + b;
    const int D = filled - 1 - qpos;
    const int lim = filled < rows ? filled : rows;

    float qq[NH][8];
#pragma unroll
    for (int ih = 0; ih < NH; ++ih) {
        const int dd = d0 + (NH > 1 ? ih << 8 : 0);
        if (dd < head_dim) {
#pragma unroll
            for (int i = 0; i < 8; ++i) qq[ih][i] = q[(static_cast<long long>(b) * n_head + head) * head_dim + dd + i];
        }
    }

    float m = -FLT_MAX, l = 0.f;
    float acc[NH][8];
#pragma unroll
    for (int ih = 0; ih < NH; ++ih)
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[ih][i] = 0.f;

    for (int r = 0; r < lim; ++r) {
        const int X = (filled - 1 - r + rows) % rows;
        if (X < D) continue;
        if (window > 0 && X - D > window) continue;
        float s = 0.f;
#pragma unroll
        for (int ih = 0; ih < NH; ++ih) {
            const int dd = d0 + (NH > 1 ? ih << 8 : 0);
            if (dd >= head_dim) continue;
            float kv[8];
            ld8(k_pool, kvh, r, head_dim, row_elems, dd, kv);
#pragma unroll
            for (int i = 0; i < 8; ++i) s += qq[ih][i] * kv[i];
        }
        s = warp_sum(s) * scale;
        if (mask) s += mask[static_cast<long long>(b) * n_tok + r];
        const float mx = fmaxf(m, warp_max(s));
        const float corr = __expf(m - mx);
        const float p = __expf(s - mx);
        m = mx;
        l = l * corr + p;
#pragma unroll
        for (int ih = 0; ih < NH; ++ih) {
            const int dd = d0 + (NH > 1 ? ih << 8 : 0);
            if (dd >= head_dim) continue;
#pragma unroll
            for (int i = 0; i < 8; ++i)
                acc[ih][i] = acc[ih][i] * corr + p * vp[static_cast<long long>(r) * row_elems + kvh * head_dim + dd + i];
        }
    }
    const float inv = l > 0.f ? 1.f / l : 0.f;
#pragma unroll
    for (int ih = 0; ih < NH; ++ih) {
        const int dd = d0 + (NH > 1 ? ih << 8 : 0);
        if (dd >= head_dim) continue;
#pragma unroll
        for (int i = 0; i < 8; ++i) out[(static_cast<long long>(b) * n_head + head) * head_dim + dd + i] = acc[ih][i] * inv;
    }
}

// ---- head norm + p-RoPE -----------------------------------------------------
// One block per (token, head) row; blockDim.x == head_dim ∈ {256, 512}.
// RMSNorm the row, then NEOX-rotate the halves with per-pair frequencies read
// from `omega` (`sincosf` at runtime, so positions need no host-side table
// up to max_ctx).  `omega` holds head_dim/2 entries: the first
// `rope_angles` (64) carry base^(-2j/head_dim), the identity tail is zero —
// `sincosf(p·0)` is exactly (cos, sin) = (1, 0).  Positions are de-muxed
// GQA-style: row r belongs to token r / pos_div.
__global__ void __launch_bounds__(512) gemma4_head_norm_rope_kernel(float* __restrict__ x,
                                                                     const float* __restrict__ w, const float eps,
                                                                     const int head_dim,
                                                                     const float* __restrict__ omega,
                                                                     const int32_t* __restrict__ pos,
                                                                     const int pos_div) {
    __shared__ float red[16];
    const int r = blockIdx.x, d = threadIdx.x;
    float* row = x + static_cast<size_t>(r) * head_dim;
    const float v = row[d];
    float ss = v * v;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor(ss, o, 32);
    const int nw = head_dim >> 5;
    if ((d & 31) == 0) red[d >> 5] = ss;
    __syncthreads();
    if (d == 0) {
        float t = 0.f;
        for (int i = 0; i < nw; ++i) t += red[i];
        red[0] = t;
    }
    __syncthreads();
    const float y = v * rsqrtf(red[0] / static_cast<float>(head_dim) + eps) * (w ? w[d] : 1.f);
    row[d] = y;
    __syncthreads();
    const int half = head_dim >> 1;
    if (d < half && omega && pos) {  // null omega/pos = value-vector call: norm only
                                     // (HF Gemma4TextAttention applies its weightless
                                     // v_norm to raw v / raw-k-as-v before any rope)
        const int p = pos[pos_div > 0 ? r / pos_div : 0];
        float c = 1.f, sn = 0.f;
        sincosf(static_cast<float>(p) * omega[d], &sn, &c);
        const float a = row[d], b = row[d + half];
        row[d] = a * c - b * sn;
        row[d + half] = a * sn + b * c;
    }
}

}  // namespace

void gemma4_attn_decode_step(const float* q, const void* k_pool, const void* v_pool, float* out, float* scratch,
                             int n_tok, int n_head, int n_kv, int head_dim, int kv_stride, int window, int filled,
                             float scale, const int32_t* pos_dev, void* stream) {
    (void) scratch;
    const int rows = kv_stride;
    // `filled` is the ABSOLUTE stored count (ring wraps are the kernel's X/D
    // mask's job — see gemma4_decode_kernel); it used to arrive capped at
    // `rows`, which zeroed the mask past the first ring fill.
    const int G = n_head / n_kv;
    const int n_sub = G >= 16 ? 1 : G;  // >16 heads in flight per warp spills
    const int threads = 32 * ((G + n_sub - 1) / n_sub);
    const dim3 grid(static_cast<unsigned>(n_tok), static_cast<unsigned>(n_kv), static_cast<unsigned>(n_sub));
    const auto kp = static_cast<const float*>(k_pool);
    // Pass the V pool through verbatim: a distinct allocation is honoured
    // even when it happens to equal `k_pool` numerically after pointer
    // arithmetic would suggest aliasing; only a null V pool means V ≡ K.
    const auto vp = static_cast<const float*>(v_pool);
    const auto s = static_cast<cudaStream_t>(stream);
    switch (G) {
        case 2:
            if (head_dim > 256)
                gemma4_decode_kernel<2, 2><<<grid, threads, 0, s>>>(q, kp, vp, out, pos_dev, n_head, n_kv, head_dim,
                                                                     rows, window, filled, scale);
            else
                gemma4_decode_kernel<2, 1><<<grid, threads, 0, s>>>(q, kp, vp, out, pos_dev, n_head, n_kv, head_dim,
                                                                    rows, window, filled, scale);
            break;
        case 8:
            if (head_dim > 256)
                gemma4_decode_kernel<8, 2><<<grid, threads, 0, s>>>(q, kp, vp, out, pos_dev, n_head, n_kv, head_dim,
                                                                     rows, window, filled, scale);
            else
                gemma4_decode_kernel<8, 1><<<grid, threads, 0, s>>>(q, kp, vp, out, pos_dev, n_head, n_kv, head_dim,
                                                                    rows, window, filled, scale);
            break;
        default:
            if (head_dim > 256)
                gemma4_decode_kernel<16, 2><<<grid, threads, 0, s>>>(q, kp, vp, out, pos_dev, n_head, n_kv, head_dim,
                                                                      rows, window, filled, scale);
            else
                gemma4_decode_kernel<16, 1><<<grid, threads, 0, s>>>(q, kp, vp, out, pos_dev, n_head, n_kv, head_dim,
                                                                     rows, window, filled, scale);
    }
}

void gemma4_attn_prefill_step(const float* q, const void* k_pool, const void* v_pool, float* out, int n_tok,
                              int n_head, int n_kv, int head_dim, int p0, int window, int filled, int pool_rows,
                              float scale, const float* mask, void* stream) {
    (void) p0;  // ages, not physical offsets, carry the causality
    // Pool capacity is an explicit argument: pointer-arithmetic inference
    // (the gap between V and K allocations) silently collapsed separate
    // pools to V ≡ K whenever hipMalloc handed V an address *below* K.
    const auto* kp = static_cast<const float*>(k_pool);
    const auto* vp = static_cast<const float*>(v_pool);
    const long long gap = vp ? vp - kp : 0;
    const int rows = pool_rows > 0
                         ? pool_rows
                         : ((vp && gap > 0) ? static_cast<int>(gap / (n_kv * head_dim)) : filled);
    // `filled` absolute stored count (post-store); `age0` is the first
    // query's ABSOLUTE logical position.
    const int age0 = filled - n_tok;
    const int G = n_head / n_kv;
    const int n_sub = G >= 16 ? 1 : G;
    constexpr int Q_TILE = 8;
    const int threads = 32 * Q_TILE * ((G + n_sub - 1) / n_sub);
    const dim3 grid(static_cast<unsigned>((n_tok + Q_TILE - 1) / Q_TILE), static_cast<unsigned>(n_kv),
                    static_cast<unsigned>(n_sub));
    const float* const vpv = vp;
    const auto s = static_cast<cudaStream_t>(stream);
    switch (G) {
        case 2:
            if (head_dim > 256)
                gemma4_prefill_kernel<2, Q_TILE, 2><<<grid, threads, 0, s>>>(
                    q, kp, vpv, out, mask, n_tok, n_head, n_kv, head_dim, rows, window, filled, age0, scale);
            else
                gemma4_prefill_kernel<2, Q_TILE, 1><<<grid, threads, 0, s>>>(q, kp, vpv, out, mask, n_tok, n_head,
                                                                              n_kv, head_dim, rows, window, filled,
                                                                              age0, scale);
            break;
        case 8:
            if (head_dim > 256)
                gemma4_prefill_kernel<8, Q_TILE, 2><<<grid, threads, 0, s>>>(
                    q, kp, vpv, out, mask, n_tok, n_head, n_kv, head_dim, rows, window, filled, age0, scale);
            else
                gemma4_prefill_kernel<8, Q_TILE, 1><<<grid, threads, 0, s>>>(q, kp, vpv, out, mask, n_tok, n_head,
                                                                              n_kv, head_dim, rows, window, filled,
                                                                              age0, scale);
            break;
        default:
            if (head_dim > 256)
                gemma4_prefill_kernel<16, Q_TILE, 2><<<grid, threads, 0, s>>>(
                    q, kp, vpv, out, mask, n_tok, n_head, n_kv, head_dim, rows, window, filled, age0, scale);
            else
                gemma4_prefill_kernel<16, Q_TILE, 1><<<grid, threads, 0, s>>>(q, kp, vpv, out, mask, n_tok, n_head,
                                                                               n_kv, head_dim, rows, window, filled,
                                                                               age0, scale);
    }
}

void gemma4_head_norm_rope(float* x, const float* w, int rows, float eps, int head_dim, const float* omega,
                           const int32_t* pos, int pos_div, void* stream) {
    gemma4_head_norm_rope_kernel<<<rows, static_cast<unsigned>(head_dim), 0, (cudaStream_t)stream>>>(
        x, w, eps, head_dim, omega, pos, pos_div);
}

// ---- binary16 mirror sync ----------------------------------------------------
// One thread per element: logical row `log_start + i / row_floats` maps to its
// physical slot (identity when the pool is linear) in BOTH pools — the mirror
// keeps the FP32 pool's exact physical layout at half the width.
__global__ void gemma4_kv_mirror_kernel(const float* __restrict__ k_src, const float* __restrict__ v_src,
                                        __half* __restrict__ k_dst, __half* __restrict__ v_dst, long long log_start,
                                        long long total, int ring_rows, int row_floats) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int d = static_cast<int>(i % row_floats);
    const long long logical = log_start + i / row_floats;
    const long long slot = ring_rows > 0 ? logical % ring_rows : logical;
    const long long off = slot * row_floats + d;
    k_dst[off] = __float2half(k_src[off]);
    v_dst[off] = __float2half(v_src[off]);
}

void gemma4_kv_mirror_sync(const float* k_src, const float* v_src, void* k_dst, void* v_dst, long long log_start,
                           long long count, int ring_rows, int row_floats, void* stream) {
    if (count <= 0 || row_floats <= 0) return;
    const long long total = count * static_cast<long long>(row_floats);
    constexpr int kThreads = 256;
    const unsigned blocks = static_cast<unsigned>((total + kThreads - 1) / kThreads);
    gemma4_kv_mirror_kernel<<<blocks, kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        k_src, v_src, static_cast<__half*>(k_dst), static_cast<__half*>(v_dst), log_start, total, ring_rows,
        row_floats);
}

}  // namespace strata::kernels
