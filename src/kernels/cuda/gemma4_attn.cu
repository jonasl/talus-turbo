// src/kernels/cuda/gemma4_attn.cu - Gemma 4 26B A4B attention over FP32 KV
// pools (windowed ring + full context); see include/strata/kernels/gemma4_attn.hpp.
//
// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT

#include "strata/kernels/gemma4_attn.hpp"
#include "talus_kv_codec.cuh"

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdlib>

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
    // The SWA bound is window-1 BACK-distances (the query plus the previous
    // window-1 keys — the WMMA prefill kernel's `position+1-window` floor):
    // with ring == window the pool's eviction capped the old `window` slack
    // at the same key set, but a larger ring would expose it.
    const int hi = (full || window <= 0) ? rows - 1 : window - 1;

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
    // P16b window-clamped scan: the retained set is exactly the ages
    // X ∈ [D, min(D+hi, filled-1, rows-1)] — causal, in-window and written.
    // In physical space it is one contiguous modular interval starting at the
    // oldest row rA = (filled-1-hiX) % rows; walked here in ascending
    // physical order (the old loop's order restricted to the retained
    // subset: [0, end2) first when the interval wraps, then [rA, end1)).
    // Same rows in the same order means bitwise-identical results, and the
    // scan width drops from O(min(filled, rows)) to O(window + 1), so a ring
    // wider than the window no longer taxes decode with masked-row iterations
    // and prefetch loads.
    const int hiX = min(min(D + hi, filled - 1), rows - 1);
    const int cnt = hiX >= D ? hiX - D + 1 : 0;
    const int rA = cnt > 0 ? (filled - 1 - hiX) % rows : 0;   // phys row of the oldest retained age
    const int end1 = cnt > 0 ? min(rows, rA + cnt) : 0;       // first-segment end (exclusive)
    const int end2 = rA + cnt > rows ? rA + cnt - rows : 0;   // wrapped young segment end
    float m = -FLT_MAX, l = 0.f;

    // Depth-2 software pipeline over the row scan: the serial loop paid a full
    // DRAM latency per row (the deep-context decode collapse: ~4.5us/row of
    // stall behind one dependent K load).  Rows are consumed in order and the
    // dots + online-softmax updates run in the serial loop's exact operation
    // order, so results stay bitwise identical; only the loads move ahead.
    // Out-of-range prefetch indices clamp into the segment — duplicates past
    // the scan bound are never consumed.
    // One row's contribution to (m, l): the serial loop's body minus the load.
    auto apply_scores = [&](int r, float s) {
        const int X = (filled - 1 - r + rows) % rows;
        if (X < D || X - D > hi) return;
        s = warp_sum(s) * scale;
        const float mx = fmaxf(m, warp_max(s));
        l = l * __expf(m - mx) + __expf(s - mx);
        m = mx;
    };
    // Pass 1 over physical rows [pa, pb): scores into the running (m, l).
    auto scan_scores = [&](int pa, int pb) {
        if (pb <= pa) return;
        float kA[NH][8], kB[NH][8];
        ld8_head<NH>(k_pool, kvh, pa, head_dim, row_elems, d0, kA);
        ld8_head<NH>(k_pool, kvh, pb > pa + 1 ? pa + 1 : pa, head_dim, row_elems, d0, kB);
        int r = pa;
        for (; r + 1 < pb; r += 2) {
            const float s0 = dot_qk<NH>(kA, qv, head_dim, d0);
            ld8_head<NH>(k_pool, kvh, r + 2 < pb ? r + 2 : pb - 1, head_dim, row_elems, d0, kA);
            const float s1 = dot_qk<NH>(kB, qv, head_dim, d0);
            ld8_head<NH>(k_pool, kvh, r + 3 < pb ? r + 3 : pb - 1, head_dim, row_elems, d0, kB);
            apply_scores(r, s0);
            apply_scores(r + 1, s1);
        }
        if (r < pb) {
            apply_scores(r, dot_qk<NH>(kA, qv, head_dim, d0));
        }
    };
    if (end2 > 0) {
        scan_scores(0, end2); // wrapped: young rows first (old ascending order)
        scan_scores(rA, end1);
    } else {
        scan_scores(rA, end1);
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
    // The K pipeline must be RE-PRIMED per segment here: a segment leaves
    // kA/kB holding its last clamped prefetch, and folding the segment's
    // first rows with those stale scores corrupted real rows' V weights on
    // every call (found via the synthetic one-hot mask probe: dims 0/1
    // carried exp(q·K[stale])/l instead of p_0/p_1).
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
    auto scan_fold = [&](int pa, int pb) {
        if (pb <= pa) return;
        float kA[NH][8], kB[NH][8];
        float vA[NH][8], vB[NH][8];
        ld8_head<NH>(k_pool, kvh, pa, head_dim, row_elems, d0, kA);
        ld8_head<NH>(k_pool, kvh, pb > pa + 1 ? pa + 1 : pa, head_dim, row_elems, d0, kB);
        ld8_head<NH>(vp, kvh, pa, head_dim, row_elems, d0, vA);
        ld8_head<NH>(vp, kvh, pb > pa + 1 ? pa + 1 : pa, head_dim, row_elems, d0, vB);
        int r = pa;
        for (; r + 1 < pb; r += 2) {
            const float s0 = dot_qk<NH>(kA, qv, head_dim, d0);
            ld8_head<NH>(k_pool, kvh, r + 2 < pb ? r + 2 : pb - 1, head_dim, row_elems, d0, kA);
            fold_row(r, s0, vA);
            const float s1 = dot_qk<NH>(kB, qv, head_dim, d0);
            ld8_head<NH>(k_pool, kvh, r + 3 < pb ? r + 3 : pb - 1, head_dim, row_elems, d0, kB);
            fold_row(r + 1, s1, vB);
            // V refills land after their consumers: vA served row r, vB row r+1.
            ld8_head<NH>(vp, kvh, r + 2 < pb ? r + 2 : pb - 1, head_dim, row_elems, d0, vA);
            ld8_head<NH>(vp, kvh, r + 3 < pb ? r + 3 : pb - 1, head_dim, row_elems, d0, vB);
        }
        if (r < pb) {
            fold_row(r, dot_qk<NH>(kA, qv, head_dim, d0), vA);
        }
    };
    if (end2 > 0) {
        scan_fold(0, end2); // wrapped: young rows first (old ascending order)
        scan_fold(rA, end1);
    } else {
        scan_fold(cnt > 0 ? rA : 0, end1);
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

// ---- split decode (deep contexts) ----------------------------------------------
// One serial decode scan is a single-warp latency chain per (token, head): at
// depth the row scan dominates decode (~2.3us/row measured under load, and a
// layer only launches n_kv x G = 16 warps).  Splitting each (token, head)'s
// causal row range into `n_split` chunks gives one warp per chunk — occupancy
// scales with depth instead of collapsing behind one dependent-load chain.
// Each chunk writes an unnormalized flash partial {m, l, acc}; a combine
// kernel merges the partials in split order (deterministic for a fixed
// geometry).  The row partition keeps the causal/window mask exact; only the
// softmax re-association moves vs the serial scan — numerics change class at
// depths above the split threshold, gated by needles/multi-turn like P8.
// P16b: chunks partition the token's RETAINED virtual rows [0, cnt) (mapped to
// physical rows through the same rA/eB/wrapped interval as the serial kernel),
// so a ring wider than the window no longer splits masked-out rows into
// empty partials.  `lim` arrives as the worst-case retained count
// min(filled, hi+1, rows), never the raw pool capacity.
// Partial layout per (b, head): n_split slots of (head_dim + 2) floats,
// [0] = m, [1] = l, [2 .. 2+head_dim) = acc.
template <int G, int NH>
__global__ void gemma4_decode_split_kernel(const float* __restrict__ q, const float* __restrict__ k_pool,
                                           const float* __restrict__ v_pool, float* __restrict__ partial,
                                           const int32_t* __restrict__ pos_dev, const int n_head, const int n_kv,
                                           const int head_dim, const int rows, const int window, const int filled,
                                           const int lim, const int chunk, const int n_sub, const int n_split,
                                           const float scale) {
    const int lane = threadIdx.x & 31;
    const int b = blockIdx.x, kvh = blockIdx.y;
    const int d0 = lane * 8;
    const int split = blockIdx.z / n_sub;
    const int h = kvh * G + (blockIdx.z % n_sub) * (static_cast<int>(blockDim.x) >> 5) +
                  static_cast<int>(threadIdx.x >> 5);

    const int row_elems = n_kv * head_dim;
    const bool full = (v_pool == nullptr);
    const float* const vp = full ? k_pool : v_pool;
    // Window semantics match the serial kernel: window-1 back-distances.
    const int hi = (full || window <= 0) ? rows - 1 : window - 1;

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
    const int D = filled - 1 - pos;
    // P16b: with a ring WIDER than the window the retained set is a small
    // contiguous modular interval, so chunks partition its virtual rows
    // [0, cnt) (mapped back to physical order) instead of the whole pool —
    // otherwise half the splits would be masked-out waste.  The default
    // ring == window keeps the historical PHYSICAL partition exactly: deep
    // decode bits never move unless the ring was raised.
    const bool vpart = window > 0 && rows > window;
    const int hiX = min(min(D + hi, filled - 1), rows - 1);
    const int cnt = hiX >= D ? hiX - D + 1 : 0;
    const int rA = cnt > 0 ? (filled - 1 - hiX) % rows : 0;
    const int end2 = rA + cnt > rows ? rA + cnt - rows : 0;
    const int span = vpart ? cnt : lim;
    const int j0 = min(split * chunk, span);
    const int j1 = min(j0 + chunk, span);
    // Virtual j -> physical row (ascending retained order; see serial kernel).
    const auto prow = [&](int j) {
        if (!vpart) return j;
        return end2 > 0 && j < end2 ? j : rA + (j - end2);
    };

    // Single-pass flash form: the online (m, l) update rescales acc with the
    // same correction factor, so one sweep suffices per chunk.
    float m = -FLT_MAX, l = 0.f;
    float acc[NH][8];
#pragma unroll
    for (int ih = 0; ih < NH; ++ih)
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[ih][i] = 0.f;

    for (int j = j0; j < j1; ++j) {
        const int r = prow(j);
        const int X = (filled - 1 - r + rows) % rows;
        if (X < D || X - D > hi) continue;
        float s = 0.f;
#pragma unroll
        for (int ih = 0; ih < NH; ++ih) {
            const int dd = d0 + (NH > 1 ? ih << 8 : 0);
            if (dd >= head_dim) continue;
            float kv[8];
            ld8(k_pool, kvh, r, head_dim, row_elems, dd, kv);
#pragma unroll
            for (int i = 0; i < 8; ++i) s += qv[ih][i] * kv[i];
        }
        float vv[NH][8];
#pragma unroll
        for (int ih = 0; ih < NH; ++ih) {
            const int dd = d0 + (NH > 1 ? ih << 8 : 0);
            if (dd < head_dim) ld8(vp, kvh, r, head_dim, row_elems, dd, vv[ih]);
        }
        s = warp_sum(s) * scale;
        const float mx = fmaxf(m, warp_max(s));
        const float corr = __expf(m - mx);
        const float p = __expf(s - mx);
        l = l * corr + p;
        m = mx;
#pragma unroll
        for (int ih = 0; ih < NH; ++ih) {
            const int dd = d0 + (NH > 1 ? ih << 8 : 0);
            if (dd >= head_dim) continue;
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[ih][i] = acc[ih][i] * corr + p * vv[ih][i];
        }
    }

    const int stride = head_dim + 2;
    float* const dst = partial + ((static_cast<long long>(b) * n_head + h) * n_split + split) * stride;
    if (lane == 0) {
        dst[0] = m;
        dst[1] = l;
    }
#pragma unroll
    for (int ih = 0; ih < NH; ++ih) {
        const int dd = d0 + (NH > 1 ? ih << 8 : 0);
        if (dd >= head_dim) continue;
#pragma unroll
        for (int i = 0; i < 8; ++i) dst[2 + dd + i] = acc[ih][i];
    }
}

// Merge one (b, head)'s chunk partials in ascending split order: online max
// rescale of (L, acc), then normalize.  Empty chunks (l == 0) contribute
// nothing and are skipped; the causal set always holds at least the query's
// own row, so L > 0 whenever any chunk ran.
template <int NH>
__global__ void gemma4_decode_combine_kernel(const float* __restrict__ partial, float* __restrict__ out,
                                             const int n_head, const int head_dim, const int n_split) {
    const int lane = threadIdx.x & 31;
    const int b = blockIdx.x / n_head, h = blockIdx.x % n_head;
    const int d0 = lane * 8;

    float m = -FLT_MAX, l = 0.f;
    float acc[NH][8];
#pragma unroll
    for (int ih = 0; ih < NH; ++ih)
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[ih][i] = 0.f;

    const int stride = head_dim + 2;
    const float* src = partial + (static_cast<long long>(b) * n_head + h) * n_split * stride;
    for (int s = 0; s < n_split; ++s) {
        const float ms = src[s * stride];
        const float ls = src[s * stride + 1];
        if (ls == 0.f) continue;
        if (ms > m) {
            const float corr = __expf(m - ms);
            l *= corr;
#pragma unroll
            for (int ih = 0; ih < NH; ++ih)
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[ih][i] *= corr;
            m = ms;
        }
        const float w = __expf(ms - m);
        l += ls * w;
#pragma unroll
        for (int ih = 0; ih < NH; ++ih) {
            const int dd = d0 + (NH > 1 ? ih << 8 : 0);
            if (dd >= head_dim) continue;
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[ih][i] += src[s * stride + 2 + dd + i] * w;
        }
    }

    const float inv = l > 0.f ? 1.f / l : 0.f;
#pragma unroll
    for (int ih = 0; ih < NH; ++ih) {
        const int dd = d0 + (NH > 1 ? ih << 8 : 0);
        if (dd >= head_dim) continue;
#pragma unroll
        for (int i = 0; i < 8; ++i)
            out[(static_cast<long long>(b) * n_head + h) * head_dim + dd + i] = acc[ih][i] * inv;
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
        // Window semantics match the WMMA prefill kernel and the decode
        // kernels: back-distance ≤ window-1 (the query plus the previous
        // window-1 keys).  With ring == window the pool's eviction capped the
        // older `> window` test at the same key set; a wider ring exposes it.
        if (window > 0 && X - D > window - 1) continue;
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
                                                                     const int pos_div,
                                                                     const float* __restrict__ post_w,
                                                                     const int pairs) {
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
        // P19 derived keys (global layers): pairs with d % half >= `pairs` rotate
        // by an identity angle, so the key's unrotated dims equal the value row and
        // the QUERY carries k_norm there instead.  post_w = the layer's k_norm; the
        // multiply lands after rope, matching gufo's QkvPost exactly (rope never
        // touches those dims).  It MUST happen in the thread that last wrote the
        // element: this thread owns both row[d] and row[d + half] here, while a
        // separate post-rope pass over row[d] would race the cross-thread rope
        // writes of row[half..head_dim) (no barrier between) — observed as
        // run-to-run divergence of the folded query.
        float lo = a * c - b * sn;
        float hi = a * sn + b * c;
        if (post_w && d >= pairs) {
            lo *= post_w[d];           // element d in [pairs, half)
            hi *= post_w[d + half];    // element d+half: (d+half) % half == d
        }
        row[d] = lo;
        row[d + half] = hi;
    } else if (!omega && !pos && post_w && d % half >= pairs) {
        // Null omega/pos (norm-only call): no rope writes are in flight and
        // every thread owns its own element.  This branch MUST stay gated on
        // the null-omega case — with rope in flight, elements [half, head_dim)
        // are written by the d < half threads above (row[d + half]), so an
        // in-place multiply here would race those writes and produce
        // run-to-run varying bytes.
        row[d] *= post_w[d];
    }
}

}  // namespace

void gemma4_attn_decode_step(const float* q, const void* k_pool, const void* v_pool, float* out, float* scratch,
                             int n_tok, int n_head, int n_kv, int head_dim, int kv_stride, int window, int filled,
                             float scale, const int32_t* pos_dev, void* stream) {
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

    // Deep-context split path: one warp per (token, head, chunk) instead of
    // one warp per (token, head), partials merged by the combine kernel.  The
    // threshold is env-tunable (`TALUS_GEMMA4_ATTN_SPLIT`, rows; 0 disables —
    // bitwise-serial fallback).  Chunk target 128 rows: below that the extra
    // launches + partial traffic outweigh the latency hiding.
    static const int split_min = [] {
        const char* e = std::getenv("TALUS_GEMMA4_ATTN_SPLIT");
        return e ? std::atoi(e) : 256;
    }();
    // Split-path sizing span: for SWA layers the retained set never exceeds
    // the window (P16b), so a ring wider than the window must not inflate the
    // split count; `window <= 0` marks global layers, whose span is unchanged.
    int lim = filled < rows ? filled : rows;
    if (window > 0 && lim > window) lim = window;
    if (split_min > 0 && scratch != nullptr && lim >= split_min) {
        constexpr int kChunk = 128;
        // Keep partials inside 3 MiB of the engine's attn scratch.
        const size_t per_split = static_cast<size_t>(n_tok) * n_head * (head_dim + 2) * sizeof(float);
        const int max_split = static_cast<int>((3u << 20) / (per_split == 0 ? 1 : per_split));
        int n_split = (lim + kChunk - 1) / kChunk;
        if (n_split > max_split) n_split = max_split < 2 ? 1 : max_split;
        if (n_split > 1) {
            const int chunk = (lim + n_split - 1) / n_split;
            const dim3 sgrid(static_cast<unsigned>(n_tok), static_cast<unsigned>(n_kv),
                             static_cast<unsigned>(n_sub * n_split));
            switch (G) {
                case 2:
                    if (head_dim > 256)
                        gemma4_decode_split_kernel<2, 2><<<sgrid, threads, 0, s>>>(
                            q, kp, vp, scratch, pos_dev, n_head, n_kv, head_dim, rows, window, filled, lim, chunk,
                            n_sub, n_split, scale);
                    else
                        gemma4_decode_split_kernel<2, 1><<<sgrid, threads, 0, s>>>(
                            q, kp, vp, scratch, pos_dev, n_head, n_kv, head_dim, rows, window, filled, lim, chunk,
                            n_sub, n_split, scale);
                    break;
                case 8:
                    if (head_dim > 256)
                        gemma4_decode_split_kernel<8, 2><<<sgrid, threads, 0, s>>>(
                            q, kp, vp, scratch, pos_dev, n_head, n_kv, head_dim, rows, window, filled, lim, chunk,
                            n_sub, n_split, scale);
                    else
                        gemma4_decode_split_kernel<8, 1><<<sgrid, threads, 0, s>>>(
                            q, kp, vp, scratch, pos_dev, n_head, n_kv, head_dim, rows, window, filled, lim, chunk,
                            n_sub, n_split, scale);
                    break;
                default:
                    if (head_dim > 256)
                        gemma4_decode_split_kernel<16, 2><<<sgrid, threads, 0, s>>>(
                            q, kp, vp, scratch, pos_dev, n_head, n_kv, head_dim, rows, window, filled, lim, chunk,
                            n_sub, n_split, scale);
                    else
                        gemma4_decode_split_kernel<16, 1><<<sgrid, threads, 0, s>>>(
                            q, kp, vp, scratch, pos_dev, n_head, n_kv, head_dim, rows, window, filled, lim, chunk,
                            n_sub, n_split, scale);
            }
            const dim3 cgrid(static_cast<unsigned>(n_tok * n_head));
            if (head_dim > 256)
                gemma4_decode_combine_kernel<2><<<cgrid, 32, 0, s>>>(scratch, out, n_head, head_dim, n_split);
            else
                gemma4_decode_combine_kernel<1><<<cgrid, 32, 0, s>>>(scratch, out, n_head, head_dim, n_split);
            return;
        }
    }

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
        x, w, eps, head_dim, omega, pos, pos_div, nullptr, 0);
}

void gemma4_head_norm_rope_post(float* x, const float* w, int rows, float eps, int head_dim, const float* omega,
                                const int32_t* pos, int pos_div, const float* post_w, int pairs, void* stream) {
    gemma4_head_norm_rope_kernel<<<rows, static_cast<unsigned>(head_dim), 0, (cudaStream_t)stream>>>(
        x, w, eps, head_dim, omega, pos, pos_div, post_w, pairs);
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

// ---- derived-key (rotated dims only) K mirror ---------------------------------
// P19: a global layer's p-RoPE rotates only the first `pairs` NEOX pairs; on
// the unrotated dims the key equals the value row (the query carries k_norm
// there instead), so prefill attention reads just [0, pairs) + [half, half+
// pairs) of each K head.  Destination row layout per logical row:
// [n_kv][2 * pairs] — first `pairs` from dims [0, pairs), next `pairs` from
// [head_dim/2, head_dim/2 + pairs).  Same slot mapping as the full mirror.
__global__ void gemma4_kv_mirror_kder_kernel(const float* __restrict__ k_src, __half* __restrict__ k_dst,
                                             long long log_start, long long total, int ring_rows, int n_kv,
                                             int head_dim, int pairs) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int row_floats = n_kv * head_dim;
    const int d = static_cast<int>(i % row_floats);          // [n_kv][head_dim] source dim
    const int kvh = d / head_dim;
    const int dd = d % head_dim;
    const long long logical = log_start + i / row_floats;
    const long long slot = ring_rows > 0 ? logical % ring_rows : logical;
    const int half = head_dim >> 1;
    // Rotated dims only: [0, pairs) then [half, half + pairs).
    if (dd >= pairs && (dd < half || dd >= half + pairs)) return;
    const int dst_in = kvh * 2 * pairs + (dd < pairs ? dd : pairs + dd - half);
    // The source pool is already in physical-slot layout (store_kv wrote it):
    // read through the SAME slot offset the full mirror uses, not a sequential
    // index — log_start > 0 (later chunks / continued sessions) would otherwise
    // pull rows from the wrong place.
    const long long src = slot * static_cast<long long>(row_floats) + d;
    k_dst[slot * static_cast<long long>(n_kv) * 2 * pairs + dst_in] = __float2half(k_src[src]);
}

void gemma4_kv_mirror_kder(const float* k_src, void* k_dst, long long log_start, long long count, int ring_rows,
                           int n_kv, int head_dim, int pairs, void* stream) {
    if (count <= 0 || n_kv <= 0 || head_dim <= 0 || pairs <= 0) return;
    const long long total = count * static_cast<long long>(n_kv) * head_dim;
    constexpr int kThreads = 256;
    const unsigned blocks = static_cast<unsigned>((total + kThreads - 1) / kThreads);
    gemma4_kv_mirror_kder_kernel<<<blocks, kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        k_src, static_cast<__half*>(k_dst), log_start, total, ring_rows, n_kv, head_dim, pairs);
}

// ---- P29 fused QKV post-pass (WMMA prefill) -----------------------------------
// One launch replaces the split chain [head_norm_rope x3 + store_kv d2d x2 +
// kv_mirror (+ kv_mirror_kder)]: per-head RMSNorm+roPE in place on the q/k
// rows, the weightless norm on the v rows, and the k/v rows written into BOTH
// the FP32 pool slot and the binary16 mirror.  The arithmetic is copied
// verbatim from gemma4_head_norm_rope_kernel (same reduction tree, same
// sincosf) and the mirror uses the same __float2half as gemma4_kv_mirror_kernel,
// so every stored byte is bit-identical to the split chain; the fusion only
// removes launches and the pool re-read pass.  Slot mapping matches both
// incumbents: phys row = (p0 + chunk_token) % pool_rows.
// Row layout: [0, t*q_heads) q rows, next t*n_kv k rows, last t*n_kv v rows
// (v rows omitted when `vk` — global layers fold V≡K into the k block).  P30:
// scratch rows are strided views of one concatenated QKV GEMM output;
// `stride` is the per-token row length in floats (= head_dim for the legacy
// contiguous buffers, = the slab's n_out otherwise).
// One block per row; blockDim.x == head_dim in {256, 512}.
__global__ void __launch_bounds__(512) gemma4_qkv_post_store_kernel(float* __restrict__ q,
                                                                     float* __restrict__ k,
                                                                     float* __restrict__ v,
                                                                     const float* __restrict__ q_norm,
                                                                     const float* __restrict__ k_norm,
                                                                     const float eps, const int head_dim,
                                                                     const int n_kv, const int q_heads,
                                                                     const int t,
                                                                     const float* __restrict__ omega,
                                                                     const int32_t* __restrict__ pos,
                                                                     const float* __restrict__ post_w,
                                                                     const int pairs, float* __restrict__ kp_pool,
                                                                     float* __restrict__ vp_pool,
                                                                     __half* __restrict__ k16,
                                                                     __half* __restrict__ v16,
                                                                     const long long p0, const int pool_rows,
                                                                     const int kder, const long long qstride,
                                                                     const long long stride, const int vk,
                                                                     float* __restrict__ q_out) {
    __shared__ float red[16];
    const int d = threadIdx.x;
    const int r = blockIdx.x;
    const int half = head_dim >> 1;
    const int qrows = t * q_heads;

    // Row classification: which scratch row, its norm weight, and (for k/v)
    // the pool slot inputs.  `pw`/`pr` carry the P19 derived-key query fold.
    float* row;
    const float* w;
    const float* pw = nullptr;
    int pr = 0;
    bool store_k = false, store_v = false;
    long long tok = 0;
    int kvh = 0;
    // P30: q rows may land in a contiguous `q_out` (the WMMA prefill
    // attention reads q as [rows][heads*D]); k/v stay in place.
    float* dst;
    if (r < qrows) {
        const int qt = r / q_heads;  // P30: strided slab rows
        row = q + static_cast<size_t>(qt) * qstride + static_cast<size_t>(r - qt * q_heads) * head_dim;
        dst = q_out ? q_out + static_cast<size_t>(r) * head_dim : row;
        w = q_norm;
        pw = post_w;
        pr = pairs;
    } else {
        const int j = r - qrows;
        store_k = vk || j < t * n_kv;
        store_v = !store_k;
        tok = store_k ? j / n_kv : (j - t * n_kv) / n_kv;
        kvh = store_k ? j % n_kv : (j - t * n_kv) % n_kv;
        row = (store_k ? k : v) + static_cast<size_t>(tok) * stride + static_cast<size_t>(kvh) * head_dim;
        dst = row;
        w = store_k ? k_norm : nullptr;
    }

    // ---- RMSNorm (verbatim from gemma4_head_norm_rope_kernel) ----
    const float x0 = row[d];
    float ss = x0 * x0;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor(ss, o, 32);
    const int nw = head_dim >> 5;
    if ((d & 31) == 0) red[d >> 5] = ss;
    __syncthreads();
    if (d == 0) {
        float acc = 0.f;
        for (int i = 0; i < nw; ++i) acc += red[i];
        red[0] = acc;
    }
    __syncthreads();
    const float rs = rsqrtf(red[0] / static_cast<float>(head_dim) + eps);
    const float y = x0 * rs * (w ? w[d] : 1.f);
    // P30 v_from_k: the global-layer V row is the RAW k_proj output with the
    // weightless norm — same reduction tree as the standalone v-row path, so
    // `x0 * rs` reproduces its bytes exactly (the old path's `* 1.f` gain is
    // an exact identity).
    const float yv = x0 * rs;
    dst[d] = y;
    __syncthreads();

    // ---- rope on q/k rows; the register finals feed the stores below ----
    float lo = y, hi = y;  // final elements d and d+half when rope ran
    if (!store_v && d < half) {
        // Row-local token index: q rows start at block 0; k/v rows after the
        // q segment (r - qrows).  Using the global r here reads pos out of
        // bounds (HSA memory fault at ring-sized chunks).
        const int tok_row = store_k ? r - qrows : r;
        const int p = pos[tok_row / (store_k ? n_kv : q_heads)];
        float c = 1.f, sn = 0.f;
        sincosf(static_cast<float>(p) * omega[d], &sn, &c);
        const float a = dst[d], b = dst[d + half];
        // Same post-rope fold placement as the incumbent (see the race note in
        // gemma4_head_norm_rope_kernel): this thread owns both elements.
        lo = a * c - b * sn;
        hi = a * sn + b * c;
        if (pw && d >= pr) {
            lo *= pw[d];         // element d in [pairs, half)
            hi *= pw[d + half];  // element d+half: (d+half) % half == d
        }
        dst[d] = lo;
        dst[d + half] = hi;
    }

    // ---- pool + mirror stores (k/v rows only) ----
    if (store_k || store_v) {
        const long long slot = (p0 + tok) % static_cast<long long>(pool_rows);
        const int row_floats = n_kv * head_dim;
        const long long base = slot * static_cast<long long>(row_floats) + kvh * head_dim;
        if (store_v && !vk) {
            // Every thread owns its own element (norm-only path).
            vp_pool[base + d] = yv;
            v16[base + d] = __float2half(yv);
        } else if (d < half) {
            kp_pool[base + d] = lo;
            kp_pool[base + d + half] = hi;
            if (!kder) {
                k16[base + d] = __float2half(lo);
                k16[base + d + half] = __float2half(hi);
            } else if (d < pairs) {
                // Shrunk rotated-dims layout [slot][n_kv][2*pairs] (P19): the
                // FP32 pool stays full width — decode's MMQ path reads it.
                const long long kb = slot * static_cast<long long>(n_kv) * 2 * pairs + kvh * 2 * pairs;
                k16[kb + d] = __float2half(lo);
                k16[kb + pairs + d] = __float2half(hi);
            }
        }
        if (vk && store_k) {
            // P30 v_from_k: every thread owns element d of the raw-k row; the
            // weightless norm of it IS this global layer's V.
            vp_pool[base + d] = yv;
            v16[base + d] = __float2half(yv);
        }
    }
}

void gemma4_qkv_post_store(float* q, float* k, float* v, const float* q_norm, const float* k_norm, float eps,
                           int head_dim, int n_kv, int q_heads, int t, const float* omega, const int32_t* pos,
                           const float* post_w, int pairs, float* kp_pool, float* vp_pool, void* k16, void* v16,
                           long long p0, int pool_rows, int kder, long long qstride, long long stride, int vk,
                           float* q_out, void* stream) {
    if (t <= 0 || n_kv <= 0 || q_heads <= 0 || head_dim <= 0 || pool_rows <= 0) return;
    const long long rows = static_cast<long long>(t) * (q_heads + (vk ? n_kv : 2 * n_kv));
    gemma4_qkv_post_store_kernel<<<static_cast<unsigned>(rows), static_cast<unsigned>(head_dim), 0,
                                   (cudaStream_t)stream>>>(q, k, v, q_norm, k_norm, eps, head_dim, n_kv, q_heads, t,
                                                           omega, pos, post_w, pairs, kp_pool, vp_pool,
                                                           static_cast<__half*>(k16), static_cast<__half*>(v16), p0,
                                                           pool_rows, kder, qstride, stride, vk, q_out);
}

// ---- sampled-path head post-pass ----------------------------------------------
// One thread per logit.  The two multiplies stay separate IEEE f32 ops (no
// add, so no FMA contraction is possible) to mirror the host sequence exactly:
// `x *= 1/EMBD_SCALE` then `cap * tanhf(x * (1/cap))`.
__global__ void gemma4_softcap_rows_kernel(float* __restrict__ x, long long total, float cap, float inv_cap,
                                           float inv_embd) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const float scaled = x[i] * inv_embd;
    x[i] = cap > 0.0f ? cap * tanhf(scaled * inv_cap) : scaled;
}

void gemma4_softcap_rows(float* x, long long n, float cap, float inv_embd, void* stream) {
    if (n <= 0) return;
    constexpr int kThreads = 256;
    const unsigned blocks = static_cast<unsigned>((n + kThreads - 1) / kThreads);
    const float inv_cap = cap > 0.0f ? 1.0f / cap : 0.0f;
    gemma4_softcap_rows_kernel<<<blocks, kThreads, 0, static_cast<cudaStream_t>(stream)>>>(x, n, cap, inv_cap,
                                                                                            inv_embd);
}

// ============================================================================
// Unified inline-scale quantized KV kernels (shared include/talus_kv_codec.cuh)
// Supports kv_fmt in 0..6: fp16, int8, q4_0, k8v4, rht_k4v4, rht_k4v2, rht_k2v2
// for head_dim in {256 (NH=1), 512 (NH=2)}.
// ============================================================================
namespace {

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
#define G4_ATTN_GFX11 1
#else
#define G4_ATTN_GFX11 0
#endif

using g4_f16x16 = _Float16 __attribute__((ext_vector_type(16)));
using g4_f32x8  = float    __attribute__((ext_vector_type(8)));

template <int FMT>
__global__ void __launch_bounds__(64) gemma4_kv_store_fmt_kernel(
    const float* __restrict__ k, const float* __restrict__ v,
    uint8_t* __restrict__ k_pool, uint8_t* __restrict__ v_pool,
    int n_tok, int n_kv, int head_dim, int p0, int pool_rows) {
    constexpr int K_RK = talus::kv::inline_row_kind(FMT, false);
    constexpr int V_RK = talus::kv::inline_row_kind(FMT, true);
    constexpr int K_BLK_B = talus::kv::inline_row_bytes_256(FMT, false);
    constexpr int V_BLK_B = talus::kv::inline_row_bytes_256(FMT, true);

    const int nh = head_dim >> 8;  // 1 or 2
    const int tok = blockIdx.x;
    const int kh_ih = blockIdx.y;
    const int kvh = kh_ih / nh;
    const int ih = kh_ih - kvh * nh;
    if (tok >= n_tok || kvh >= n_kv) return;

    const int wv = threadIdx.x >> 5;  // 0 = K, 1 = V
    const int lane = threadIdx.x & 31;
    const int phys = (p0 + tok) % pool_rows;
    const size_t src_off = (static_cast<size_t>(tok) * n_kv + kvh) * head_dim + static_cast<size_t>(ih) * 256u;

    if (wv == 0) {
        const size_t dst_off =
            ((static_cast<size_t>(phys) * n_kv + kvh) * nh + ih) * static_cast<size_t>(K_BLK_B);
        talus::kv::store_row256_kind<K_RK>(k + src_off, k_pool + dst_off, lane, talus::kv::kRhtSeedQK);
    } else if (v != nullptr && v_pool != nullptr) {
        const size_t dst_off =
            ((static_cast<size_t>(phys) * n_kv + kvh) * nh + ih) * static_cast<size_t>(V_BLK_B);
        talus::kv::store_row256_kind<V_RK>(v + src_off, v_pool + dst_off, lane, talus::kv::kRhtSeedVO);
    }
}

template <int FMT, int G, int NH>
__global__ void gemma4_decode_fmt_kernel(
    const float* __restrict__ q, const uint8_t* __restrict__ k_pool, const uint8_t* __restrict__ v_pool,
    float* __restrict__ out, const int32_t* __restrict__ pos_dev,
    int n_head, int n_kv, int head_dim, int rows, int window, int filled, float scale) {
    constexpr int K_RK = talus::kv::inline_row_kind(FMT, false);
    constexpr int V_RK = talus::kv::inline_row_kind(FMT, true);
    constexpr size_t K_BLK_B = static_cast<size_t>(talus::kv::inline_row_bytes_256(FMT, false));
    constexpr size_t V_BLK_B = static_cast<size_t>(talus::kv::inline_row_bytes_256(FMT, true));

    const int lane = threadIdx.x & 31;
    const int b = blockIdx.x, kvh = blockIdx.y;
    const int h = kvh * G + static_cast<int>(blockIdx.z) * (static_cast<int>(blockDim.x) >> 5) +
                  static_cast<int>(threadIdx.x >> 5);
    if (h >= (kvh + 1) * G) return;

    const bool full_alias = (v_pool == nullptr);
    const uint8_t* const vp = full_alias ? k_pool : v_pool;
    const int hi = (full_alias || window <= 0) ? (rows - 1) : (window - 1);

    float qv[NH][8];
    const float* qrow = q + (static_cast<size_t>(b) * n_head + h) * head_dim;
#pragma unroll
    for (int ih = 0; ih < NH; ++ih) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int d0 = ih * 256 + 64 * i + 2 * lane;
            qv[ih][2 * i + 0] = qrow[d0 + 0] * scale;
            qv[ih][2 * i + 1] = qrow[d0 + 1] * scale;
        }
        if constexpr (K_RK == talus::kv::kRkQ4) {
            talus::kv::fwht256_attn(qv[ih], lane);
        } else if constexpr (K_RK == talus::kv::kRkLm4 || K_RK == talus::kv::kRkLm2) {
            talus::kv::rht256_attn_fwd(qv[ih], lane, talus::kv::kRhtSeedQK);
        }
    }

    const int pos = pos_dev[b];
    const int D = filled - 1 - pos;
    const int hiX = min(min(D + hi, filled - 1), rows - 1);
    const int cnt = hiX >= D ? (hiX - D + 1) : 0;
    const int rA = cnt > 0 ? ((filled - 1 - hiX) % rows) : 0;
    const int end1 = cnt > 0 ? min(rows, rA + cnt) : 0;
    const int end2 = (rA + cnt > rows) ? (rA + cnt - rows) : 0;

    float m = -FLT_MAX, l = 0.f;
    float acc[NH][8];
#pragma unroll
    for (int ih = 0; ih < NH; ++ih)
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[ih][i] = 0.f;

    auto scan_seg = [&](int pa, int pb) {
        for (int r = pa; r < pb; ++r) {
            const int X = (filled - 1 - r + rows) % rows;
            if (X < D || X - D > hi) continue;
            float dot = 0.f;
            const size_t k_base = (static_cast<size_t>(r) * n_kv + kvh) * NH * K_BLK_B;
#pragma unroll
            for (int ih = 0; ih < NH; ++ih) {
                const uint8_t* kr = k_pool + k_base + ih * K_BLK_B;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float k0, k1;
                    talus::kv::load_row256_pair<K_RK>(kr, i, lane, k0, k1);
                    dot = fmaf(qv[ih][2 * i + 0], k0, fmaf(qv[ih][2 * i + 1], k1, dot));
                }
            }
            dot = warp_sum(dot);
            const float mx = fmaxf(m, dot);
            const float eo = (m == -FLT_MAX) ? 0.f : __expf(m - mx);
            const float p = __expf(dot - mx);
            l = l * eo + p;
            m = mx;

            const size_t v_base = (static_cast<size_t>(r) * n_kv + kvh) * NH * V_BLK_B;
#pragma unroll
            for (int ih = 0; ih < NH; ++ih) {
                const uint8_t* vr = vp + v_base + ih * V_BLK_B;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float v0, v1;
                    talus::kv::load_row256_pair<V_RK>(vr, i, lane, v0, v1);
                    acc[ih][2 * i + 0] = fmaf(p, v0, acc[ih][2 * i + 0] * eo);
                    acc[ih][2 * i + 1] = fmaf(p, v1, acc[ih][2 * i + 1] * eo);
                }
            }
        }
    };
    if (end2 > 0) {
        scan_seg(0, end2);
        scan_seg(rA, end1);
    } else {
        scan_seg(rA, end1);
    }

    float* orow = out + (static_cast<size_t>(b) * n_head + h) * head_dim;
    const float inv = (l > 0.f) ? (1.f / l) : 0.f;
#pragma unroll
    for (int ih = 0; ih < NH; ++ih) {
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[ih][i] *= inv;
        if constexpr (V_RK == talus::kv::kRkQ4) {
            talus::kv::fwht256_attn(acc[ih], lane);
        } else if constexpr (V_RK == talus::kv::kRkLm4 || V_RK == talus::kv::kRkLm2) {
            talus::kv::rht256_attn_inv(acc[ih], lane, talus::kv::kRhtSeedVO);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int d0 = ih * 256 + 64 * i + 2 * lane;
            orow[d0 + 0] = acc[ih][2 * i + 0];
            orow[d0 + 1] = acc[ih][2 * i + 1];
        }
    }
}

template <int FMT, int G, int NH>
__global__ void gemma4_decode_split_fmt_kernel(
    const float* __restrict__ q, const uint8_t* __restrict__ k_pool, const uint8_t* __restrict__ v_pool,
    float* __restrict__ partial, const int32_t* __restrict__ pos_dev,
    int n_head, int n_kv, int head_dim, int rows, int window, int filled,
    int lim, int chunk, int n_sub, int n_split, float scale) {
    constexpr int K_RK = talus::kv::inline_row_kind(FMT, false);
    constexpr int V_RK = talus::kv::inline_row_kind(FMT, true);
    constexpr size_t K_BLK_B = static_cast<size_t>(talus::kv::inline_row_bytes_256(FMT, false));
    constexpr size_t V_BLK_B = static_cast<size_t>(talus::kv::inline_row_bytes_256(FMT, true));

    const int lane = threadIdx.x & 31;
    const int b = blockIdx.x, kvh = blockIdx.y;
    const int sub = static_cast<int>(blockIdx.z) % n_sub;
    const int sp = static_cast<int>(blockIdx.z) / n_sub;
    const int h = kvh * G + sub * (static_cast<int>(blockDim.x) >> 5) + static_cast<int>(threadIdx.x >> 5);
    if (h >= (kvh + 1) * G) return;

    const bool full_alias = (v_pool == nullptr);
    const uint8_t* const vp = full_alias ? k_pool : v_pool;
    const int hi = (full_alias || window <= 0) ? (rows - 1) : (window - 1);

    const int pos = pos_dev[b];
    const int D = filled - 1 - pos;
    const int hiX = min(min(D + hi, filled - 1), rows - 1);
    const int cnt = hiX >= D ? (hiX - D + 1) : 0;
    const int rA = cnt > 0 ? ((filled - 1 - hiX) % rows) : 0;
    const int k_beg = sp * chunk;
    const int k_end = min(min(k_beg + chunk, lim), cnt);

    const int stride = head_dim + 2;
    float* dst = partial + ((static_cast<size_t>(b) * n_head + h) * n_split + sp) * stride;
    if (k_beg >= k_end) {
        if (lane == 0) {
            dst[0] = -FLT_MAX;
            dst[1] = 0.f;
        }
        return;
    }

    float qv[NH][8];
    const float* qrow = q + (static_cast<size_t>(b) * n_head + h) * head_dim;
#pragma unroll
    for (int ih = 0; ih < NH; ++ih) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int d0 = ih * 256 + 64 * i + 2 * lane;
            qv[ih][2 * i + 0] = qrow[d0 + 0] * scale;
            qv[ih][2 * i + 1] = qrow[d0 + 1] * scale;
        }
        if constexpr (K_RK == talus::kv::kRkQ4) {
            talus::kv::fwht256_attn(qv[ih], lane);
        } else if constexpr (K_RK == talus::kv::kRkLm4 || K_RK == talus::kv::kRkLm2) {
            talus::kv::rht256_attn_fwd(qv[ih], lane, talus::kv::kRhtSeedQK);
        }
    }

    float m = -FLT_MAX, l = 0.f;
    float acc[NH][8];
#pragma unroll
    for (int ih = 0; ih < NH; ++ih)
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[ih][i] = 0.f;

    for (int k = k_beg; k < k_end; ++k) {
        const int r = (rA + k) % rows;
        const int X = (filled - 1 - r + rows) % rows;
        if (X < D || X - D > hi) continue;

        float dot = 0.f;
        const size_t k_base = (static_cast<size_t>(r) * n_kv + kvh) * NH * K_BLK_B;
#pragma unroll
        for (int ih = 0; ih < NH; ++ih) {
            const uint8_t* kr = k_pool + k_base + ih * K_BLK_B;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float k0, k1;
                talus::kv::load_row256_pair<K_RK>(kr, i, lane, k0, k1);
                dot = fmaf(qv[ih][2 * i + 0], k0, fmaf(qv[ih][2 * i + 1], k1, dot));
            }
        }
        dot = warp_sum(dot);
        const float mx = fmaxf(m, dot);
        const float eo = (m == -FLT_MAX) ? 0.f : __expf(m - mx);
        const float p = __expf(dot - mx);
        l = l * eo + p;
        m = mx;

        const size_t v_base = (static_cast<size_t>(r) * n_kv + kvh) * NH * V_BLK_B;
#pragma unroll
        for (int ih = 0; ih < NH; ++ih) {
            const uint8_t* vr = vp + v_base + ih * V_BLK_B;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float v0, v1;
                talus::kv::load_row256_pair<V_RK>(vr, i, lane, v0, v1);
                acc[ih][2 * i + 0] = fmaf(p, v0, acc[ih][2 * i + 0] * eo);
                acc[ih][2 * i + 1] = fmaf(p, v1, acc[ih][2 * i + 1] * eo);
            }
        }
    }

    if (lane == 0) {
        dst[0] = m;
        dst[1] = l;
    }
#pragma unroll
    for (int ih = 0; ih < NH; ++ih) {
        // Linear combine in gemma4_decode_combine_kernel commutes with orthogonal FWHT/RHT!
        if constexpr (V_RK == talus::kv::kRkQ4) {
            talus::kv::fwht256_attn(acc[ih], lane);
        } else if constexpr (V_RK == talus::kv::kRkLm4 || V_RK == talus::kv::kRkLm2) {
            talus::kv::rht256_attn_inv(acc[ih], lane, talus::kv::kRhtSeedVO);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int d0 = ih * 256 + 64 * i + 2 * lane;
            dst[2 + d0 + 0] = acc[ih][2 * i + 0];
            dst[2 + d0 + 1] = acc[ih][2 * i + 1];
        }
    }
}

// Fast gfx11 WMMA 16x16x16 tiled FlashAttention prefill for inline-scale quantized KV.
// 16 Q rows = (16 / G) tokens x G query heads sharing 1 KV head (G in {2, 8}, NH in {1, 2}).
template <int FMT, int G, int NH>
__global__ void __launch_bounds__(128) gemma4_prefill_fmt_wmma_kernel(
    const float* __restrict__ q, const uint8_t* __restrict__ k_pool, const uint8_t* __restrict__ v_pool,
    float* __restrict__ out, int n_tok, int n_head, int n_kv, int head_dim,
    int rows, int window, int filled, int age0, float scale) {
#if G4_ATTN_GFX11
    constexpr int T_BLK = 16 / G;  // G=8 -> 2 toks, G=2 -> 8 toks
    constexpr int BK = 32;
    constexpr int HS = 264;
    constexpr int K_RK = talus::kv::inline_row_kind(FMT, false);
    constexpr int V_RK = talus::kv::inline_row_kind(FMT, true);
    constexpr bool K_ROT = (K_RK == talus::kv::kRkQ4 || K_RK == talus::kv::kRkLm4 || K_RK == talus::kv::kRkLm2);
    constexpr bool V_ROT = (V_RK == talus::kv::kRkQ4 || V_RK == talus::kv::kRkLm4 || V_RK == talus::kv::kRkLm2);
    constexpr size_t K_BLK_B = static_cast<size_t>(talus::kv::inline_row_bytes_256(FMT, false));
    constexpr size_t V_BLK_B = static_cast<size_t>(talus::kv::inline_row_bytes_256(FMT, true));

    const int tile = blockIdx.x;
    const int kvh = blockIdx.y;
    const int t0 = tile * T_BLK;
    if (t0 >= n_tok || kvh >= n_kv) return;

    __shared__ __attribute__((aligned(16))) _Float16 s_q[NH][16][HS];
    __shared__ __attribute__((aligned(16))) _Float16 s_kv[BK][HS];
    __shared__ float s_part[2][16][BK];
    __shared__ __attribute__((aligned(16))) _Float16 s_p[16][BK];
    __shared__ int32_t s_pos[BK];
    __shared__ int32_t s_qpos[16];
    __shared__ float s_m[16];
    __shared__ float s_l[16];
    __shared__ float s_rescale[16];

    const int tid = threadIdx.x;
    const int wv = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const uint8_t* const vp = (v_pool == nullptr) ? k_pool : v_pool;

    if (tid < 16) {
        const int b = t0 + (tid / G);
        s_qpos[tid] = (b < n_tok) ? (age0 + b) : -1;
        s_m[tid] = -FLT_MAX;
        s_l[tid] = 0.f;
        s_rescale[tid] = 1.f;
    }

    // 1. Load 16 Q rows into s_q[NH][16][264] FP16 (rotating per 256-dim half if K is rotated).
    for (int qr = wv; qr < 16; qr += 4) {
        const int b = t0 + (qr / G);
        const int h = kvh * G + (qr % G);
        const bool valid = (b < n_tok);
        const float* qrow = valid ? (q + (static_cast<size_t>(b) * n_head + h) * head_dim) : nullptr;
#pragma unroll
        for (int ih = 0; ih < NH; ++ih) {
            float qreg[8];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int d0 = ih * 256 + 64 * i + 2 * lane;
                qreg[2 * i + 0] = valid ? (qrow[d0 + 0] * scale) : 0.f;
                qreg[2 * i + 1] = valid ? (qrow[d0 + 1] * scale) : 0.f;
            }
            if constexpr (K_ROT) {
                if constexpr (K_RK == talus::kv::kRkQ4) {
                    talus::kv::fwht256_attn(qreg, lane);
                } else {
                    talus::kv::rht256_attn_fwd(qreg, lane, talus::kv::kRhtSeedQK);
                }
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int d0 = 64 * i + 2 * lane;
                s_q[ih][qr][d0 + 0] = static_cast<_Float16>(talus::kv::sat_f16_range(qreg[2 * i + 0]));
                s_q[ih][qr][d0 + 1] = static_cast<_Float16>(talus::kv::sat_f16_range(qreg[2 * i + 1]));
            }
        }
    }
    __syncthreads();

    const int qpos_min = age0 + t0;
    const int qpos_max = age0 + min(t0 + T_BLK - 1, n_tok - 1);
    const int oldest_in_pool = max(0, filled - rows);
    const int k_start = max(oldest_in_pool, (window > 0) ? max(0, qpos_min - window + 1) : 0);

    g4_f32x8 o_acc[NH][4];
#pragma unroll
    for (int ih = 0; ih < NH; ++ih)
#pragma unroll
        for (int m = 0; m < 4; ++m) o_acc[ih][m] = {0, 0, 0, 0, 0, 0, 0, 0};

    const int k_blk = (wv >> 1) * 16;
    const int d_half = wv & 1;
    const int d_beg = d_half * 128;
    const int d_base = wv * 64;

    for (int kp0 = k_start; kp0 <= qpos_max; kp0 += BK) {
        if (tid < BK) {
            const int kp = kp0 + tid;
            s_pos[tid] = (kp <= qpos_max) ? kp : -1;
        }
        __syncthreads();

        // 2. Q[16, 256*NH] @ K[32, 256*NH]^T via FP16 WMMA, one 256-dim half at a time.
#pragma unroll
        for (int ih = 0; ih < NH; ++ih) {
            for (int j = wv; j < BK; j += 4) {
                const int kp = s_pos[j];
                if (kp < 0) {
                    *reinterpret_cast<uint4*>(&s_kv[j][lane * 8]) = make_uint4(0, 0, 0, 0);
                    continue;
                }
                const int phys = kp % rows;
                const uint8_t* kr =
                    k_pool + ((static_cast<size_t>(phys) * n_kv + kvh) * NH + ih) * K_BLK_B;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float k0, k1;
                    talus::kv::load_row256_pair<K_RK>(kr, i, lane, k0, k1);
                    s_kv[j][64 * i + 2 * lane + 0] = static_cast<_Float16>(talus::kv::sat_f16_range(k0));
                    s_kv[j][64 * i + 2 * lane + 1] = static_cast<_Float16>(talus::kv::sat_f16_range(k1));
                }
            }
            __syncthreads();

            g4_f32x8 sc = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int d = 0; d < 128; d += 16) {
                const g4_f16x16 A = *reinterpret_cast<const g4_f16x16*>(&s_q[ih][l16][d_beg + d]);
                const g4_f16x16 B = *reinterpret_cast<const g4_f16x16*>(&s_kv[k_blk + l16][d_beg + d]);
                sc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A, B, sc);
            }
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                if (ih == 0) s_part[d_half][2 * kk + hi][k_blk + l16] = sc[kk];
                else         s_part[d_half][2 * kk + hi][k_blk + l16] += sc[kk];
            }
            __syncthreads();
        }

        // 3. Online softmax over [16 Q rows][32 keys] with causal + SWA mask.
        const int kp = s_pos[lane];
#pragma unroll
        for (int hr = 0; hr < 4; ++hr) {
            const int qr = wv * 4 + hr;
            const int qp = s_qpos[qr];
            const bool valid =
                (qp >= 0 && kp >= 0 && kp <= qp && (window <= 0 || (qp - kp) < window));
            const float score = valid ? (s_part[0][qr][lane] + s_part[1][qr][lane]) : -FLT_MAX;
            const float m_tile = warp_max(score);
            const float m_old = s_m[qr];
            const float m_new = fmaxf(m_old, m_tile);
            const float exp_old = (m_old == -FLT_MAX || m_new == -FLT_MAX) ? 0.f : __expf(m_old - m_new);
            const float p = (valid && m_new > -FLT_MAX) ? __expf(score - m_new) : 0.f;
            const float l_tile = warp_sum(p);
            s_p[qr][lane] = static_cast<_Float16>(p);
            if (lane == 0) {
                s_m[qr] = m_new;
                s_l[qr] = s_l[qr] * exp_old + l_tile;
                s_rescale[qr] = exp_old;
            }
        }
        __syncthreads();

        float resc[8];
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) resc[kk] = s_rescale[2 * kk + hi];
#pragma unroll
        for (int ih = 0; ih < NH; ++ih)
#pragma unroll
            for (int m = 0; m < 4; ++m)
#pragma unroll
                for (int kk = 0; kk < 8; ++kk) o_acc[ih][m][kk] *= resc[kk];

        // 4. O += P[16, 32] @ V[32, 256*NH] via FP16 WMMA, one 256-dim half at a time.
#pragma unroll
        for (int ih = 0; ih < NH; ++ih) {
            for (int j = wv; j < BK; j += 4) {
                const int kpv = s_pos[j];
                if (kpv < 0) {
                    *reinterpret_cast<uint4*>(&s_kv[j][lane * 8]) = make_uint4(0, 0, 0, 0);
                    continue;
                }
                const int phys = kpv % rows;
                const uint8_t* vr =
                    vp + ((static_cast<size_t>(phys) * n_kv + kvh) * NH + ih) * V_BLK_B;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float v0, v1;
                    talus::kv::load_row256_pair<V_RK>(vr, i, lane, v0, v1);
                    s_kv[j][64 * i + 2 * lane + 0] = static_cast<_Float16>(talus::kv::sat_f16_range(v0));
                    s_kv[j][64 * i + 2 * lane + 1] = static_cast<_Float16>(talus::kv::sat_f16_range(v1));
                }
            }
            __syncthreads();

#pragma unroll
            for (int jb = 0; jb < 2; ++jb) {
                const g4_f16x16 A = *reinterpret_cast<const g4_f16x16*>(&s_p[l16][jb * 16]);
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    const int d_col = d_base + m * 16 + l16;
                    g4_f16x16 B;
#pragma unroll
                    for (int jj = 0; jj < 16; ++jj) B[jj] = s_kv[jb * 16 + jj][d_col];
                    o_acc[ih][m] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(A, B, o_acc[ih][m]);
                }
            }
            __syncthreads();
        }
    }

    // 5. Normalize + optional FWHT/RHT^-1 (reusing s_kv as float s_o[16][256]) + store!
    float inv_l[8];
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
        const float l = s_l[2 * kk + hi];
        inv_l[kk] = (l > 0.f) ? (1.f / l) : 0.f;
    }
    if constexpr (V_ROT) {
        float* s_o = reinterpret_cast<float*>(&s_kv[0][0]);
#pragma unroll
        for (int ih = 0; ih < NH; ++ih) {
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const int d_col = d_base + m * 16 + l16;
#pragma unroll
                for (int kk = 0; kk < 8; ++kk) {
                    s_o[(2 * kk + hi) * 256 + d_col] = o_acc[ih][m][kk] * inv_l[kk];
                }
            }
            __syncthreads();
            for (int qr = wv; qr < 16; qr += 4) {
                const int b = t0 + (qr / G);
                if (b >= n_tok) continue;
                const int h = kvh * G + (qr % G);
                float oreg[8];
                const float* src_h = s_o + qr * 256;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int d0 = 64 * i + 2 * lane;
                    oreg[2 * i + 0] = src_h[d0 + 0];
                    oreg[2 * i + 1] = src_h[d0 + 1];
                }
                if constexpr (V_RK == talus::kv::kRkQ4) {
                    talus::kv::fwht256_attn(oreg, lane);
                } else {
                    talus::kv::rht256_attn_inv(oreg, lane, talus::kv::kRhtSeedVO);
                }
                float* dst_h = out + (static_cast<size_t>(b) * n_head + h) * head_dim + ih * 256;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int d0 = 64 * i + 2 * lane;
                    dst_h[d0 + 0] = oreg[2 * i + 0];
                    dst_h[d0 + 1] = oreg[2 * i + 1];
                }
            }
            __syncthreads();
        }
    } else {
#pragma unroll
        for (int ih = 0; ih < NH; ++ih) {
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const int d_col = d_base + m * 16 + l16;
#pragma unroll
                for (int kk = 0; kk < 8; ++kk) {
                    const int qr = 2 * kk + hi;
                    const int b = t0 + (qr / G);
                    if (b < n_tok) {
                        const int h = kvh * G + (qr % G);
                        out[(static_cast<size_t>(b) * n_head + h) * head_dim + ih * 256 + d_col] =
                            o_acc[ih][m][kk] * inv_l[kk];
                    }
                }
            }
        }
    }
#else
    (void)q; (void)k_pool; (void)v_pool; (void)out; (void)n_tok; (void)n_head; (void)n_kv;
    (void)head_dim; (void)rows; (void)window; (void)filled; (void)age0; (void)scale;
#endif
}

template <int FMT, int G, int NH>
__global__ void gemma4_prefill_fmt_wave_kernel(
    const float* __restrict__ q, const uint8_t* __restrict__ k_pool, const uint8_t* __restrict__ v_pool,
    float* __restrict__ out, const float* __restrict__ mask,
    int n_tok, int n_head, int n_kv, int head_dim, int rows, int window, int filled, int age0, float scale) {
    constexpr int K_RK = talus::kv::inline_row_kind(FMT, false);
    constexpr int V_RK = talus::kv::inline_row_kind(FMT, true);
    constexpr size_t K_BLK_B = static_cast<size_t>(talus::kv::inline_row_bytes_256(FMT, false));
    constexpr size_t V_BLK_B = static_cast<size_t>(talus::kv::inline_row_bytes_256(FMT, true));

    const int lane = threadIdx.x & 31;
    const int b = blockIdx.x;
    const int h = blockIdx.y;
    if (b >= n_tok || h >= n_head) return;
    const int kvh = h / G;
    const uint8_t* const vp = (v_pool == nullptr) ? k_pool : v_pool;
    const int qpos = age0 + b;
    const int D = filled - 1 - qpos;
    const int lim = filled < rows ? filled : rows;

    float qv[NH][8];
    const float* qrow = q + (static_cast<size_t>(b) * n_head + h) * head_dim;
#pragma unroll
    for (int ih = 0; ih < NH; ++ih) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int d0 = ih * 256 + 64 * i + 2 * lane;
            qv[ih][2 * i + 0] = qrow[d0 + 0] * scale;
            qv[ih][2 * i + 1] = qrow[d0 + 1] * scale;
        }
        if constexpr (K_RK == talus::kv::kRkQ4) {
            talus::kv::fwht256_attn(qv[ih], lane);
        } else if constexpr (K_RK == talus::kv::kRkLm4 || K_RK == talus::kv::kRkLm2) {
            talus::kv::rht256_attn_fwd(qv[ih], lane, talus::kv::kRhtSeedQK);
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
        if (window > 0 && X - D > window - 1) continue;
        float dot = 0.f;
        const size_t k_base = (static_cast<size_t>(r) * n_kv + kvh) * NH * K_BLK_B;
#pragma unroll
        for (int ih = 0; ih < NH; ++ih) {
            const uint8_t* kr = k_pool + k_base + ih * K_BLK_B;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float k0, k1;
                talus::kv::load_row256_pair<K_RK>(kr, i, lane, k0, k1);
                dot = fmaf(qv[ih][2 * i + 0], k0, fmaf(qv[ih][2 * i + 1], k1, dot));
            }
        }
        dot = warp_sum(dot);
        if (mask) dot += mask[static_cast<size_t>(b) * n_tok + r];
        const float mx = fmaxf(m, dot);
        const float eo = (m == -FLT_MAX) ? 0.f : __expf(m - mx);
        const float p = __expf(dot - mx);
        l = l * eo + p;
        m = mx;
        const size_t v_base = (static_cast<size_t>(r) * n_kv + kvh) * NH * V_BLK_B;
#pragma unroll
        for (int ih = 0; ih < NH; ++ih) {
            const uint8_t* vr = vp + v_base + ih * V_BLK_B;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float v0, v1;
                talus::kv::load_row256_pair<V_RK>(vr, i, lane, v0, v1);
                acc[ih][2 * i + 0] = fmaf(p, v0, acc[ih][2 * i + 0] * eo);
                acc[ih][2 * i + 1] = fmaf(p, v1, acc[ih][2 * i + 1] * eo);
            }
        }
    }

    float* orow = out + (static_cast<size_t>(b) * n_head + h) * head_dim;
    const float inv = (l > 0.f) ? (1.f / l) : 0.f;
#pragma unroll
    for (int ih = 0; ih < NH; ++ih) {
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[ih][i] *= inv;
        if constexpr (V_RK == talus::kv::kRkQ4) {
            talus::kv::fwht256_attn(acc[ih], lane);
        } else if constexpr (V_RK == talus::kv::kRkLm4 || V_RK == talus::kv::kRkLm2) {
            talus::kv::rht256_attn_inv(acc[ih], lane, talus::kv::kRhtSeedVO);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int d0 = ih * 256 + 64 * i + 2 * lane;
            orow[d0 + 0] = acc[ih][2 * i + 0];
            orow[d0 + 1] = acc[ih][2 * i + 1];
        }
    }
}

#define G4_DISPATCH_FMT(FMT_VAR, LAUNCH)                                             \
    switch (FMT_VAR) {                                                               \
        case TKV_INLINE_INT8:     LAUNCH(TKV_INLINE_INT8);     break;                \
        case TKV_INLINE_Q4_0:     LAUNCH(TKV_INLINE_Q4_0);     break;                \
        case TKV_INLINE_K8V4:     LAUNCH(TKV_INLINE_K8V4);     break;                \
        case TKV_INLINE_RHT_K4V4: LAUNCH(TKV_INLINE_RHT_K4V4); break;                \
        case TKV_INLINE_RHT_K4V2: LAUNCH(TKV_INLINE_RHT_K4V2); break;                \
        case TKV_INLINE_RHT_K2V2: LAUNCH(TKV_INLINE_RHT_K2V2); break;                \
        default:                  LAUNCH(TKV_INLINE_F16);      break;                \
    }

template <int FMT>
void launch_gemma4_decode_fmt(const float* q, const uint8_t* kp, const uint8_t* vp, float* out, float* scratch,
                              int n_tok, int n_head, int n_kv, int head_dim, int rows, int window, int filled,
                              float scale, const int32_t* pos_dev, cudaStream_t s) {
    const int G = n_head / n_kv;
    const int n_sub = G >= 16 ? 1 : G;
    const int threads = 32 * ((G + n_sub - 1) / n_sub);
    static const int split_min = [] {
        const char* e = std::getenv("TALUS_GEMMA4_ATTN_SPLIT");
        return e ? std::atoi(e) : 256;
    }();
    int lim = filled < rows ? filled : rows;
    if (window > 0 && lim > window) lim = window;
    if (split_min > 0 && scratch != nullptr && lim >= split_min) {
        constexpr int kChunk = 128;
        const size_t per_split = static_cast<size_t>(n_tok) * n_head * (head_dim + 2) * sizeof(float);
        const int max_split = static_cast<int>((3u << 20) / (per_split == 0 ? 1 : per_split));
        int n_split = (lim + kChunk - 1) / kChunk;
        if (n_split > max_split) n_split = max_split < 2 ? 1 : max_split;
        if (n_split > 1) {
            const int chunk = (lim + n_split - 1) / n_split;
            const dim3 sgrid(static_cast<unsigned>(n_tok), static_cast<unsigned>(n_kv),
                             static_cast<unsigned>(n_sub * n_split));
#define G4_SPL(GV, NHV) \
    gemma4_decode_split_fmt_kernel<FMT, GV, NHV><<<sgrid, threads, 0, s>>>( \
        q, kp, vp, scratch, pos_dev, n_head, n_kv, head_dim, rows, window, filled, lim, chunk, n_sub, n_split, scale)
            if (G == 2) {
                if (head_dim > 256) G4_SPL(2, 2); else G4_SPL(2, 1);
            } else if (G == 8) {
                if (head_dim > 256) G4_SPL(8, 2); else G4_SPL(8, 1);
            } else {
                if (head_dim > 256) G4_SPL(16, 2); else G4_SPL(16, 1);
            }
#undef G4_SPL
            const dim3 cgrid(static_cast<unsigned>(n_tok * n_head));
            if (head_dim > 256)
                gemma4_decode_combine_kernel<2><<<cgrid, 32, 0, s>>>(scratch, out, n_head, head_dim, n_split);
            else
                gemma4_decode_combine_kernel<1><<<cgrid, 32, 0, s>>>(scratch, out, n_head, head_dim, n_split);
            return;
        }
    }
    const dim3 grid(static_cast<unsigned>(n_tok), static_cast<unsigned>(n_kv), static_cast<unsigned>(n_sub));
#define G4_DEC(GV, NHV) \
    gemma4_decode_fmt_kernel<FMT, GV, NHV><<<grid, threads, 0, s>>>( \
        q, kp, vp, out, pos_dev, n_head, n_kv, head_dim, rows, window, filled, scale)
    if (G == 2) {
        if (head_dim > 256) G4_DEC(2, 2); else G4_DEC(2, 1);
    } else if (G == 8) {
        if (head_dim > 256) G4_DEC(8, 2); else G4_DEC(8, 1);
    } else {
        if (head_dim > 256) G4_DEC(16, 2); else G4_DEC(16, 1);
    }
#undef G4_DEC
}

template <int FMT>
void launch_gemma4_prefill_fmt(const float* q, const uint8_t* kp, const uint8_t* vp, float* out,
                               int n_tok, int n_head, int n_kv, int head_dim, int rows, int window,
                               int filled, int age0, float scale, const float* mask, cudaStream_t s) {
    const int G = n_head / n_kv;
#if defined(STRATA_WMMA_GFX11) && STRATA_WMMA_GFX11
    if (mask == nullptr && (G == 2 || G == 8) && (head_dim == 256 || head_dim == 512) && n_tok >= 2) {
        if (G == 8 && head_dim == 512) {
            dim3 grid(static_cast<unsigned>((n_tok + 1) / 2), static_cast<unsigned>(n_kv));
            gemma4_prefill_fmt_wmma_kernel<FMT, 8, 2><<<grid, 128, 0, s>>>(
                q, kp, vp, out, n_tok, n_head, n_kv, head_dim, rows, window, filled, age0, scale);
            return;
        }
        if (G == 2 && head_dim == 256) {
            dim3 grid(static_cast<unsigned>((n_tok + 7) / 8), static_cast<unsigned>(n_kv));
            gemma4_prefill_fmt_wmma_kernel<FMT, 2, 1><<<grid, 128, 0, s>>>(
                q, kp, vp, out, n_tok, n_head, n_kv, head_dim, rows, window, filled, age0, scale);
            return;
        }
    }
#endif
    const dim3 wgrid(static_cast<unsigned>(n_tok), static_cast<unsigned>(n_head));
#define G4_PFW(GV, NHV) \
    gemma4_prefill_fmt_wave_kernel<FMT, GV, NHV><<<wgrid, 32, 0, s>>>( \
        q, kp, vp, out, mask, n_tok, n_head, n_kv, head_dim, rows, window, filled, age0, scale)
    if (G == 2) {
        if (head_dim > 256) G4_PFW(2, 2); else G4_PFW(2, 1);
    } else if (G == 8) {
        if (head_dim > 256) G4_PFW(8, 2); else G4_PFW(8, 1);
    } else {
        if (head_dim > 256) G4_PFW(16, 2); else G4_PFW(16, 1);
    }
#undef G4_PFW
}

}  // namespace

void gemma4_kv_store_fmt(const float* k, const float* v, void* k_pool, void* v_pool, int n_tok, int n_kv,
                         int head_dim, int p0, int pool_rows, int kv_fmt, void* stream) {
    if (n_tok <= 0 || n_kv <= 0 || pool_rows <= 0) return;
    const int nh = head_dim >> 8;
    const dim3 grid(static_cast<unsigned>(n_tok), static_cast<unsigned>(n_kv * nh));
    const auto s = static_cast<cudaStream_t>(stream);
    auto* kp = static_cast<uint8_t*>(k_pool);
    auto* vp = static_cast<uint8_t*>(v_pool);
#define G4_ST(F) gemma4_kv_store_fmt_kernel<F><<<grid, 64, 0, s>>>(k, v, kp, vp, n_tok, n_kv, head_dim, p0, pool_rows)
    G4_DISPATCH_FMT(kv_fmt, G4_ST);
#undef G4_ST
}

void gemma4_attn_decode_fmt(const float* q, const void* k_pool, const void* v_pool, float* out, float* scratch,
                            int n_tok, int n_head, int n_kv, int head_dim, int pool_rows, int window, int filled,
                            float scale, const int32_t* pos_dev, int kv_fmt, void* stream) {
    if (n_tok <= 0) return;
    const auto* kp = static_cast<const uint8_t*>(k_pool);
    const auto* vp = static_cast<const uint8_t*>(v_pool);
    const auto s = static_cast<cudaStream_t>(stream);
#define G4_LD(F) launch_gemma4_decode_fmt<F>(q, kp, vp, out, scratch, n_tok, n_head, n_kv, head_dim, pool_rows, window, filled, scale, pos_dev, s)
    G4_DISPATCH_FMT(kv_fmt, G4_LD);
#undef G4_LD
}

void gemma4_attn_prefill_fmt(const float* q, const void* k_pool, const void* v_pool, float* out, int n_tok,
                             int n_head, int n_kv, int head_dim, int p0, int window, int filled, int pool_rows,
                             float scale, const float* mask, int kv_fmt, void* stream) {
    (void)p0;
    if (n_tok <= 0) return;
    const auto* kp = static_cast<const uint8_t*>(k_pool);
    const auto* vp = static_cast<const uint8_t*>(v_pool);
    const int age0 = filled - n_tok;
    const auto s = static_cast<cudaStream_t>(stream);
#define G4_LP(F) launch_gemma4_prefill_fmt<F>(q, kp, vp, out, n_tok, n_head, n_kv, head_dim, pool_rows, window, filled, age0, scale, mask, s)
    G4_DISPATCH_FMT(kv_fmt, G4_LP);
#undef G4_LP
}

}  // namespace strata::kernels
