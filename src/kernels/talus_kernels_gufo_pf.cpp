// src/kernels/talus_kernels_gufo_pf.cpp — C ABI over the vendored gufo-gemma4
// binary16 WMMA prefill GEMMs (third_party/gufo-gemma4, MIT; see
// THIRD_PARTY_NOTICES.md).  Thin pass-throughs for the Gemma-4 engine's
// routed-expert prompt path: fp32->binary16 activation narrowing, the
// device-side expert compaction + tile maps, and the routed F16 GEMMs that
// read GGUF K-quant superblocks directly (Q4_K/Q5_K gate/up with the fused
// GeGLU epilogue over a [gates|ups] slab, Q5_1/Q8_0 down blockwise).
//
// Conventions follow talus_kernels_decode.cpp: every entry returns TK_OK on
// success inside the try block (TK_TRY_END is catch-only), a `false` from the
// underlying launcher maps to TK_ERR_UNSUPPORTED so the host can fall back.

#include "strata/kernels/tk_internal.hpp"

#include "hip/attention_wmma.hpp"
#include "hip/half_gemm.hpp"
#include "hip/moe.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <limits>

namespace {

using namespace gufo::models::gemma4::rocm;  // NOLINT(build/namespaces)

// Same helpers as talus_kernels_decode.cpp keeps file-local.
inline void* tk_effective_stream(tk_stream stream) noexcept {
    if (stream != nullptr) {
        return stream;
    }
#if defined(hipStreamLegacy)
    return reinterpret_cast<void*>(hipStreamLegacy);
#else
    return reinterpret_cast<void*>(static_cast<uintptr_t>(1));
#endif
}

inline tk_status tk_null_err(const tk_ctx* ctx, const char* msg) noexcept {
    tk_set_error(ctx, msg);
    return TK_ERR_NULL_PTR;
}

inline tk_status tk_arg_err(const tk_ctx* ctx, const char* msg) noexcept {
    tk_set_error(ctx, msg);
    return TK_ERR_INVALID_ARG;
}

// GGML type id -> ExpertFormat for the formats LaunchRoutedHalfGemm takes.
bool expert_format(int ggml_type, ExpertFormat* out) noexcept {
    switch (ggml_type) {
        case 12: *out = ExpertFormat::kQ4_K; return true;   // GGML_TYPE_Q4_K
        case 13: *out = ExpertFormat::kQ5_K; return true;   // GGML_TYPE_Q5_K
        case 8:  *out = ExpertFormat::kQ8_0; return true;   // GGML_TYPE_Q8_0
        case 7:  *out = ExpertFormat::kQ5_1; return true;   // GGML_TYPE_Q5_1
        // QAT checkpoints (smart-Q4_0 export): the routed prefill kernel has a
        // native blockwise kQ4_0 decode (64-value stages); gemma4's expert K
        // dims (h 2816, f 704) are exact multiples of the stage.
        case 2:  *out = ExpertFormat::kQ4_0; return true;   // GGML_TYPE_Q4_0
        default: return false;
    }
}

}  // namespace

extern "C" {

tk_status tk_gufo_narrow(tk_ctx* ctx, const float* x, void* out_half, int64_t count, tk_stream stream) TK_NOEXCEPT {
    if (x == nullptr || out_half == nullptr || count <= 0) {
        return tk_null_err(ctx, "tk_gufo_narrow: null pointer or empty count");
    }
    TK_TRY_BEGIN
    NarrowActivations(x, out_half, static_cast<std::size_t>(count),
                      static_cast<hipStream_t>(tk_effective_stream(stream)));
    return TK_OK;
    TK_TRY_END(ctx)
}

tk_status tk_gufo_route_compact(tk_ctx* ctx, const int32_t* ids_dev, const uint32_t* counts_dev,
                                int32_t* pad_bounds, int32_t* cursors, int32_t* rows_token, int32_t* rows_slot,
                                int32_t n_tokens, int32_t k_per_token, int32_t n_experts,
                                tk_stream stream) TK_NOEXCEPT {
    if (ids_dev == nullptr || counts_dev == nullptr || pad_bounds == nullptr || cursors == nullptr ||
        rows_token == nullptr || rows_slot == nullptr || n_tokens <= 0 || k_per_token <= 0 ||
        n_experts <= 0 || n_experts > 256) {
        return tk_null_err(ctx, "tk_gufo_route_compact: null pointer or invalid dimensions");
    }
    TK_TRY_BEGIN
    RoutedCompact(ids_dev, counts_dev, pad_bounds, cursors, rows_token, rows_slot,
                  static_cast<std::uint32_t>(n_tokens), static_cast<std::uint32_t>(k_per_token),
                  static_cast<std::uint32_t>(n_experts), static_cast<hipStream_t>(tk_effective_stream(stream)));
    return TK_OK;
    TK_TRY_END(ctx)
}

tk_status tk_gufo_build_tiles(tk_ctx* ctx, const uint32_t* counts_dev, int32_t n_experts, int32_t tile_rows,
                              int32_t capacity, int32_t* tiles_a, int32_t* tiles_b,
                              tk_stream stream) TK_NOEXCEPT {
    if (counts_dev == nullptr || tiles_a == nullptr || tiles_b == nullptr || n_experts <= 0 || n_experts > 256 ||
        tile_rows <= 0 || capacity <= 0) {
        return tk_null_err(ctx, "tk_gufo_build_tiles: null pointer or invalid dimensions");
    }
    TK_TRY_BEGIN
    BuildRoutedTiles(counts_dev, static_cast<std::uint32_t>(n_experts), static_cast<std::uint32_t>(tile_rows),
                     static_cast<std::uint32_t>(capacity), tiles_a, static_cast<std::uint32_t>(tile_rows),
                     static_cast<std::uint32_t>(capacity), tiles_b,
                     static_cast<hipStream_t>(tk_effective_stream(stream)));
    return TK_OK;
    TK_TRY_END(ctx)
}

tk_status tk_gufo_routed_gemm(tk_ctx* ctx, int32_t ggml_type, const void* w, const void* x_half,
                              const int32_t* tiles, int32_t n_tiles, const int32_t* pad_bounds,
                              const int32_t* rows_in, const int32_t* rows_out, float* out, void* out_half,
                              int64_t m, int64_t k, int32_t geglu, tk_stream stream) TK_NOEXCEPT {
    if (w == nullptr || x_half == nullptr || tiles == nullptr || pad_bounds == nullptr || rows_in == nullptr ||
        rows_out == nullptr || n_tiles <= 0 || m <= 0 || k <= 0 || (out == nullptr) == (out_half == nullptr)) {
        return tk_null_err(ctx, "tk_gufo_routed_gemm: null pointer or invalid dimensions");
    }
    ExpertFormat format;
    if (!expert_format(ggml_type, &format)) {
        return tk_arg_err(ctx, "tk_gufo_routed_gemm: unsupported ggml type");
    }
    TK_TRY_BEGIN
    const bool ok = LaunchRoutedHalfGemm(format, w, x_half, tiles, static_cast<std::uint32_t>(n_tiles),
                                         kRoutedHalfTileRows, pad_bounds, rows_in, rows_out, out, out_half,
                                         static_cast<std::uint32_t>(m), static_cast<std::uint32_t>(k),
                                         static_cast<hipStream_t>(tk_effective_stream(stream)),
                                         geglu != 0, PrefillLayout::kNone);
    return ok ? TK_OK : tk_arg_err(ctx, "tk_gufo_routed_gemm: launcher rejected the shape");
    TK_TRY_END(ctx)
}

// Wide-batch tile plan for the dense F16 GEMM.  The staged row-groups-8-walk7
// plan (staged weight fragments reused across token tiles, wave-7 walk order)
// is the default from batch >= 1024 — the kernel launcher gates it there;
// measured +1.8% pp2k / +2.5% pp32k over kAuto, and a further ~+1% pp2k over
// plain rg8 in guarded alternating cold-round A/Bs after P30 (the concatenated
// QKV slab changed the m-tile mix: w7's walk order covers the wider staged
// fragments with fewer idle waves).  Every plan is documented to give identical
// results, so this is a pure scheduling knob.  TALUS_DENSE_PLAN overrides once
// per process: "auto" | "rg8" | "w7".
// P32: per-shape plan override.  The census shows the dense sites want
// different tile plans (the wide qkv slab vs o_proj vs sh_down have very
// different m/k mixes), but the plan is process-wide, so TALUS_DENSE_PLAN_N
// keys overrides on the output width and optional input width: "9216:rg8,
// 2816:2112:auto".  Unlisted shapes fall back to the global plan.
DenseF16Plan parse_plan(const char* v) noexcept {
    if (v == nullptr) return DenseF16Plan::kStagedRowGroups8Walk7;
    if (std::strcmp(v, "auto") == 0) return DenseF16Plan::kAuto;
    if (std::strcmp(v, "rg8") == 0) return DenseF16Plan::kRowGroups8;
    if (std::strcmp(v, "w7") == 0) return DenseF16Plan::kStagedRowGroups8Walk7;
    return DenseF16Plan::kStagedRowGroups8Walk7;
}

DenseF16Plan dense_gemm_plan(int64_t n, int64_t k) noexcept {
    struct Entry {
        int64_t n, k;
        DenseF16Plan plan;
    };
    static const std::vector<Entry> table = [] {
        std::vector<Entry> out;
        const char* v = std::getenv("TALUS_DENSE_PLAN_N");
        if (v != nullptr) {
            std::string s(v);
            std::size_t pos = 0;
            while (pos < s.size()) {
                std::size_t comma = s.find(',', pos);
                std::string item = s.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
                pos = comma == std::string::npos ? s.size() : comma + 1;
                // strip spaces
                item.erase(std::remove_if(item.begin(), item.end(), ::isspace), item.end());
                if (item.empty()) continue;
                std::size_t c1 = item.find(':');
                std::size_t c2 = c1 == std::string::npos ? std::string::npos : item.find(':', c1 + 1);
                std::string nk = c2 == std::string::npos ? item.substr(0, c1) : item.substr(0, c1) + ":" + item.substr(c1 + 1, c2 - c1 - 1);
                std::string plan = c2 == std::string::npos ? item.substr(c1 + 1) : item.substr(c2 + 1);
                std::size_t colon = nk.find(':');
                Entry e;
                e.n = std::stoll(nk.substr(0, colon));
                e.k = colon == std::string::npos ? -1 : std::stoll(nk.substr(colon + 1));
                e.plan = parse_plan(plan.c_str());
                out.push_back(e);
            }
        }
        return out;
    }();
    static const DenseF16Plan fallback = parse_plan(std::getenv("TALUS_DENSE_PLAN"));
    for (const auto& e : table) {
        if (e.n == n && (e.k < 0 || e.k == k)) return e.plan;
    }
    return fallback;
}

tk_status tk_gufo_dense_gemm(tk_ctx* ctx, const void* w, const void* x_half, float* out,
                             int64_t batch, int64_t m, int64_t k, tk_stream stream) TK_NOEXCEPT {
    if (w == nullptr || x_half == nullptr || out == nullptr || batch <= 0 || m <= 0 || k <= 0 ||
        k % 32 != 0) {
        return tk_null_err(ctx, "tk_gufo_dense_gemm: null pointer or invalid dimensions");
    }
    TK_TRY_BEGIN
    const bool ok = DenseF16Gemm(w, static_cast<const __half*>(x_half), out,
                                 static_cast<std::size_t>(batch), static_cast<std::size_t>(m),
                                 static_cast<std::size_t>(k),
                                 static_cast<hipStream_t>(tk_effective_stream(stream)),
                                 dense_gemm_plan(m, k), false);
    return ok ? TK_OK : tk_arg_err(ctx, "tk_gufo_dense_gemm: launcher rejected the shape");
    TK_TRY_END(ctx)
}

// P24: fused [gate | up] Q8_0 GEMM with the GeGLU epilogue — one launch
// replaces the gate GEMM + up GEMM + separate gelu_mul + fp32->f16 narrowing
// of the shared FFN's first half.  `w` is the concatenated row-major slab
// (gate rows, then their up rows); `out_half` receives binary16 [batch][m/2]
// gelu_tanh(gate) * up rows ready for the down projection.  The epilogue
// rounds as Gemma's separate GeGLU pass (same expression and build flags),
// but its operand order differs from the engine's standalone kernel, so this
// is a numerics-moving path — the host gates it behind TALUS_GEMMA4_GEGLU.
tk_status tk_gufo_dense_ge_glu(tk_ctx* ctx, const void* w, const void* x_half, void* out_half,
                               int64_t batch, int64_t m, int64_t k, int32_t grouped,
                               tk_stream stream) TK_NOEXCEPT {
    if (w == nullptr || x_half == nullptr || out_half == nullptr || batch <= 0 || m <= 0 ||
        k <= 0 || k % 32 != 0 || m % 64 != 0) {
        return tk_null_err(ctx, "tk_gufo_dense_ge_glu: null pointer or invalid dimensions");
    }
    TK_TRY_BEGIN
    const bool ok = DenseF16GeGluGemm(w, static_cast<const __half*>(x_half),
                                      static_cast<__half*>(out_half),
                                      static_cast<std::size_t>(batch), static_cast<std::size_t>(m),
                                      static_cast<std::size_t>(k),
                                      static_cast<hipStream_t>(tk_effective_stream(stream)),
                                      grouped != 0, false);
    return ok ? TK_OK : tk_arg_err(ctx, "tk_gufo_dense_ge_glu: launcher rejected the shape");
    TK_TRY_END(ctx)
}

/* P34: binary16-weight twins of the two dense launchers.  `w` is pre-converted
 * row-major [m][k] half (tk_gemma4_q8_to_f16 at load time); everything else
 * matches the Q8_0 entries.  Accumulation order differs from the dequant path,
 * so these are numerics-moving — the host gates them (TALUS_GEMMA4_F16W). */
tk_status tk_gufo_dense_gemm_f16w(tk_ctx* ctx, const void* w, const void* x_half, float* out,
                                  int64_t batch, int64_t m, int64_t k, tk_stream stream) TK_NOEXCEPT {
    if (w == nullptr || x_half == nullptr || out == nullptr || batch <= 0 || m <= 0 || k <= 0 ||
        k % 32 != 0) {
        return tk_null_err(ctx, "tk_gufo_dense_gemm_f16w: null pointer or invalid dimensions");
    }
    TK_TRY_BEGIN
    const bool ok = UnquantizedF16Gemm(w, static_cast<const __half*>(x_half), out,
                                       static_cast<std::size_t>(batch), static_cast<std::size_t>(m),
                                       static_cast<std::size_t>(k),
                                       static_cast<hipStream_t>(tk_effective_stream(stream)));
    return ok ? TK_OK : tk_arg_err(ctx, "tk_gufo_dense_gemm_f16w: launcher rejected the shape");
    TK_TRY_END(ctx)
}

tk_status tk_gufo_dense_ge_glu_h(tk_ctx* ctx, const void* w, const void* x_half, void* out_half,
                                 int64_t batch, int64_t m, int64_t k, int32_t grouped,
                                 tk_stream stream) TK_NOEXCEPT {
    if (w == nullptr || x_half == nullptr || out_half == nullptr || batch <= 0 || m <= 0 || k <= 0) {
        return tk_null_err(ctx, "tk_gufo_dense_ge_glu_h: null pointer or invalid dimensions");
    }
    TK_TRY_BEGIN
    const bool ok = DenseF16GeGluGemm(w, static_cast<const __half*>(x_half),
                                      static_cast<__half*>(out_half),
                                      static_cast<std::size_t>(batch), static_cast<std::size_t>(m),
                                      static_cast<std::size_t>(k),
                                      static_cast<hipStream_t>(tk_effective_stream(stream)),
                                      grouped != 0, true);
    return ok ? TK_OK : tk_arg_err(ctx, "tk_gufo_dense_ge_glu_h: launcher rejected the shape");
    TK_TRY_END(ctx)
}


tk_status tk_gufo_moe_finish(tk_ctx* ctx, const float* dense, const float* experts,
                             const float* weights, const float* norm1, const float* norm2,
                             const float* post_norm, float scale, float* x,
                             const float* next_norm, float* h, int64_t rows, int64_t hidden,
                             int32_t used, float eps, tk_stream stream) TK_NOEXCEPT {
    // P21b: the vendored fused feed-forward residual — one block per row keeps
    // the [rows][hidden] chain (rms(dense)*norm1 + rms(Σ w·experts)*norm2,
    // then x += rms(f)*post_norm*scale) in registers instead of five
    // global-memory round trips.  `next_norm`/`h` may be null; the WMMA pack
    // outputs are unused here.
    if (dense == nullptr || experts == nullptr || weights == nullptr || norm1 == nullptr ||
        norm2 == nullptr || post_norm == nullptr || x == nullptr || rows <= 0 || hidden <= 0 ||
        hidden > 6144 || used <= 0) {
        return tk_null_err(ctx, "tk_gufo_moe_finish: null pointer or invalid dimensions");
    }
    MoeFinishArgs args{};
    args.dense = dense;
    args.experts = experts;
    args.weights = weights;
    args.norm1 = norm1;
    args.norm2 = norm2;
    args.post_norm = post_norm;
    args.scale = scale;
    args.x = x;
    args.next_norm = next_norm;
    args.h = h;
    args.rows = static_cast<std::uint32_t>(rows);
    args.hidden = static_cast<std::uint32_t>(hidden);
    args.used = static_cast<std::uint32_t>(used);
    args.eps = eps;
    TK_TRY_BEGIN
    MoeFinish(args, static_cast<hipStream_t>(tk_effective_stream(stream)));
    return TK_OK;
    TK_TRY_END(ctx)
}

tk_status tk_gufo_wmma_attn(tk_ctx* ctx, const float* q, const void* k_cache, const void* v_cache,
                            float* out, int32_t rows, int32_t heads, int32_t kv_heads,
                            int32_t head_dim, int32_t first_position, int32_t window,
                            int32_t ring, tk_stream stream) TK_NOEXCEPT {
    if (q == nullptr || k_cache == nullptr || v_cache == nullptr || out == nullptr || rows <= 0 ||
        heads <= 0 || kv_heads <= 0 || head_dim <= 0 || first_position < 0 || window < 0 ||
        ring < 0) {
        return tk_null_err(ctx, "tk_gufo_wmma_attn: null pointer or invalid dimensions");
    }
    TK_TRY_BEGIN
    // Full-width binary16 caches (no derived keys): the WMMA path ignores the
    // split-attention partials and the decode pack machinery entirely.
    gufo::models::gemma4::rocm::AttentionArgs a{};
    a.q = q;
    a.k_cache = reinterpret_cast<const std::uint16_t*>(k_cache);
    a.v_cache = reinterpret_cast<const std::uint16_t*>(v_cache);
    a.out = out;
    a.partials = nullptr;
    a.rows = static_cast<std::uint32_t>(rows);
    a.heads = static_cast<std::uint32_t>(heads);
    a.kv_heads = static_cast<std::uint32_t>(kv_heads);
    a.head_dim = static_cast<std::uint32_t>(head_dim);
    a.first_position = static_cast<std::uint32_t>(first_position);
    a.shared_position = false;
    a.key_limit = std::numeric_limits<std::uint32_t>::max();
    a.window = static_cast<std::uint32_t>(window);
    a.ring = static_cast<std::uint32_t>(ring);
    a.rope_pairs = 0;
    a.key_ends = nullptr;
    a.out_half = nullptr;
    a.siblings = 1;
    a.spare_key = static_cast<std::uint32_t>(first_position) + static_cast<std::uint32_t>(rows) - 1;
    const bool ok = gufo::models::gemma4::rocm::LaunchWmmaPrefillAttention(
        a, static_cast<hipStream_t>(tk_effective_stream(stream)));
    return ok ? TK_OK : tk_arg_err(ctx, "tk_gufo_wmma_attn: launcher rejected the geometry");
    TK_TRY_END(ctx)
}

/// P19 derived keys (global layers): the K cache holds only each head's rotated
/// dims — `[slot][kv_heads][2 * rope_pairs]`, first `rope_pairs` from dims
/// [0, pairs), next from [head_dim/2, +pairs) (tk_gemma4_kv_mirror_kder) — and
/// the unrotated key dims come from the V cache with k_norm folded into the
/// query (tk_gemma4_head_norm_rope_post).  Full-context only: window/ring must
/// be 0 for the launcher's kGlobal fast path.
tk_status tk_gufo_wmma_attn_derived(tk_ctx* ctx, const float* q, const void* k_cache, const void* v_cache,
                                    float* out, int32_t rows, int32_t heads, int32_t kv_heads, int32_t head_dim,
                                    int32_t first_position, int32_t rope_pairs, tk_stream stream) TK_NOEXCEPT {
    if (q == nullptr || k_cache == nullptr || v_cache == nullptr || out == nullptr || rows <= 0 || heads <= 0 ||
        kv_heads <= 0 || head_dim <= 0 || first_position < 0 || rope_pairs <= 0 || rope_pairs * 2 > head_dim) {
        return tk_null_err(ctx, "tk_gufo_wmma_attn_derived: null pointer or invalid dimensions");
    }
    TK_TRY_BEGIN
    gufo::models::gemma4::rocm::AttentionArgs a{};
    a.q = q;
    a.k_cache = reinterpret_cast<const std::uint16_t*>(k_cache);
    a.v_cache = reinterpret_cast<const std::uint16_t*>(v_cache);
    a.out = out;
    a.partials = nullptr;
    a.rows = static_cast<std::uint32_t>(rows);
    a.heads = static_cast<std::uint32_t>(heads);
    a.kv_heads = static_cast<std::uint32_t>(kv_heads);
    a.head_dim = static_cast<std::uint32_t>(head_dim);
    a.first_position = static_cast<std::uint32_t>(first_position);
    a.shared_position = false;
    a.key_limit = std::numeric_limits<std::uint32_t>::max();
    a.window = 0;
    a.ring = 0;
    a.rope_pairs = static_cast<std::uint32_t>(rope_pairs);
    a.key_ends = nullptr;
    a.out_half = nullptr;
    a.siblings = 1;
    a.spare_key = static_cast<std::uint32_t>(first_position) + static_cast<std::uint32_t>(rows) - 1;
    const bool ok = gufo::models::gemma4::rocm::LaunchWmmaPrefillAttention(
        a, static_cast<hipStream_t>(tk_effective_stream(stream)));
    return ok ? TK_OK : tk_arg_err(ctx, "tk_gufo_wmma_attn_derived: launcher rejected the geometry");
    TK_TRY_END(ctx)
}

}  // extern "C"