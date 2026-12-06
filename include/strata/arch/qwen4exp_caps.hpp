// include/strata/arch/qwen4exp_caps.hpp - the shapes this build's qwen4exp kernels are COMPILED for.
//
// The model's description comes from its GGUF (strata/core/model_desc.hpp: `describe_model`).  Most of the
// engine reads it at run time.  Some kernels cannot: they are templated on a head size, size shared memory for
// one residual width, or fuse a 512x10 router.  Their constraint is written down HERE, once, and the arch's
// capability check (`qwen4exp_kernel_check` in model_desc.hpp) compares the description against it at load.  A
// model that differs is refused with "the kernels require X", not mis-run.
//
// Rules:
//   * nothing reads these in place of the description where a run-time value works;
//   * every value here is checked against the description (model_desc.hpp), so adding one means adding its check;
//   * the per-kernel `constexpr`s that predate this header (qsa_decode_attn.cu HD/G, fused_gr.cu, native_router.cu,
//     ...) are covered by the same check; folding them in here is a follow-up, not a semantic change.
//
// Header-only and std-only, so CPU tools (strata-gguf, strata-plan) can include it.
#pragma once

#include "strata/core/geometry.hpp"
#include <cstdint>

namespace strata::arch::qwen4exp {

inline constexpr const char* kArch = "qwen4exp";
inline constexpr const char* kGeometryName = strata::core::kGeometryName;

// residual and hyper-connections (fused_gr.cu, ple.cu, prefill)
inline constexpr int64_t kEmbd = strata::core::kCompiledGeometry.n_embd;
inline constexpr int64_t kHc = strata::core::kCompiledGeometry.hc;
inline constexpr int64_t kHcLr = strata::core::kCompiledGeometry.hc_lr;

// Gated DeltaNet (fused_gdn.cu, native_gdn*.cu, verify_kernels.cu: S = 128; prefill's C/ZV/HV)
inline constexpr int64_t kSsmState = strata::core::kCompiledGeometry.ssm_state_size;
inline constexpr int64_t kSsmKHeads = strata::core::kCompiledGeometry.ssm_k_heads;
inline constexpr int64_t kSsmVHeads = strata::core::kCompiledGeometry.ssm_v_heads;
inline constexpr int64_t kSsmConv = strata::core::kCompiledGeometry.ssm_d_conv;
inline constexpr int64_t kSsmValueDim = strata::core::kCompiledGeometry.ssm_value_dim;
inline constexpr int64_t kSsmConvChannels = strata::core::kCompiledGeometry.ssm_conv_channels;

// QSA attention and its indexer (qsa_decode_attn.cu / qsa_prompt_attn.cu; qsa_select.cu; kv_q4.cu)
inline constexpr int64_t kHead = strata::core::kCompiledGeometry.n_head;
inline constexpr int64_t kHeadKv = strata::core::kCompiledGeometry.n_head_kv;
inline constexpr int64_t kHeadDim = strata::core::kCompiledGeometry.head_dim;
inline constexpr int64_t kRot = strata::core::kCompiledGeometry.n_rot;
inline constexpr int64_t kIdxHeads = strata::core::kCompiledGeometry.idx_q_heads;
inline constexpr int64_t kIdxDim = strata::core::kCompiledGeometry.idx_key_dim;
inline constexpr int64_t kIdxBlock = strata::core::kCompiledGeometry.idx_block;
inline constexpr int64_t kIdxTopK = strata::core::kCompiledGeometry.idx_top_k;
inline constexpr float kRmsEps = static_cast<float>(strata::core::kCompiledGeometry.rms_eps);

// MoE (native_router.cu, prefill, moe_mmq.cu, canonical Q2_0 CPU kernels)
inline constexpr int64_t kFf = strata::core::kCompiledGeometry.n_ff;
inline constexpr int64_t kExpertUsed = strata::core::kCompiledGeometry.n_expert_used;
inline constexpr int64_t kExpertMax = strata::core::kCompiledGeometry.n_expert;

// depth: the trunk layer count of the compiled qwen4exp geometry
inline constexpr int64_t kLayers = strata::core::kCompiledGeometry.n_layers;
inline constexpr int64_t kPleLayer = 1;
inline constexpr int64_t kPleConv = 4;   // the PLE block's causal conv (native_ple_postops.cu)

}  // namespace strata::arch::qwen4exp
