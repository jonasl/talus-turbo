// include/strata/core/geometry_checks.hpp - compile-time invariants every qwen4exp geometry must satisfy.
#pragma once

#include "strata/core/geometry.hpp"

namespace strata::core::geometry_checks {

inline constexpr const CompiledGeometry& g = kCompiledGeometry;

static_assert(g.ssm_state_size == 128, "geometry: ssm.state_size must be 128");
static_assert(g.ssm_k_heads == 16, "geometry: ssm.group_count must be 16");
static_assert(g.ssm_d_conv == 4, "geometry: ssm.conv_kernel must be 4");
static_assert(g.head_dim == 256, "geometry: attention.key_length must be 256");
static_assert(g.n_rot == 64, "geometry: rope.dimension_count must be 64");
static_assert(g.qsa_interval == 4, "geometry: full_attention_interval must be 4");
static_assert(g.hc == 4, "geometry: hyper_connection.count must be 4");
static_assert(g.idx_q_heads == 4 && g.idx_key_dim == 128,
              "geometry: the indexer must be 4 heads x 128");
static_assert(g.idx_block == 4, "geometry: the indexer pooling block must be 4 cells");

static_assert(g.n_embd % 256 == 0 && g.n_embd >= 1024 && g.n_embd <= 4096,
              "geometry: embedding_length must be a multiple of 256 within 1024..4096");
static_assert(g.n_ff % 64 == 0 && g.n_ff >= 256 && g.n_ff <= 1100,
              "geometry: expert_feed_forward_length must be a multiple of 64 within 256..1100");
static_assert(g.n_ff_shexp == g.n_ff, "geometry: the shared expert must be as wide as the routed experts");
static_assert(g.hc_lr % 64 == 0 && g.hc_lr / 8 >= 32 && g.hc_lr / 8 <= 64 && g.hc_lr % 8 == 0,
              "geometry: hyper_connection.low_rank must be a multiple of 64 with 32 <= low_rank/8 <= 64");
static_assert(g.n_head_kv >= 1 && g.n_head % g.n_head_kv == 0 && g.n_head / g.n_head_kv <= 16,
              "geometry: attention.head_count / head_count_kv must be a whole number <= 16");
static_assert(g.ssm_v_heads % g.ssm_k_heads == 0 && g.ssm_v_heads / g.ssm_k_heads >= 1 &&
                  g.ssm_v_heads / g.ssm_k_heads <= 4,
              "geometry: ssm.time_step_rank must be 1..4 times ssm.group_count");
static_assert(g.n_expert % 32 == 0 && g.n_expert >= 32 && g.n_expert <= 512,
              "geometry: expert_count must be a multiple of 32 up to 512");
static_assert(g.n_expert_used >= 1 && g.n_expert_used <= 16 && g.n_expert_used <= g.n_expert,
              "geometry: expert_used_count must be 1..16");
static_assert(g.n_layers % g.qsa_interval == 0 && g.n_layers >= g.qsa_interval,
              "geometry: block_count must be a multiple of full_attention_interval");

static_assert(g.ssm_conv_channels == 2 * g.ssm_state_size * g.ssm_k_heads + g.ssm_state_size * g.ssm_v_heads,
              "geometry: ssm_conv_channels must be 2*state*k_heads + state*v_heads");
static_assert(g.ssm_value_dim == g.ssm_state_size * g.ssm_v_heads, "geometry: ssm_value_dim must be state*v_heads");

}  // namespace strata::core::geometry_checks
