// Excerpt of the Gufo fork's feat/gemma (83b764b4) hip/kernels.hpp: only the
// AttentionArgs struct the vendored WMMA prefill attention needs.  The decode
// and split attention kernels, the elementwise passes and everything else in
// kernels.hpp are NOT vendored — Talus has its own attention kernels and
// fused epilogues; this excerpt exists so attention_wmma.{hpp,cpp} stay
// byte-identical to upstream.  WmmaPackOut comes from wmma_gemv.hpp (vendored
// declarations only).
#ifndef GUFO_MODELS_GEMMA4_HIP_KERNELS_HPP_
#define GUFO_MODELS_GEMMA4_HIP_KERNELS_HPP_

#include <cstdint>

#include "hip/wmma_gemv.hpp"

namespace gufo::models::gemma4::rocm {

struct AttentionArgs {
  const float* q;
  const std::uint16_t* k_cache;  ///< binary16; rotated dims when derived
  const std::uint16_t* v_cache;  ///< binary16
  float* out;
  float* partials;
  std::uint32_t rows;
  std::uint32_t heads;
  std::uint32_t kv_heads;
  std::uint32_t head_dim;
  std::uint32_t first_position;
  bool shared_position;
  std::uint32_t key_limit;
  std::uint32_t window;
  std::uint32_t ring;
  std::uint32_t rope_pairs;  ///< rotated pairs of derived keys, or 0
  const std::uint32_t* key_ends;
  /// Optional binary16 copy of `out` (the WMMA prefill path writes it; there
  /// `out` may be null).
  void* out_half;
  std::uint32_t siblings;
  std::uint32_t spare_key;
  /// Decode widths: the output rows also fill this WMMA activation pack
  /// (width heads * head_dim) as its rows pack_row0 + r.
  WmmaPackOut pack;
  std::uint32_t pack_row0;
};
inline constexpr std::uint32_t kSplitRows = 16;
/// Derived keys: rope_pairs must be a multiple of 16 and at most this.
inline constexpr std::uint32_t kMaxDerivedKeyPairs = 64;

}  // namespace gufo::models::gemma4::rocm

#endif  // GUFO_MODELS_GEMMA4_HIP_KERNELS_HPP_