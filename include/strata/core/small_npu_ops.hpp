#pragma once

#include <cstdint>

namespace strata::core {

/// Bridge from `strata_engine` (`mtp.cpp`, `verify.cpp`) to `talus::npu::PrefillNpu` in
/// `strata_prefill`, registered automatically when `strata_prefill` is linked.
struct SmallNpuOps {
    bool (*enabled_in_env)() = nullptr;
    bool (*has_small_kernel)(uint32_t m, uint32_t k_dim) = nullptr;
    bool (*start_small_proj)(void* cs, const void* native_data, int native_type, const void* bf16_data, bool is_bf16,
                             int64_t ne0, int64_t ne1, uint32_t row0_start, uint32_t n_slices, const float* x_f32,
                             const uint16_t* x_f16, int64_t t_n, bool reuse_act) = nullptr;
    bool (*finish_small_proj)(void* cs, float* y_dev, uint32_t out_cols) = nullptr;
};

extern SmallNpuOps g_small_npu_ops;

}  // namespace strata::core
