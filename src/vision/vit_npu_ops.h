#pragma once

namespace strata_vit {

struct VitNpuOps {
    bool (*available)() = nullptr;
    bool (*gemm)(
        void* stream,
        const void* w_dev,
        bool is_bf16,
        int out_rows,
        int in_cols,
        const void* a_dev,
        int m_rows,
        float* y_f32
    ) = nullptr;
};

inline VitNpuOps g_vit_npu_ops{};

}  // namespace strata_vit
