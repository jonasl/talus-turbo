#pragma once

#include <cstdint>
#include <memory>
#include <string>

#include "strata/prefill/gemm.hpp"

namespace talus::npu {

struct WeightDesc {
    const void* native_data{nullptr};
    int native_type{-1};
    const void* bf16_data{nullptr};
    bool is_bf16{false};
    int64_t ne0{0};
    int64_t ne1{0};
};

class PrefillNpu {
public:
    static PrefillNpu* GetOrCreate(std::string* err);
    static bool EnabledInEnv();

    ~PrefillNpu();
    PrefillNpu(const PrefillNpu&) = delete;
    PrefillNpu& operator=(const PrefillNpu&) = delete;

    bool Available() const noexcept;
    bool Eligible(int64_t t_n) const noexcept;
    bool HasSmallKernel(uint32_t m, uint32_t k_dim) const noexcept;
    bool HasVit() const noexcept;
    void SetContext(const void* wt_ptr);
    void SetMixedHStride(int64_t ldh);

    // GDN: offloads trailing columns of `attn_qkv.weight` (`qkv`: [t_n, 10240]).
    // On success returns true, sets `qkv_gpu_cols_out` and optionally `npu_rows_out` (<= t_n).
    bool StartGdnQkv(
        void* cs,
        strata::prefill::Gemm* gemm,
        int64_t layer,
        const WeightDesc& wqkv,
        const uint16_t* mixed_h,
        int64_t t_n,
        int64_t* qkv_gpu_cols_out,
        int64_t* npu_rows_out = nullptr
    );
    bool FinishGdnQkv(void* cs, float* qkv_dev, int64_t t_n);

    // GDN: offloads trailing columns of `attn_gate.weight` (`z`: [t_n, 6144]).
    // Reuses already-encoded activation buffers from `StartGdnQkv` when called for the same layer/t_n.
    bool StartGdnZ(
        void* cs,
        strata::prefill::Gemm* gemm,
        int64_t layer,
        const WeightDesc& wg,
        const uint16_t* mixed_h,
        int64_t t_n,
        int64_t* z_gpu_cols_out,
        int64_t* npu_rows_out = nullptr
    );
    void GdnRecurrence(
        float* state, const float* h, const float* gate, const float* beta, const float* z,
        const float* gamma, float eps, float* y, uint16_t* y16, int64_t t, void* stream,
        int64_t ld16
    );
    void WaitGdnZ(void* cs);

    // QSA: offloads trailing columns of `attn_q.weight` (`qf`: [t_n, 12288]).
    bool StartQsaQ(
        void* cs,
        strata::prefill::Gemm* gemm,
        int64_t layer,
        const WeightDesc& wq,
        const uint16_t* mixed_h,
        int64_t t_n,
        int64_t* q_gpu_cols_out,
        int64_t* npu_rows_out = nullptr
    );
    bool FinishQsaQ(void* cs, float* qf_dev, int64_t t_n);

    // Attention / GDN output projection (`ssm_out.weight` or `attn_output.weight`: [t_n, 6144] -> [t_n, 2560]).
    bool StartOutProj(
        void* cs,
        strata::prefill::Gemm* gemm,
        int64_t layer,
        const WeightDesc& wo,
        const uint16_t* act_h,
        int64_t t_n,
        int64_t ldx,
        int64_t* out_gpu_cols_out,
        int64_t* npu_rows_out = nullptr
    );
    bool FinishOutProj(void* cs, float* bo_dev, int64_t t_n);

    // MoE shared expert: offloads `ffn_gate_shexp` + `ffn_up_shexp` and fuses SiLU+mul directly to FP16 `sh_h`.
    bool StartMoeShexp(
        void* cs,
        strata::prefill::Gemm* gemm,
        int64_t layer,
        const WeightDesc& wsg,
        const WeightDesc& wsu,
        const uint16_t* mixed_h,
        int64_t t_n,
        int64_t* npu_rows_out = nullptr
    );
    bool FinishMoeShexp(void* cs, uint16_t* sh_h_dev, int64_t t_n);

    // Optional K=640 -> N=2560 shared-expert down projection overlapped on NPU during routed MoE.
    bool AdvanceMoeShexpDown(
        void* cs,
        int64_t layer,
        const WeightDesc& wsd,
        uint16_t* sh_h_dev,
        int64_t t_n
    );
    bool FinishMoeShexpDown(void* cs, float* shared_dev, int64_t t_n);

    // Hot routed MoE experts on NPU (overlapped on NPU + stage_stream while GPU runs remaining experts).
    // Precondition: `mixed_h` and `src_dev` must already be visible (e.g. via `fused_group` + `cnt/off` sync
    // before `fused_experts` is queued on `cs`) so `stage_stream` overlaps `fused_experts` without waiting on `cs`.
    bool HotMoeAvailable() const noexcept;
    int32_t HotMoeMinRows() const noexcept;
    int32_t HotMoeMaxExperts() const noexcept;
    bool RunHotMoe(
        void* cs,
        int64_t layer,
        int32_t gu_type,
        int32_t d_type,
        uint64_t up_off,
        uint64_t down_off,
        int64_t n_ff,
        int64_t n_embd,
        const uint16_t* mixed_h,
        const int32_t* src_dev,
        float* dm_dev,
        int32_t n_hot,
        const int32_t* hot_experts,
        const uint8_t* const* hot_blobs,
        const int32_t* hot_offs,
        const int32_t* hot_cnts
    );

    // Vision Tower (VitGpu) NPU projection offload (K=1152 or K=4304 padded to 4352).
    bool VitGemm(
        void* stream,
        const void* w_dev,
        bool is_bf16,
        int out_rows,
        int in_cols,
        const void* a_dev,
        int m_rows,
        float* y_f32
    );

    // Explicit small-batch projection offload (M <= 512, e.g. M=64 speculative verify/draft),
    // independent of TALUS_NPU_MIN_T. Encodes `x_f32` to BF16 on `stage_stream` when `x_f16` is null.
    bool StartSmallProj(
        void* cs,
        const WeightDesc& w,
        uint32_t row0_start,
        uint32_t n_slices,
        const float* x_f32,
        const uint16_t* x_f16,
        int64_t t_n,
        bool reuse_act = false
    );
    bool FinishSmallProj(void* cs, float* y_dev, uint32_t out_cols);

    void EndChunk();

    static void WaitCallback(void* arg);
    void* RawCtx() const noexcept;

private:
    PrefillNpu();
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace talus::npu
