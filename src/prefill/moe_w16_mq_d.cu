// Split from src/prefill/moe_w16.cu for parallel compilation (-j): MQ & GLM down w16_kernel instantiations.
#include "moe_w16_kernel.cuh"

namespace strata::prefill::fused {

void w16_launch_mq_d(int t, bool bf, int bm, bool use_cmp, dim3 grid, dim3 gridc, const MqArgs& a, hipStream_t s) {
    const Batch nb{};
    const NativeGeom ng{};
    const Tables nt{};
#define W16_MQ_D(T, BM, HH) do { \
        if (use_cmp) w16_kernel<T, false, BM, HH, 0, true, false, true><<<gridc, 256, 0, s>>>(nb, ng, nt, nullptr, nullptr, nullptr, nullptr, a); \
        else w16_kernel<T, false, BM, HH, 0, true><<<grid, 256, 0, s>>>(nb, ng, nt, nullptr, nullptr, nullptr, nullptr, a); } while (0)
#define W16_MQ_D2(T) do { if (bf) { if (bm == 128) W16_MQ_D(T, 128, false); else W16_MQ_D(T, 64, false); } \
                          else { if (bm == 128) W16_MQ_D(T, 128, true); else W16_MQ_D(T, 64, true); } } while (0)
    if (t == GGML_TYPE_IQ2_S) W16_MQ_D2(T_IQ2_S);
    else if (t == GGML_TYPE_IQ3_S) W16_MQ_D2(T_IQ3_S);
    else if (t == GGML_TYPE_IQ2_XXS) W16_MQ_D2(T_IQ2_XXS);
    else if (t == GGML_TYPE_IQ3_XXS) W16_MQ_D2(T_IQ3_XXS);
    else W16_MQ_D2(T_IQ4_NL);
#undef W16_MQ_D2
#undef W16_MQ_D
}

bool w16_launch_glm_d(int t, int bm, dim3 g, const MqArgs& a, hipStream_t s) {
    const Batch nb{};
    const NativeGeom ng{};
    const Tables nt{};
#define W16G_D(T, BM) w16_kernel<T, false, BM, true, 0, true, false, true><<<g, 256, 0, s>>>(nb, ng, nt, nullptr, nullptr, nullptr, nullptr, a)
#define W16G_D2(T) do { if (bm == 128) W16G_D(T, 128); else W16G_D(T, 64); } while (0)
    if (t == GGML_TYPE_IQ2_S) W16G_D2(T_IQ2_S);
    else if (t == GGML_TYPE_IQ3_S) W16G_D2(T_IQ3_S);
    else return false;
#undef W16G_D2
#undef W16G_D
    return true;
}

}  // namespace strata::prefill::fused
