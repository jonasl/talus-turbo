// Split from src/prefill/moe_w16.cu for parallel compilation (-j): MQ & GLM gate/up w16_kernel instantiations.
#include "moe_w16_kernel.cuh"

namespace strata::prefill::fused {

void w16_launch_mq_gu(int t, bool bf, int bm, bool use_cmp, bool u2, dim3 grid, dim3 gridc, const MqArgs& a, hipStream_t s) {
    const Batch nb{};
    const NativeGeom ng{};
    const Tables nt{};
#define W16_MQ_GU(T, BM, HH) do { \
        if (use_cmp) { if (u2) w16_kernel<T, true, BM, HH, 0, true, true, true><<<gridc, 256, 0, s>>>(nb, ng, nt, nullptr, nullptr, nullptr, nullptr, a); \
                       else w16_kernel<T, true, BM, HH, 0, true, false, true><<<gridc, 256, 0, s>>>(nb, ng, nt, nullptr, nullptr, nullptr, nullptr, a); } \
        else if (u2) w16_kernel<T, true, BM, HH, 0, true, true><<<grid, 256, 0, s>>>(nb, ng, nt, nullptr, nullptr, nullptr, nullptr, a); \
        else w16_kernel<T, true, BM, HH, 0, true><<<grid, 256, 0, s>>>(nb, ng, nt, nullptr, nullptr, nullptr, nullptr, a); } while (0)
#define W16_MQ_GU2(T) do { if (bf) { if (bm == 128) W16_MQ_GU(T, 128, false); else W16_MQ_GU(T, 64, false); } \
                           else { if (bm == 128) W16_MQ_GU(T, 128, true); else W16_MQ_GU(T, 64, true); } } while (0)
    if (t == GGML_TYPE_IQ2_S) W16_MQ_GU2(T_IQ2_S);
    else if (t == GGML_TYPE_IQ2_XXS) W16_MQ_GU2(T_IQ2_XXS);
    else if (t == GGML_TYPE_IQ3_XXS) W16_MQ_GU2(T_IQ3_XXS);
    else W16_MQ_GU2(T_IQ3_S);
#undef W16_MQ_GU2
#undef W16_MQ_GU
}

bool w16_launch_glm_gu(int t, bool u2, int bm, dim3 g, const MqArgs& a, hipStream_t s) {
    const Batch nb{};
    const NativeGeom ng{};
    const Tables nt{};
#define W16G_GU(T, BM) do { if (u2) w16_kernel<T, true, BM, true, 0, true, true, true><<<g, 256, 0, s>>>(nb, ng, nt, nullptr, nullptr, nullptr, nullptr, a); \
                            else w16_kernel<T, true, BM, true, 0, true, false, true><<<g, 256, 0, s>>>(nb, ng, nt, nullptr, nullptr, nullptr, nullptr, a); } while (0)
#define W16G_GU2(T) do { if (bm == 128) W16G_GU(T, 128); else W16G_GU(T, 64); } while (0)
    if (t == GGML_TYPE_IQ2_S) W16G_GU2(T_IQ2_S);
    else if (t == GGML_TYPE_IQ3_S) W16G_GU2(T_IQ3_S);
    else return false;
#undef W16G_GU2
#undef W16G_GU
    return true;
}

}  // namespace strata::prefill::fused
