// Split from src/prefill/moe_w16.cu for parallel compilation (-j): native gate/up w16_kernel instantiations.
#include "moe_w16_kernel.cuh"

namespace strata::prefill::fused {

void w16_launch_native_gu(int gu_type, int bm, bool h, int diag, int w16v, bool ncmp_gu, unsigned g_gu, dim3 gc_gu,
                          const Batch& b, const NativeGeom& g, const Tables& tb, const uint8_t* xa8,
                          const int32_t* src, uint8_t* ha8, hipStream_t s) {
#define W16_GU_T(T, BM, H, DG) do { \
    constexpr int V_BASE = (T == T_Q4_K || T == T_Q5_K) ? 5 : 0; \
    if constexpr (BM == 128 && H && DG == 0 && V_BASE == 5) { \
        if (ncmp_gu) w16_kernel<T, true, BM, H, DG, false, false, false, V_BASE | 8><<<gc_gu, 256, 0, s>>>(b, g, tb, xa8, src, ha8, nullptr, MqArgs{}); \
        else w16_kernel<T, true, BM, H, DG, false, false, false, V_BASE><<<g_gu, 256, 0, s>>>(b, g, tb, xa8, src, ha8, nullptr, MqArgs{}); \
    } else { \
        w16_kernel<T, true, BM, H, DG, false, false, false, V_BASE><<<g_gu, 256, 0, s>>>(b, g, tb, xa8, src, ha8, nullptr, MqArgs{}); \
    } \
} while (0)
#define W16_GU(BM, H, DG) do { \
    if (gu_type == T_IQ3_S) W16_GU_T(T_IQ3_S, BM, H, DG); \
    else if constexpr (kW16KqDownGeo) { \
        if (gu_type == T_Q4_K) W16_GU_T(T_Q4_K, BM, H, DG); \
        else W16_GU_T(T_Q5_K, BM, H, DG); \
    } \
} while (0)
    if (diag == 1 || diag == 2) {
        if (diag == 1) W16_GU(128, true, 1); else W16_GU(128, true, 2);
    } else if (!h) {
        if (bm == 128) W16_GU(128, false, 0); else W16_GU(64, false, 0);
    } else if (w16v != 0 && gu_type == T_IQ3_S) {
#define W16_GUV(BM, VV) w16_kernel<T_IQ3_S, true, BM, true, 0, false, false, false, VV><<<g_gu, 256, 0, s>>>(b, g, tb, xa8, src, ha8, nullptr, MqArgs{})
#define W16_GUB(VV) { if (bm == 128) W16_GUV(128, VV); else W16_GUV(64, VV); }
        switch (w16v) {
            case 1: W16_GUB(1); break; case 2: W16_GUB(2); break; case 3: W16_GUB(3); break;
            case 4: W16_GUB(4); break; case 5: W16_GUB(5); break; case 6: W16_GUB(6); break; default: W16_GUB(7); break;
        }
#undef W16_GUV
#undef W16_GUB
    } else {
        if (bm == 128) W16_GU(128, true, 0); else W16_GU(64, true, 0);
    }
#undef W16_GU_T
#undef W16_GU
}

}  // namespace strata::prefill::fused
