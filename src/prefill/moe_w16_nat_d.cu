// Split from src/prefill/moe_w16.cu for parallel compilation (-j): native down w16_kernel instantiations.
#include "moe_w16_kernel.cuh"

namespace strata::prefill::fused {

void w16_launch_native_d(int d_type, int bm, bool h, int diag, int w16v, bool ncmp_d, unsigned g_d, dim3 gc_d,
                         const Batch& b, const NativeGeom& g, const Tables& tb, const uint8_t* ha8,
                         const int32_t* src, float* dm, const MqArgs& mq_d, hipStream_t s) {
#define W16_D_T(T, BM, H, DG) do { \
    constexpr int V_BASE = (T == T_Q4_K || T == T_Q5_K || T == T_Q6_K) ? 5 : 0; \
    if constexpr (BM == 128 && H && DG == 0 && V_BASE == 5) { \
        if (ncmp_d) w16_kernel<T, false, BM, H, DG, false, false, false, V_BASE | 8><<<gc_d, 256, 0, s>>>(b, g, tb, ha8, src, nullptr, dm, mq_d); \
        else w16_kernel<T, false, BM, H, DG, false, false, false, V_BASE><<<g_d, 256, 0, s>>>(b, g, tb, ha8, src, nullptr, dm, mq_d); \
    } else { \
        w16_kernel<T, false, BM, H, DG, false, false, false, V_BASE><<<g_d, 256, 0, s>>>(b, g, tb, ha8, src, nullptr, dm, mq_d); \
    } \
} while (0)
#define W16_D(BM, H, DG) do { \
    if (d_type == T_IQ4_NL) W16_D_T(T_IQ4_NL, BM, H, DG); \
    else if constexpr (kW16KqDownGeo) { \
        if (d_type == T_Q4_K) W16_D_T(T_Q4_K, BM, H, DG); \
        else if (d_type == T_Q5_K) W16_D_T(T_Q5_K, BM, H, DG); \
        else W16_D_T(T_Q6_K, BM, H, DG); \
    } \
} while (0)
    if (diag == 1 || diag == 2) {
        if (diag == 1) W16_D(128, true, 1); else W16_D(128, true, 2);
    } else if (!h) {
        if (bm == 128) W16_D(128, false, 0); else W16_D(64, false, 0);
    } else if (w16v != 0 && d_type == T_IQ4_NL) {
#define W16_DV(BM, VV) w16_kernel<T_IQ4_NL, false, BM, true, 0, false, false, false, VV><<<g_d, 256, 0, s>>>(b, g, tb, ha8, src, nullptr, dm, mq_d)
#define W16_DB(VV) { if (bm == 128) W16_DV(128, VV); else W16_DV(64, VV); }
        // (CS is gate/up only: down has no signs)
        switch (w16v & 5) {
            case 0: W16_DB(0); break; case 1: W16_DB(1); break; case 4: W16_DB(4); break; default: W16_DB(5); break;
        }
#undef W16_DV
#undef W16_DB
    } else {
        if (bm == 128) W16_D(128, true, 0); else W16_D(64, true, 0);
    }
#undef W16_D_T
#undef W16_D
}

}  // namespace strata::prefill::fused
