// Cached hipBLASLt FP16->FP16 (FP32 compute) GEMM & strided-batched GEMM helper for NemoChonk.
// On gfx1151 (Strix Halo), HIP_R_16F output with HIPBLAS_COMPUTE_32F hits ~37-38 TFLOPS out of the box
// via hipblasLtMatmulAlgoGetHeuristic (vs ~5.5 TFLOPS for HIP_R_32F output).
#pragma once

#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#if defined(TKN_HAVE_HIPBLASLT) && TKN_HAVE_HIPBLASLT
#include <hipblaslt/hipblaslt.h>
#endif

#include <cstdint>
#include <cstring>
#include <mutex>
#include <unordered_map>

namespace tkn_lt {

#if defined(TKN_HAVE_HIPBLASLT) && TKN_HAVE_HIPBLASLT

struct LtKey {
    int ta, tb, m, n, k, at, bt, ct, lda, ldb, ldc, batch;
    long long sa, sb, sc;
    bool operator==(const LtKey& o) const {
        return std::memcmp(this, &o, sizeof(LtKey)) == 0;
    }
};

struct LtKeyHash {
    size_t operator()(const LtKey& k) const {
        const auto* p = reinterpret_cast<const uint64_t*>(&k);
        size_t h = 1469598103934665603ULL;
        for (size_t i = 0; i < sizeof(LtKey) / sizeof(uint64_t); ++i) {
            h ^= p[i];
            h *= 1099511628211ULL;
        }
        return h;
    }
};

struct LtPlan {
    hipblasLtMatmulAlgo_t algo{};
    hipblasLtMatmulDesc_t op = nullptr;
    hipblasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
    bool ok = false;
};

class LtRunner {
public:
    ~LtRunner() {
        for (auto& kv : plans_) free_plan(kv.second);
        plans_.clear();
        if (ws_) (void)hipFree(ws_);
        if (lt_) (void)hipblasLtDestroy(lt_);
    }

    bool gemm(bool ta, bool tb, int m, int n, int k,
              float alpha,
              const void* A, hipDataType at, int lda, long long sa,
              const void* B, hipDataType bt, int ldb, long long sb,
              float beta,
              void* C, hipDataType ct, int ldc, long long sc,
              int batch, hipStream_t stream) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!ensure_init()) return false;
        LtPlan& p = get_plan(ta, tb, m, n, k, at, lda, sa, bt, ldb, sb, ct, ldc, sc, batch);
        if (!p.ok) return false;
        hipblasStatus_t st = hipblasLtMatmul(
            lt_, p.op, &alpha, A, p.a, B, p.b, &beta, C, p.c, C, p.c,
            &p.algo, ws_, ws_bytes_, stream);
        if (st != HIPBLAS_STATUS_SUCCESS) {
            free_plan(p);
            p.ok = false;
            return false;
        }
        return true;
    }

private:
    static constexpr size_t ws_bytes_ = 32 * 1024 * 1024;
    std::mutex mu_;
    hipblasLtHandle_t lt_ = nullptr;
    void* ws_ = nullptr;
    bool init_tried_ = false;
    std::unordered_map<LtKey, LtPlan, LtKeyHash> plans_;

    bool ensure_init() {
        if (lt_) return true;
        if (init_tried_) return false;
        init_tried_ = true;
        if (hipblasLtCreate(&lt_) != HIPBLAS_STATUS_SUCCESS) {
            lt_ = nullptr;
            return false;
        }
        if (hipMalloc(&ws_, ws_bytes_) != hipSuccess) {
            (void)hipblasLtDestroy(lt_);
            lt_ = nullptr;
            ws_ = nullptr;
            return false;
        }
        return true;
    }

    static hipblasLtMatrixLayout_t make_layout(hipDataType t, int rows, int cols, int ld,
                                               int batch, long long stride) {
        hipblasLtMatrixLayout_t l = nullptr;
        if (hipblasLtMatrixLayoutCreate(&l, t, rows, cols, ld) != HIPBLAS_STATUS_SUCCESS) return nullptr;
        if (batch > 1) {
            const int32_t bc = batch;
            const int64_t st = stride;
            if (hipblasLtMatrixLayoutSetAttribute(l, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc)) != HIPBLAS_STATUS_SUCCESS ||
                hipblasLtMatrixLayoutSetAttribute(l, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &st, sizeof(st)) != HIPBLAS_STATUS_SUCCESS) {
                (void)hipblasLtMatrixLayoutDestroy(l);
                return nullptr;
            }
        }
        return l;
    }

    static void free_plan(LtPlan& p) {
        if (p.op) (void)hipblasLtMatmulDescDestroy(p.op);
        if (p.a) (void)hipblasLtMatrixLayoutDestroy(p.a);
        if (p.b) (void)hipblasLtMatrixLayoutDestroy(p.b);
        if (p.c) (void)hipblasLtMatrixLayoutDestroy(p.c);
        p.op = nullptr; p.a = p.b = p.c = nullptr;
    }

    LtPlan& get_plan(bool ta, bool tb, int m, int n, int k,
                     hipDataType at, int lda, long long sa,
                     hipDataType bt, int ldb, long long sb,
                     hipDataType ct, int ldc, long long sc, int batch) {
        LtKey key{};
        key.ta = int(ta); key.tb = int(tb);
        key.m = m; key.n = n; key.k = k;
        key.at = int(at); key.bt = int(bt); key.ct = int(ct);
        key.lda = lda; key.ldb = ldb; key.ldc = ldc;
        key.batch = batch;
        key.sa = sa; key.sb = sb; key.sc = sc;
        auto it = plans_.find(key);
        if (it != plans_.end()) return it->second;

        LtPlan& p = plans_[key];
        const hipblasOperation_t oa = ta ? HIPBLAS_OP_T : HIPBLAS_OP_N;
        const hipblasOperation_t ob = tb ? HIPBLAS_OP_T : HIPBLAS_OP_N;
        if (hipblasLtMatmulDescCreate(&p.op, HIPBLAS_COMPUTE_32F, HIP_R_32F) != HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatmulDescSetAttribute(p.op, HIPBLASLT_MATMUL_DESC_TRANSA, &oa, sizeof(oa)) != HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatmulDescSetAttribute(p.op, HIPBLASLT_MATMUL_DESC_TRANSB, &ob, sizeof(ob)) != HIPBLAS_STATUS_SUCCESS ||
            !(p.a = make_layout(at, ta ? k : m, ta ? m : k, lda, batch, sa)) ||
            !(p.b = make_layout(bt, tb ? n : k, tb ? k : n, ldb, batch, sb)) ||
            !(p.c = make_layout(ct, m, n, ldc, batch, sc))) {
            free_plan(p);
            return p;
        }
        hipblasLtMatmulPreference_t pref = nullptr;
        const uint64_t mws = ws_bytes_;
        if (hipblasLtMatmulPreferenceCreate(&pref) == HIPBLAS_STATUS_SUCCESS &&
            hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &mws, sizeof(mws)) == HIPBLAS_STATUS_SUCCESS) {
            hipblasLtMatmulHeuristicResult_t r[8];
            int got = 0;
            if (hipblasLtMatmulAlgoGetHeuristic(lt_, p.op, p.a, p.b, p.c, p.c, pref, 8, r, &got) == HIPBLAS_STATUS_SUCCESS) {
                for (int i = 0; i < got; ++i) {
                    if (r[i].state == HIPBLAS_STATUS_SUCCESS && r[i].workspaceSize <= ws_bytes_) {
                        p.algo = r[i].algo;
                        p.ok = true;
                        break;
                    }
                }
            }
        }
        if (pref) (void)hipblasLtMatmulPreferenceDestroy(pref);
        if (!p.ok) free_plan(p);
        return p;
    }
};

inline LtRunner& runner() {
    static LtRunner inst;
    return inst;
}

inline LtRunner& runner_vision() {
    static LtRunner inst;
    return inst;
}

#endif  // TKN_HAVE_HIPBLASLT

inline bool gemm_f32(hipblasHandle_t fallback_blas, hipStream_t stream,
                     bool ta, bool tb, int m, int n, int k,
                     float alpha,
                     const void* A, int lda, long long sa,
                     const void* B, int ldb, long long sb,
                     float beta,
                     void* C, int ldc, long long sc,
                     int batch = 1) {
#if defined(TKN_HAVE_HIPBLASLT) && TKN_HAVE_HIPBLASLT
    if (runner().gemm(ta, tb, m, n, k, alpha,
                      A, HIP_R_32F, lda, sa,
                      B, HIP_R_32F, ldb, sb,
                      beta, C, HIP_R_32F, ldc, sc, batch, stream)) {
        return true;
    }
#endif
    if (!fallback_blas || batch > 1) return false;
    hipblasSetStream(fallback_blas, stream);
    const hipblasOperation_t oa = ta ? HIPBLAS_OP_T : HIPBLAS_OP_N;
    const hipblasOperation_t ob = tb ? HIPBLAS_OP_T : HIPBLAS_OP_N;
    return hipblasSgemm(
               fallback_blas, oa, ob, m, n, k, &alpha,
               static_cast<const float*>(A), lda,
               static_cast<const float*>(B), ldb,
               &beta, static_cast<float*>(C), ldc) == HIPBLAS_STATUS_SUCCESS;
}

inline bool gemm_f16_f16_acc32(hipblasHandle_t fallback_blas, hipStream_t stream,
                               bool ta, bool tb, int m, int n, int k,
                               float alpha,
                               const void* A, int lda, long long sa,
                               const void* B, int ldb, long long sb,
                               float beta,
                               void* C, int ldc, long long sc,
                               int batch = 1) {
#if defined(TKN_HAVE_HIPBLASLT) && TKN_HAVE_HIPBLASLT
    if (runner().gemm(ta, tb, m, n, k, alpha,
                      A, HIP_R_16F, lda, sa,
                      B, HIP_R_16F, ldb, sb,
                      beta, C, HIP_R_16F, ldc, sc, batch, stream)) {
        return true;
    }
#endif
    if (!fallback_blas) return false;
    hipblasSetStream(fallback_blas, stream);
    const hipblasOperation_t oa = ta ? HIPBLAS_OP_T : HIPBLAS_OP_N;
    const hipblasOperation_t ob = tb ? HIPBLAS_OP_T : HIPBLAS_OP_N;
    hipblasStatus_t st;
    if (batch > 1) {
        st = hipblasGemmStridedBatchedEx(
            fallback_blas, oa, ob, m, n, k, &alpha,
            A, HIP_R_16F, lda, sa,
            B, HIP_R_16F, ldb, sb,
            &beta, C, HIP_R_16F, ldc, sc,
            batch, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
    } else {
        st = hipblasGemmEx(
            fallback_blas, oa, ob, m, n, k, &alpha,
            A, HIP_R_16F, lda,
            B, HIP_R_16F, ldb,
            &beta, C, HIP_R_16F, ldc,
            HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
    }
    return st == HIPBLAS_STATUS_SUCCESS;
}

inline bool gemm_bf16_bf16_acc32_on(LtRunner* custom_lt, hipblasHandle_t fallback_blas, hipStream_t stream,
                                    bool ta, bool tb, int m, int n, int k,
                                    float alpha,
                                    const void* A, int lda, long long sa,
                                    const void* B, int ldb, long long sb,
                                    float beta,
                                    void* C, int ldc, long long sc,
                                    int batch = 1) {
#if defined(TKN_HAVE_HIPBLASLT) && TKN_HAVE_HIPBLASLT
    LtRunner& r = custom_lt ? *custom_lt : runner();
    if (r.gemm(ta, tb, m, n, k, alpha,
               A, HIP_R_16BF, lda, sa,
               B, HIP_R_16BF, ldb, sb,
               beta, C, HIP_R_16BF, ldc, sc, batch, stream)) {
        return true;
    }
#else
    (void)custom_lt;
#endif
    if (!fallback_blas) return false;
    hipblasSetStream(fallback_blas, stream);
    const hipblasOperation_t oa = ta ? HIPBLAS_OP_T : HIPBLAS_OP_N;
    const hipblasOperation_t ob = tb ? HIPBLAS_OP_T : HIPBLAS_OP_N;
    hipblasStatus_t st;
    if (batch > 1) {
        st = hipblasGemmStridedBatchedEx(
            fallback_blas, oa, ob, m, n, k, &alpha,
            A, HIP_R_16BF, lda, sa,
            B, HIP_R_16BF, ldb, sb,
            &beta, C, HIP_R_16BF, ldc, sc,
            batch, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
    } else {
        st = hipblasGemmEx(
            fallback_blas, oa, ob, m, n, k, &alpha,
            A, HIP_R_16BF, lda,
            B, HIP_R_16BF, ldb,
            &beta, C, HIP_R_16BF, ldc,
            HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
    }
    return st == HIPBLAS_STATUS_SUCCESS;
}

inline bool gemm_bf16_bf16_acc32(hipblasHandle_t fallback_blas, hipStream_t stream,
                                 bool ta, bool tb, int m, int n, int k,
                                 float alpha,
                                 const void* A, int lda, long long sa,
                                 const void* B, int ldb, long long sb,
                                 float beta,
                                 void* C, int ldc, long long sc,
                                 int batch = 1) {
    return gemm_bf16_bf16_acc32_on(nullptr, fallback_blas, stream, ta, tb, m, n, k,
                                   alpha, A, lda, sa, B, ldb, sb, beta, C, ldc, sc, batch);
}

inline bool gemm_bf16_bf16_acc32_vision(hipblasHandle_t fallback_blas, hipStream_t stream,
                                        bool ta, bool tb, int m, int n, int k,
                                        float alpha,
                                        const void* A, int lda, long long sa,
                                        const void* B, int ldb, long long sb,
                                        float beta,
                                        void* C, int ldc, long long sc,
                                        int batch = 1) {
#if defined(TKN_HAVE_HIPBLASLT) && TKN_HAVE_HIPBLASLT
    return gemm_bf16_bf16_acc32_on(&runner_vision(), fallback_blas, stream, ta, tb, m, n, k,
                                   alpha, A, lda, sa, B, ldb, sb, beta, C, ldc, sc, batch);
#else
    return gemm_bf16_bf16_acc32_on(nullptr, fallback_blas, stream, ta, tb, m, n, k,
                                   alpha, A, lda, sa, B, ldb, sb, beta, C, ldc, sc, batch);
#endif
}

}  // namespace tkn_lt
