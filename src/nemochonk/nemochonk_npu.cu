// src/nemochonk/nemochonk_npu.cu - XDNA2 NPU hybrid GPU+NPU prefill bridge for NemoChonk.
//
// Reuses talus::npu::NpuGemm (zero build-time XRT dependency via dlopen) and npu_stage.cu
// v8bfp16ebs8 staging kernels, supporting Q8_0, Q4_0, Q5_0, Q6_0, and BF16 weights.

#include "talus_nemochonk_kernels.h"
#include "npu_gemm.hpp"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace talus::npu {
void LaunchEncodeActivationsBF16(const std::uint16_t* x_bf16, std::size_t ldx,
                                 std::uint32_t tokens, std::uint32_t valid_tokens,
                                 std::uint32_t k_slice, std::uint32_t k_offset,
                                 std::uint32_t k_valid, void* dst, hipStream_t stream);
void LaunchEncodeWeightsQ8(const void* w_q8_0, std::uint32_t k_total, std::uint32_t row0,
                           std::uint32_t cols, std::uint32_t valid_cols, std::uint32_t k_slice,
                           std::uint32_t k_offset, std::uint32_t k_valid, void* dst,
                           std::uint32_t tile_n, hipStream_t stream);
void LaunchEncodeWeightsBF16(const std::uint16_t* w_bf16, std::uint32_t k_total, std::uint32_t row0,
                             std::uint32_t cols, std::uint32_t valid_cols, std::uint32_t k_slice,
                             std::uint32_t k_offset, std::uint32_t k_valid, void* dst,
                             std::uint32_t tile_n, hipStream_t stream);
void LaunchDecodeOutput(const void* src, float* out, std::uint32_t tokens,
                        std::uint32_t valid_tokens, std::uint32_t cols, std::size_t out_pitch,
                        std::uint32_t col0, bool accumulate, std::uint32_t valid_cols,
                        std::uint32_t tile_n, hipStream_t stream);
void LaunchDecodeOutputChecked(const void* src, float* out, std::uint32_t tokens,
                               std::uint32_t valid_tokens, std::uint32_t cols, std::size_t out_pitch,
                               std::uint32_t col0, bool accumulate, std::uint32_t valid_cols,
                               std::uint32_t tile_n, std::int32_t* bad_info, hipStream_t stream);
}  // namespace talus::npu

namespace {

constexpr uint32_t kTileN = 128;
constexpr size_t kBytesPer8 = 9;

inline hipStream_t S(void* stream) { return reinterpret_cast<hipStream_t>(stream); }

struct __attribute__((packed)) block_q4_0 {
    __half d;
    uint8_t qs[16];
};
struct __attribute__((packed)) block_q5_0 {
    __half d;
    uint8_t qh[4];
    uint8_t qs[16];
};
struct __attribute__((packed)) block_q6_0 {
    __half d;
    uint8_t qh[8];
    uint8_t qs[16];
};

__device__ __forceinline__ uint16_t f32_to_bf16_rn(float v) {
    uint32_t u = __float_as_uint(v);
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

__global__ void __launch_bounds__(256) k_npu_f32_to_bf16(
    const float* __restrict__ src, uint16_t* __restrict__ dst, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = f32_to_bf16_rn(src[i]);
}

__global__ void __launch_bounds__(256) k_npu_relu2_f32_to_bf16(
    const float* __restrict__ src, uint16_t* __restrict__ dst, int64_t n, float limit) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = src[i];
        v = fminf(fmaxf(v, 0.0f), limit);
        dst[i] = f32_to_bf16_rn(v * v);
    }
}

__global__ void __launch_bounds__(256) k_npu_dequant_q8_0_packed_slice_bf16(
    const void* __restrict__ W, int n_out_total, uint16_t* __restrict__ dst,
    int nb_total, int row0, int valid_cols, int kb0, int nb_slice) {
    const int64_t ib_local = static_cast<int64_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int64_t total = static_cast<int64_t>(valid_cols) * nb_slice;
    if (ib_local >= total) return;
    const int r = static_cast<int>(ib_local / nb_slice);
    const int kb = static_cast<int>(ib_local - static_cast<int64_t>(r) * nb_slice);
    const auto* qs = static_cast<const int8_t*>(W);
    const auto* dpl = reinterpret_cast<const __half*>(
        qs + static_cast<size_t>(n_out_total) * (static_cast<size_t>(nb_total) * 32));
    const size_t bidx = static_cast<size_t>(row0 + r) * nb_total + (kb0 + kb);
    const float d = __half2float(dpl[bidx]);
    dst[ib_local * 32 + lane] = f32_to_bf16_rn(d * static_cast<float>(qs[bidx * 32 + lane]));
}

__global__ void __launch_bounds__(256) k_npu_dequant_q4_0_slice_bf16(
    const block_q4_0* __restrict__ W, uint16_t* __restrict__ dst,
    int nb_total, int row0, int valid_cols, int kb0, int nb_slice) {
    const int64_t ib_local = static_cast<int64_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int64_t total = static_cast<int64_t>(valid_cols) * nb_slice;
    if (ib_local >= total) return;
    const int r = static_cast<int>(ib_local / nb_slice);
    const int kb = static_cast<int>(ib_local - static_cast<int64_t>(r) * nb_slice);
    const block_q4_0* b = W + static_cast<size_t>(row0 + r) * nb_total + (kb0 + kb);
    const float d = __half2float(b->d);
    const uint8_t byte = b->qs[lane & 15];
    const int q = (lane < 16) ? (byte & 0x0Fu) : (byte >> 4);
    dst[ib_local * 32 + lane] = f32_to_bf16_rn(d * static_cast<float>(q - 8));
}

__global__ void __launch_bounds__(256) k_npu_dequant_q5_0_slice_bf16(
    const block_q5_0* __restrict__ W, uint16_t* __restrict__ dst,
    int nb_total, int row0, int valid_cols, int kb0, int nb_slice) {
    const int64_t ib_local = static_cast<int64_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int64_t total = static_cast<int64_t>(valid_cols) * nb_slice;
    if (ib_local >= total) return;
    const int r = static_cast<int>(ib_local / nb_slice);
    const int kb = static_cast<int>(ib_local - static_cast<int64_t>(r) * nb_slice);
    const block_q5_0* b = W + static_cast<size_t>(row0 + r) * nb_total + (kb0 + kb);
    const float d = __half2float(b->d);
    const uint8_t byte = b->qs[lane & 15];
    const int lo = (lane < 16) ? (byte & 0x0Fu) : (byte >> 4);
    const uint32_t qh = static_cast<uint32_t>(b->qh[0]) | (static_cast<uint32_t>(b->qh[1]) << 8)
                      | (static_cast<uint32_t>(b->qh[2]) << 16) | (static_cast<uint32_t>(b->qh[3]) << 24);
    const int hi = static_cast<int>((qh >> lane) & 1u);
    dst[ib_local * 32 + lane] = f32_to_bf16_rn(d * static_cast<float>((lo | (hi << 4)) - 16));
}

__global__ void __launch_bounds__(256) k_npu_dequant_q6_0_slice_bf16(
    const block_q6_0* __restrict__ W, uint16_t* __restrict__ dst,
    int nb_total, int row0, int valid_cols, int kb0, int nb_slice) {
    const int64_t ib_local = static_cast<int64_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int64_t total = static_cast<int64_t>(valid_cols) * nb_slice;
    if (ib_local >= total) return;
    const int r = static_cast<int>(ib_local / nb_slice);
    const int kb = static_cast<int>(ib_local - static_cast<int64_t>(r) * nb_slice);
    const block_q6_0* b = W + static_cast<size_t>(row0 + r) * nb_total + (kb0 + kb);
    const float d = __half2float(b->d);
    const uint8_t byte = b->qs[lane & 15];
    const int lo = (lane < 16) ? (byte & 0x0Fu) : (byte >> 4);
    const int hi = (b->qh[lane >> 2] >> ((lane & 3) * 2)) & 3;
    dst[ib_local * 32 + lane] = f32_to_bf16_rn(d * static_cast<float>((lo | (hi << 4)) - 32));
}

struct TknNpuCtx {
    std::unique_ptr<talus::npu::NpuGemm> gemm;
    // Reusable GPU scratch for BF16 activation/weight staging and chained relu2 decode
    uint16_t* d_bf16_scratch{nullptr};
    size_t bf16_scratch_elems{0};
    float* d_f32_scratch{nullptr};
    size_t f32_scratch_elems{0};
    int32_t* h_bad_info{nullptr};
    int32_t* d_bad_info{nullptr};
    uint32_t last_valid_tokens{0};
    bool async_chunk{false};
    bool force_sync_ops{false};

    ~TknNpuCtx() {
        if (d_bf16_scratch) (void)hipFree(d_bf16_scratch);
        if (d_f32_scratch) (void)hipFree(d_f32_scratch);
        if (h_bad_info) (void)hipHostFree(h_bad_info);
    }

    bool ensure_bad_info() {
        if (d_bad_info && h_bad_info) return true;
        void* h = nullptr;
        void* d = nullptr;
        if (hipHostMalloc(&h, 32, hipHostMallocMapped | hipHostMallocCoherent) != hipSuccess) {
            if (hipHostMalloc(&h, 32, hipHostMallocMapped) != hipSuccess) return false;
        }
        if (hipHostGetDevicePointer(&d, h, 0) != hipSuccess) {
            (void)hipHostFree(h);
            return false;
        }
        std::memset(h, 0, 32);
        h_bad_info = static_cast<int32_t*>(h);
        d_bad_info = static_cast<int32_t*>(d);
        return true;
    }

    bool ensure_bf16(size_t elems) {
        if (elems <= bf16_scratch_elems && d_bf16_scratch) return true;
        // Pre-size >= 2048 * 4096 so async chunks never reallocate mid-chunk.
        const size_t alloc = (elems > (2048ULL * 4096ULL)) ? elems : (2048ULL * 4096ULL);
        if (d_bf16_scratch) (void)hipFree(d_bf16_scratch);
        d_bf16_scratch = nullptr;
        bf16_scratch_elems = 0;
        if (hipMalloc(&d_bf16_scratch, alloc * sizeof(uint16_t)) != hipSuccess) return false;
        bf16_scratch_elems = alloc;
        return true;
    }

    bool ensure_f32(size_t elems) {
        if (elems <= f32_scratch_elems && d_f32_scratch) return true;
        const size_t alloc = (elems > (2048ULL * 4096ULL)) ? elems : (2048ULL * 4096ULL);
        if (d_f32_scratch) (void)hipFree(d_f32_scratch);
        d_f32_scratch = nullptr;
        f32_scratch_elems = 0;
        if (hipMalloc(&d_f32_scratch, alloc * sizeof(float)) != hipSuccess) return false;
        f32_scratch_elems = alloc;
        return true;
    }
};

void put_err(char* buf, size_t cap, const std::string& msg) {
    if (buf && cap > 0) std::snprintf(buf, cap, "%s", msg.c_str());
}

}  // namespace

extern "C" {

int tkn_npu_create(const char* npu_dir, void** out_ctx, char* err_buf, size_t err_cap) {
    if (!npu_dir || !out_ctx) {
        put_err(err_buf, err_cap, "tkn_npu_create: null argument");
        return -1;
    }
    *out_ctx = nullptr;
    namespace fs = std::filesystem;
    const fs::path dir(npu_dir);
    const fs::path xclbin = dir / "talus_npu_nemochonk_aie2p.xclbin";
    if (!fs::exists(xclbin)) {
        put_err(err_buf, err_cap, "missing " + xclbin.string());
        return -2;
    }
    struct Shape { uint32_t m, k, n; };
    const Shape shapes[] = {
        {1024, 3072, 1024},
        {512,  3072, 1024},
        {256,  3072, 1024},
        {2048, 3072, 1024},
        {1024, 4096, 1024},
        {512,  4096, 1024},
        {256,  4096, 1024},
        {2048, 4096, 1024},
    };
    std::vector<Shape> avail;
    for (const auto& sh : shapes) {
        const fs::path inst = dir / ("insts_" + std::to_string(sh.m) + "x"
                                     + std::to_string(sh.k) + "x" + std::to_string(sh.n) + ".bin");
        if (fs::exists(inst)) avail.push_back(sh);
    }
    if (avail.empty()) {
        put_err(err_buf, err_cap, "no insts_*x{3072,4096}x1024.bin found in " + dir.string());
        return -3;
    }

    talus::npu::NpuGemm::Config cfg;
    cfg.xclbin = xclbin.string();
    cfg.tokens = avail[0].m;
    cfg.k = avail[0].k;
    cfg.n = avail[0].n;
    cfg.kernel_name = "GEMM_" + std::to_string(cfg.tokens) + "_"
                    + std::to_string(cfg.k) + "_" + std::to_string(cfg.n);
    cfg.insts = (dir / ("insts_" + std::to_string(cfg.tokens) + "x"
                        + std::to_string(cfg.k) + "x" + std::to_string(cfg.n) + ".bin")).string();
    cfg.timeout_ms = 1000;
    if (const char* t = std::getenv("TALUS_NPU_TIMEOUT_MS")) {
        cfg.timeout_ms = static_cast<uint32_t>(std::max(1, std::atoi(t)));
    }
    cfg.isolate = true;
    cfg.keepalive = false;
    if (const char* ka = std::getenv("TALUS_NPU_KEEPALIVE")) {
        if (ka[0] == '1') cfg.keepalive = true;
    }
    cfg.allow_unheld_fclk = true;
    if (const char* v = std::getenv("TALUS_NPU_ISOLATE")) {
        if (v[0] == '0') cfg.isolate = false;
        else if (v[0] == '1') cfg.isolate = true;
    }

    std::string err;
    auto gemm = talus::npu::NpuGemm::Create(cfg, &err);
    if (!gemm) {
        put_err(err_buf, err_cap, err.empty() ? "NpuGemm::Create failed" : err);
        return -4;
    }
    for (size_t i = 1; i < avail.size(); ++i) {
        const auto& sh = avail[i];
        const std::string kname = "GEMM_" + std::to_string(sh.m) + "_"
                                + std::to_string(sh.k) + "_" + std::to_string(sh.n);
        const std::string ipath = (dir / ("insts_" + std::to_string(sh.m) + "x"
                                          + std::to_string(sh.k) + "x" + std::to_string(sh.n) + ".bin")).string();
        std::string rerr;
        if (gemm->RegisterKernel(kname, ipath, sh.m, sh.k, sh.n, &rerr) < 0) {
            std::fprintf(stderr, "talus-nemochonk-npu: warning: register %s failed: %s\n",
                         kname.c_str(), rerr.c_str());
        }
    }

    auto* ctx = new TknNpuCtx();
    ctx->gemm = std::move(gemm);
    *out_ctx = ctx;
    return 0;
}

void tkn_npu_destroy(void* ctx_v) {
    delete static_cast<TknNpuCtx*>(ctx_v);
}

int tkn_npu_healthy(const void* ctx_v) {
    const auto* ctx = static_cast<const TknNpuCtx*>(ctx_v);
    return (ctx && ctx->gemm && ctx->gemm->Healthy()) ? 1 : 0;
}

int tkn_npu_has_shape(const void* ctx_v, int M, int K, int N) {
    const auto* ctx = static_cast<const TknNpuCtx*>(ctx_v);
    if (!ctx || !ctx->gemm) return 0;
    return ctx->gemm->FindKernel(static_cast<uint32_t>(M),
                                 static_cast<uint32_t>(K),
                                 static_cast<uint32_t>(N)) >= 0 ? 1 : 0;
}

void tkn_npu_get_stats(const void* ctx_v, tkn_npu_stats_t* out) {
    if (!out) return;
    std::memset(out, 0, sizeof(*out));
    const auto* ctx = static_cast<const TknNpuCtx*>(ctx_v);
    if (!ctx || !ctx->gemm) return;
    talus_npu_stats_t st{};
    ctx->gemm->Stats(&st);
    out->submits = st.submits;
    out->waits = st.waits;
    out->slices_run = st.slices_run;
    out->encode_us_total = st.encode_us_total;
    out->npu_wait_us_total = st.npu_wait_us_total;
    out->host_wait_us_total = st.host_wait_us_total;
}

int tkn_npu_alloc_a(void* ctx_v, int max_M, int K, int32_t* out_a_id) {
    auto* ctx = static_cast<TknNpuCtx*>(ctx_v);
    if (!ctx || !ctx->gemm || !out_a_id) return -1;
    const size_t bytes = (static_cast<size_t>(max_M) * static_cast<size_t>(K) / 8) * kBytesPer8;
    std::string err;
    const int id = ctx->gemm->NewBuffer(bytes, &err);
    if (id < 0) return -2;
    *out_a_id = id;
    return 0;
}

int tkn_npu_alloc_c(void* ctx_v, int max_M, int N, int32_t* out_c_id) {
    auto* ctx = static_cast<TknNpuCtx*>(ctx_v);
    if (!ctx || !ctx->gemm || !out_c_id) return -1;
    const size_t bytes = (static_cast<size_t>(max_M) * static_cast<size_t>(N) / 8) * kBytesPer8;
    std::string err;
    const int id = ctx->gemm->NewBuffer(bytes, &err);
    if (id < 0) return -2;
    *out_c_id = id;
    return 0;
}

int tkn_npu_encode_weight_slices(
    void* ctx_v, int qtype, const void* W_dev,
    int n_in, int n_out, int k_offset, int k_slice,
    int32_t* out_b_ids, int max_slices, int* out_n_slices, void* stream) {
    auto* ctx = static_cast<TknNpuCtx*>(ctx_v);
    if (!ctx || !ctx->gemm || !W_dev || !out_b_ids || !out_n_slices) return -1;
    constexpr int kN = 1024;
    const int n_slices = (n_out + kN - 1) / kN;
    if (n_slices > max_slices) return -2;
    if ((n_in % 32) != 0 || (k_offset % 32) != 0 || (k_slice % 32) != 0) return -3;
    const int k_valid = std::min(k_slice, n_in - k_offset);
    if (k_valid <= 0) return -4;

    const size_t b_bytes = (static_cast<size_t>(k_slice) * kN / 8) * kBytesPer8;
    const int nb_total = n_in / 32;
    const int kb0 = k_offset / 32;
    const int nb_slice = k_valid / 32;

    for (int sl = 0; sl < n_slices; ++sl) {
        const int row0 = sl * kN;
        const int valid_cols = std::min(kN, n_out - row0);
        std::string err;
        const int bid = ctx->gemm->NewBuffer(b_bytes, &err);
        if (bid < 0) return -5;
        void* dst = ctx->gemm->Staged(bid);

        if (qtype == TKN_QTYPE_Q8_0) {
            talus::npu::LaunchEncodeWeightsQ8(
                W_dev, static_cast<uint32_t>(n_in), static_cast<uint32_t>(row0),
                kN, static_cast<uint32_t>(valid_cols),
                static_cast<uint32_t>(k_slice), static_cast<uint32_t>(k_offset),
                static_cast<uint32_t>(k_valid), dst, kTileN, S(stream));
        } else if (qtype == TKN_QTYPE_BF16) {
            talus::npu::LaunchEncodeWeightsBF16(
                static_cast<const uint16_t*>(W_dev), static_cast<uint32_t>(n_in),
                static_cast<uint32_t>(row0), kN, static_cast<uint32_t>(valid_cols),
                static_cast<uint32_t>(k_slice), static_cast<uint32_t>(k_offset),
                static_cast<uint32_t>(k_valid), dst, kTileN, S(stream));
        } else if (qtype == TKN_QTYPE_Q8_0_PACKED || qtype == TKN_QTYPE_Q4_0
                   || qtype == TKN_QTYPE_Q5_0 || qtype == TKN_QTYPE_Q6_0) {
            const size_t slice_elems = static_cast<size_t>(valid_cols) * static_cast<size_t>(k_valid);
            if (!ctx->ensure_bf16(slice_elems)) return -6;
            const int64_t blks = static_cast<int64_t>(valid_cols) * nb_slice;
            const dim3 grid(static_cast<unsigned>((blks + 7) / 8));
            if (qtype == TKN_QTYPE_Q8_0_PACKED) {
                k_npu_dequant_q8_0_packed_slice_bf16<<<grid, 256, 0, S(stream)>>>(
                    W_dev, n_out, ctx->d_bf16_scratch,
                    nb_total, row0, valid_cols, kb0, nb_slice);
            } else if (qtype == TKN_QTYPE_Q4_0) {
                k_npu_dequant_q4_0_slice_bf16<<<grid, 256, 0, S(stream)>>>(
                    static_cast<const block_q4_0*>(W_dev), ctx->d_bf16_scratch,
                    nb_total, row0, valid_cols, kb0, nb_slice);
            } else if (qtype == TKN_QTYPE_Q5_0) {
                k_npu_dequant_q5_0_slice_bf16<<<grid, 256, 0, S(stream)>>>(
                    static_cast<const block_q5_0*>(W_dev), ctx->d_bf16_scratch,
                    nb_total, row0, valid_cols, kb0, nb_slice);
            } else {
                k_npu_dequant_q6_0_slice_bf16<<<grid, 256, 0, S(stream)>>>(
                    static_cast<const block_q6_0*>(W_dev), ctx->d_bf16_scratch,
                    nb_total, row0, valid_cols, kb0, nb_slice);
            }
            talus::npu::LaunchEncodeWeightsBF16(
                ctx->d_bf16_scratch, static_cast<uint32_t>(k_valid),
                0u, kN, static_cast<uint32_t>(valid_cols),
                static_cast<uint32_t>(k_slice), 0u,
                static_cast<uint32_t>(k_valid), dst, kTileN, S(stream));
        } else {
            return -7;
        }
        if (hipStreamSynchronize(S(stream)) != hipSuccess) return -8;
        ctx->gemm->FinalizeWeights(bid);
        out_b_ids[sl] = bid;
    }
    *out_n_slices = n_slices;
    return 0;
}

int tkn_npu_submit_f32(
    void* ctx_v, const float* x_f32, int T, int pad_M, int K, int N_slice,
    int32_t a_id, const int32_t* b_ids, const int32_t* c_ids, int n_slices,
    void* ready_stream) {
    auto* ctx = static_cast<TknNpuCtx*>(ctx_v);
    if (!ctx || !ctx->gemm || !x_f32 || !b_ids || !c_ids || n_slices <= 0) return -1;
    if (!ctx->gemm->Healthy()) return -6;
    const int kid = ctx->gemm->FindKernel(
        static_cast<uint32_t>(pad_M), static_cast<uint32_t>(K), static_cast<uint32_t>(N_slice));
    if (kid < 0) return -2;

    const int64_t n_elems = static_cast<int64_t>(T) * K;
    if (!ctx->ensure_bf16(static_cast<size_t>(n_elems))) return -3;
    k_npu_f32_to_bf16<<<static_cast<unsigned>((n_elems + 255) / 256), 256, 0, S(ready_stream)>>>(
        x_f32, ctx->d_bf16_scratch, n_elems);
    talus::npu::LaunchEncodeActivationsBF16(
        ctx->d_bf16_scratch, static_cast<size_t>(K),
        static_cast<uint32_t>(pad_M), static_cast<uint32_t>(T),
        static_cast<uint32_t>(K), 0u, static_cast<uint32_t>(K),
        ctx->gemm->Staged(a_id), S(ready_stream));

    ctx->last_valid_tokens = static_cast<uint32_t>(T);
    if (!ctx->gemm->SubmitKernel(kid, S(ready_stream), a_id, b_ids, c_ids, n_slices, ctx->last_valid_tokens)) return -4;
    return 0;
}

int tkn_npu_submit_reuse_a(
    void* ctx_v, int pad_M, int K, int N_slice,
    int32_t a_id, const int32_t* b_ids, const int32_t* c_ids, int n_slices,
    void* ready_stream) {
    auto* ctx = static_cast<TknNpuCtx*>(ctx_v);
    if (!ctx || !ctx->gemm || !b_ids || !c_ids || n_slices <= 0) return -1;
    if (!ctx->gemm->Healthy()) return -6;
    const int kid = ctx->gemm->FindKernel(
        static_cast<uint32_t>(pad_M), static_cast<uint32_t>(K), static_cast<uint32_t>(N_slice));
    if (kid < 0) return -2;
    if (!ctx->gemm->SubmitKernel(kid, S(ready_stream), a_id, b_ids, c_ids, n_slices, ctx->last_valid_tokens)) return -3;
    return 0;
}

int tkn_npu_wait(void* ctx_v, void* consumer_stream) {
    auto* ctx = static_cast<TknNpuCtx*>(ctx_v);
    if (!ctx || !ctx->gemm) return -1;
    // In async chunk mode, enqueue GPU-side hipStreamWaitValue32 so CPU and GPU never drain
    // between layers; chunk health and corruption flags are verified once after chunk sync.
    if (ctx->async_chunk && consumer_stream != nullptr) {
        return ctx->gemm->Wait(S(consumer_stream)) ? 0 : -2;
    }
    return ctx->gemm->Wait(nullptr) ? 0 : -2;
}

int tkn_npu_decode_slices_f32(
    void* ctx_v, const int32_t* c_ids, int n_slices,
    int pad_M, int T, int N_slice, int n_out,
    float* out_f32, int accumulate, void* stream) {
    auto* ctx = static_cast<TknNpuCtx*>(ctx_v);
    if (!ctx || !ctx->gemm || !c_ids || !out_f32 || n_slices <= 0) return -1;
    if (!ctx->gemm->Healthy()) return -6;
    int32_t* bad_d = ctx->ensure_bad_info() ? ctx->d_bad_info : nullptr;
    if (bad_d && !ctx->async_chunk) std::memset(ctx->h_bad_info, 0, 32);
    for (int sl = 0; sl < n_slices; ++sl) {
        const int col0 = sl * N_slice;
        const int valid_cols = std::min(N_slice, n_out - col0);
        if (valid_cols <= 0) break;
        talus::npu::LaunchDecodeOutputChecked(
            ctx->gemm->Staged(c_ids[sl]), out_f32,
            static_cast<uint32_t>(pad_M), static_cast<uint32_t>(T),
            static_cast<uint32_t>(N_slice), static_cast<size_t>(n_out),
            static_cast<uint32_t>(col0), accumulate != 0,
            static_cast<uint32_t>(valid_cols), kTileN, bad_d, S(stream));
    }
    if (bad_d && !ctx->async_chunk) {
        if (hipStreamSynchronize(S(stream)) != hipSuccess) return -8;
        if (ctx->h_bad_info[0] != 0) {
            const uint32_t w0 = static_cast<uint32_t>(ctx->h_bad_info[4]);
            const uint32_t w1 = static_cast<uint32_t>(ctx->h_bad_info[5]);
            const uint32_t b8 = static_cast<uint32_t>(ctx->h_bad_info[6]);
            std::fprintf(stderr,
                         "talus-nemochonk-npu: corrupted NPU output (row=%d, col=%d, exp=%d, count=%d, T=%d, pad_M=%d, out=%d, bytes=%02x %02x %02x %02x %02x %02x %02x %02x %02x) -> falling back to GPU\n",
                         ctx->h_bad_info[1], ctx->h_bad_info[2], ctx->h_bad_info[3], ctx->h_bad_info[0],
                         T, pad_M, n_out,
                         w0 & 0xFFu, (w0 >> 8) & 0xFFu, (w0 >> 16) & 0xFFu, (w0 >> 24) & 0xFFu,
                         w1 & 0xFFu, (w1 >> 8) & 0xFFu, (w1 >> 16) & 0xFFu, (w1 >> 24) & 0xFFu,
                         b8 & 0xFFu);
            return -7;
        }
    }
    return 0;
}

int tkn_npu_chain_relu2_submit(
    void* ctx_v, const int32_t* prev_c_ids, int n_prev_slices, float relu_limit,
    int T, int pad_M, int K, int N_slice,
    int32_t a_id, const int32_t* b_ids, const int32_t* c_ids, int n_slices,
    void* ready_stream) {
    auto* ctx = static_cast<TknNpuCtx*>(ctx_v);
    if (!ctx || !ctx->gemm || !prev_c_ids || !b_ids || !c_ids || n_prev_slices <= 0 || n_slices <= 0) return -1;
    if (!ctx->gemm->Healthy()) return -6;
    const int kid = ctx->gemm->FindKernel(
        static_cast<uint32_t>(pad_M), static_cast<uint32_t>(K), static_cast<uint32_t>(N_slice));
    if (kid < 0) return -2;

    const int64_t n_elems = static_cast<int64_t>(T) * K;
    if (!ctx->ensure_f32(static_cast<size_t>(n_elems))) return -3;
    if (!ctx->ensure_bf16(static_cast<size_t>(n_elems))) return -4;

    // Decode all previous C slices into contiguous F32 [T, K]
    int32_t* bad_d = ctx->ensure_bad_info() ? ctx->d_bad_info : nullptr;
    if (bad_d && !ctx->async_chunk) std::memset(ctx->h_bad_info, 0, 32);
    for (int sl = 0; sl < n_prev_slices; ++sl) {
        const int col0 = sl * N_slice;
        const int valid_cols = std::min(N_slice, K - col0);
        if (valid_cols <= 0) break;
        talus::npu::LaunchDecodeOutputChecked(
            ctx->gemm->Staged(prev_c_ids[sl]), ctx->d_f32_scratch,
            static_cast<uint32_t>(pad_M), static_cast<uint32_t>(T),
            static_cast<uint32_t>(N_slice), static_cast<size_t>(K),
            static_cast<uint32_t>(col0), false,
            static_cast<uint32_t>(valid_cols), kTileN, bad_d, S(ready_stream));
    }
    if (bad_d && !ctx->async_chunk) {
        if (hipStreamSynchronize(S(ready_stream)) != hipSuccess) return -8;
        if (ctx->h_bad_info[0] != 0) {
            const uint32_t w0 = static_cast<uint32_t>(ctx->h_bad_info[4]);
            const uint32_t w1 = static_cast<uint32_t>(ctx->h_bad_info[5]);
            const uint32_t b8 = static_cast<uint32_t>(ctx->h_bad_info[6]);
            std::fprintf(stderr,
                         "talus-nemochonk-npu: corrupted NPU chain output (row=%d, col=%d, exp=%d, count=%d, T=%d, pad_M=%d, K=%d, bytes=%02x %02x %02x %02x %02x %02x %02x %02x %02x) -> falling back to GPU\n",
                         ctx->h_bad_info[1], ctx->h_bad_info[2], ctx->h_bad_info[3], ctx->h_bad_info[0],
                         T, pad_M, K,
                         w0 & 0xFFu, (w0 >> 8) & 0xFFu, (w0 >> 16) & 0xFFu, (w0 >> 24) & 0xFFu,
                         w1 & 0xFFu, (w1 >> 8) & 0xFFu, (w1 >> 16) & 0xFFu, (w1 >> 24) & 0xFFu,
                         b8 & 0xFFu);
            return -7;
        }
    }
    // Fused relu_clamp_sqr + F32 -> BF16
    k_npu_relu2_f32_to_bf16<<<static_cast<unsigned>((n_elems + 255) / 256), 256, 0, S(ready_stream)>>>(
        ctx->d_f32_scratch, ctx->d_bf16_scratch, n_elems, relu_limit);
    // Encode BF16 -> A tile stream
    talus::npu::LaunchEncodeActivationsBF16(
        ctx->d_bf16_scratch, static_cast<size_t>(K),
        static_cast<uint32_t>(pad_M), static_cast<uint32_t>(T),
        static_cast<uint32_t>(K), 0u, static_cast<uint32_t>(K),
        ctx->gemm->Staged(a_id), S(ready_stream));

    ctx->last_valid_tokens = static_cast<uint32_t>(T);
    if (!ctx->gemm->SubmitKernel(kid, S(ready_stream), a_id, b_ids, c_ids, n_slices, ctx->last_valid_tokens)) return -5;
    return 0;
}

int tkn_npu_begin_chunk_check(void* ctx_v) {
    auto* ctx = static_cast<TknNpuCtx*>(ctx_v);
    if (!ctx || !ctx->gemm) return -1;
    if (ctx->ensure_bad_info()) {
        std::memset(ctx->h_bad_info, 0, 32);
    }
    static const bool sync_ops = []() {
        const char* v = std::getenv("TALUS_NPU_SYNC_OPS");
        return v && v[0] != '\0' && std::atoi(v) != 0;
    }();
    ctx->async_chunk = !sync_ops;
    return 0;
}

int tkn_npu_end_chunk_check(void* ctx_v) {
    auto* ctx = static_cast<TknNpuCtx*>(ctx_v);
    if (!ctx || !ctx->gemm) return 0;
    const bool was_async = ctx->async_chunk;
    ctx->async_chunk = false;
    if (!was_async) return 0;
    if (!ctx->gemm->Healthy()) {
        std::fprintf(stderr, "talus-nemochonk-npu: NPU became unhealthy during async chunk\n");
        return -6;
    }
    if (ctx->h_bad_info && ctx->h_bad_info[0] != 0) {
        const uint32_t w0 = static_cast<uint32_t>(ctx->h_bad_info[4]);
        const uint32_t w1 = static_cast<uint32_t>(ctx->h_bad_info[5]);
        const uint32_t b8 = static_cast<uint32_t>(ctx->h_bad_info[6]);
        std::fprintf(stderr,
                     "talus-nemochonk-npu: corrupted NPU async chunk output (row=%d, col=%d, exp=%d, count=%d, bytes=%02x %02x %02x %02x %02x %02x %02x %02x %02x)\n",
                     ctx->h_bad_info[1], ctx->h_bad_info[2], ctx->h_bad_info[3], ctx->h_bad_info[0],
                     w0 & 0xFFu, (w0 >> 8) & 0xFFu, (w0 >> 16) & 0xFFu, (w0 >> 24) & 0xFFu,
                     w1 & 0xFFu, (w1 >> 8) & 0xFFu, (w1 >> 16) & 0xFFu, (w1 >> 24) & 0xFFu,
                     b8 & 0xFFu);
        return -7;
    }
    return 0;
}

}  // extern "C"
