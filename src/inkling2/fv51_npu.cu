// src/inkling2/fv51_npu.cu - Low-memory XDNA2 NPU hybrid GPU+NPU prefill bridge for Neutrino-2 (FV51MAC1).
//
// Reuses talus::npu::NpuGemm (dlopen libxrt_coreutil.so.2, zero build-time XRT dependency)
// and src/npu/npu_stage.cu v8bfp16ebs8 staging kernels.
//
// Memory discipline:
//   - Attention static weights (og_proj, optional o_proj): FinalizeWeights frees the GPU mirror,
//     so strictly 1x RAM (~143 MB for all 18 layers of og_proj, +127 MB for 2-slice o_proj).
//   - MoE streaming ring buffer: ZERO static MoE weight cache! A tiny 2-slot double-buffered ring
//     (~28 MB BFP16 BOs + 6.3 MB FP16 scratch) streams heavy experts through XDNA2 concurrently
//     with GPU k_fv51_moe_wmma running the remaining experts.

#include "talus_inkling2_kernels.h"
#include "npu/npu_gemm.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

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
void LaunchEncodeActivationsF16(const std::uint16_t* x_f16, std::size_t ldx,
                                std::uint32_t tokens, std::uint32_t valid_tokens,
                                std::uint32_t k_slice, std::uint32_t k_offset,
                                std::uint32_t k_valid, void* dst, hipStream_t stream);
void LaunchEncodeActivationsF16Indexed(const std::uint16_t* x_f16, std::size_t ldx,
                                       const std::int32_t* row_indices,
                                       std::uint32_t tokens, std::uint32_t valid_tokens,
                                       std::uint32_t k_slice, std::uint32_t k_offset,
                                       std::uint32_t k_valid, void* dst, hipStream_t stream);
void LaunchEncodeWeightsF16(const std::uint16_t* w_f16, std::uint32_t k_total, std::uint32_t row0,
                            std::uint32_t cols, std::uint32_t valid_cols, std::uint32_t k_slice,
                            std::uint32_t k_offset, std::uint32_t k_valid, void* dst,
                            std::uint32_t tile_n, hipStream_t stream);
void LaunchDecodeOutput(const void* src, float* out, std::uint32_t tokens,
                        std::uint32_t valid_tokens, std::uint32_t cols, std::size_t out_pitch,
                        std::uint32_t col0, bool accumulate, std::uint32_t valid_cols,
                        std::uint32_t tile_n, hipStream_t stream);
}  // namespace talus::npu

namespace {

constexpr uint32_t kTileN = 128;
constexpr uint32_t kSliceN = 1024;
constexpr uint32_t kTileRowsC = 512;
constexpr size_t kBytesPer8 = 9;
constexpr int kMaxOpSlots = 2;       // 0 = og_proj, 1 = o_proj
constexpr int kMaxAttnSlices = 3;
constexpr int kMoeRingSlots = 3;
constexpr int kMoeSlices = 2;        // 2x1024 = 2048 cols on NPU; GPU runs trailing 256 cols!
constexpr uint32_t kMaxAttnM = 2048;
constexpr uint32_t kMaxAttnK = 3072;
constexpr uint32_t kMaxMoeM = 512;
constexpr uint32_t kMaxMoeK = 2304;

inline hipStream_t S(void* stream) { return reinterpret_cast<hipStream_t>(stream); }

void put_err(char* buf, size_t cap, const std::string& msg) {
    if (buf && cap > 0) std::snprintf(buf, cap, "%s", msg.c_str());
}

// Decode one NPU v8bfp16ebs8 C slice and weighted-scatter-accumulate via atomicAdd into
// moe_out[exp_tok_idx[row] * 2304 + col0 + col + i]. Matches NpuDecodeOutputKernel bit-for-bit.
__global__ void __launch_bounds__(256) k_fv51_npu_decode_moe_scatter_f32(
    const uint8_t* __restrict__ in,
    const int32_t* __restrict__ exp_tok_idx,
    const float* __restrict__ exp_weights,
    float* __restrict__ moe_out,
    uint32_t grid_tokens,
    uint32_t valid_tokens,
    uint32_t cols,
    uint32_t col0,
    uint32_t valid_cols,
    uint32_t tile_rows_c,
    uint32_t tile_n) {
    const size_t g = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (g >= static_cast<size_t>(grid_tokens) * cols / 8u) return;

    const uint32_t groups_per_tile = tile_rows_c * tile_n / 8u;
    const size_t tile = g / groups_per_tile;
    const uint32_t gi = static_cast<uint32_t>(g % groups_per_tile);
    const uint32_t tiles_n = cols / tile_n;
    const uint32_t tile_row = static_cast<uint32_t>(tile / tiles_n);
    const uint32_t tile_col = static_cast<uint32_t>(tile % tiles_n);
    const uint32_t rib = gi & 7u;
    const uint32_t bc = (gi >> 3) & 1u;
    const uint32_t br = (gi >> 4) & 1u;
    const uint32_t blocks_n = tile_n >> 4;
    const uint32_t g32 = gi >> 5;
    const uint32_t sc = g32 % blocks_n;
    const uint32_t sr = g32 / blocks_n;
    const uint32_t row = tile_row * tile_rows_c + (sr * 2u + br) * 8u + rib;
    const uint32_t col = tile_col * tile_n + (sc * 2u + bc) * 8u;
    if (row >= valid_tokens || col >= valid_cols) return;

    const uint8_t* p = in + g * 9u;
    const float mult = ldexpf(1.0f, static_cast<int>(p[0]) - 133) * exp_weights[row];
    const int32_t tok = exp_tok_idx[row];
    float* dst = moe_out + static_cast<size_t>(tok) * 2304u + col0 + col;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        atomicAdd(&dst[i], static_cast<float>(static_cast<int8_t>(p[1 + i])) * mult);
    }
}

void launch_decode_moe_scatter(const void* src,
                               const int32_t* exp_tok_idx,
                               const float* exp_weights,
                               float* moe_out,
                               uint32_t pad_M,
                               uint32_t valid_tokens,
                               uint32_t col0,
                               uint32_t valid_cols,
                               hipStream_t stream) {
    const uint32_t tile_rows_c = std::min<uint32_t>(pad_M, kTileRowsC);
    const uint32_t grid_tokens = std::min(pad_M, ((valid_tokens + tile_rows_c - 1u) / tile_rows_c) * tile_rows_c);
    const size_t groups = static_cast<size_t>(grid_tokens) * kSliceN / 8u;
    const unsigned blocks = static_cast<unsigned>((groups + 255u) / 256u);
    hipLaunchKernelGGL(
        k_fv51_npu_decode_moe_scatter_f32, dim3(blocks), dim3(256), 0, stream,
        static_cast<const uint8_t*>(src), exp_tok_idx, exp_weights, moe_out,
        grid_tokens, valid_tokens, kSliceN, col0, valid_cols, tile_rows_c, kTileN);
}

constexpr int kEvPoolSize = 256;

struct TkiFv51NpuCtx {
    std::unique_ptr<talus::npu::NpuGemm> gemm;
    hipStream_t stage_stream{nullptr};
    hipEvent_t ev_pool[kEvPoolSize]{};
    uint32_t ev_cursor{0};
    hipEvent_t last_decode_ev[kMaxOpSlots]{nullptr, nullptr};
    hipEvent_t last_moe_ev{nullptr};

    // Reusable FP16 weight staging scratch (1024 * 3072 * 2 = 6.3 MB)
    uint16_t* d_w_f16{nullptr};
    size_t w_f16_elems{0};

    // Per-op-slot A/C buffers for Attention (allocated lazily on first use)
    int32_t attn_a[kMaxOpSlots]{-1, -1};
    int32_t attn_c[kMaxOpSlots][kMaxAttnSlices]{{-1, -1, -1}, {-1, -1, -1}};
    bool attn_ready[kMaxOpSlots]{false, false};

    // Streaming ring buffers (ZERO static MoE cache! 3 slots x 2 slices = ~24 MB total)
    int32_t moe_a[kMoeRingSlots]{-1, -1, -1};
    int32_t moe_b[kMoeRingSlots][kMoeSlices]{{-1, -1}, {-1, -1}, {-1, -1}};
    int32_t moe_c[kMoeRingSlots][kMoeSlices]{{-1, -1}, {-1, -1}, {-1, -1}};
    bool moe_ring_ready{false};

    ~TkiFv51NpuCtx() {
        if (d_w_f16) (void)hipFree(d_w_f16);
        for (int i = 0; i < kEvPoolSize; ++i) {
            if (ev_pool[i]) (void)hipEventDestroy(ev_pool[i]);
        }
        if (stage_stream) (void)hipStreamDestroy(stage_stream);
    }

    hipEvent_t next_ev() {
        hipEvent_t ev = ev_pool[ev_cursor];
        ev_cursor = (ev_cursor + 1u) & (kEvPoolSize - 1u);
        return ev;
    }

    bool ensure_w_f16(size_t elems) {
        if (d_w_f16 && w_f16_elems >= elems) return true;
        if (d_w_f16) (void)hipFree(d_w_f16);
        d_w_f16 = nullptr;
        w_f16_elems = 0;
        if (hipMalloc(&d_w_f16, elems * sizeof(uint16_t)) != hipSuccess) return false;
        w_f16_elems = elems;
        return true;
    }

    bool ensure_attn_slot(int slot) {
        if (slot < 0 || slot >= kMaxOpSlots) return false;
        if (attn_ready[slot]) return true;
        std::string err;
        const size_t a_bytes = (static_cast<size_t>(kMaxAttnM) * kMaxAttnK / 8u) * kBytesPer8;
        const size_t c_bytes = (static_cast<size_t>(kMaxAttnM) * kSliceN / 8u) * kBytesPer8;
        attn_a[slot] = gemm->NewBuffer(a_bytes, &err);
        if (attn_a[slot] < 0) return false;
        for (int s = 0; s < kMaxAttnSlices; ++s) {
            attn_c[slot][s] = gemm->NewBuffer(c_bytes, &err);
            if (attn_c[slot][s] < 0) return false;
        }
        attn_ready[slot] = true;
        return true;
    }

    bool ensure_moe_ring() {
        if (moe_ring_ready) return true;
        std::string err;
        const size_t a_bytes = (static_cast<size_t>(kMaxMoeM) * kMaxMoeK / 8u) * kBytesPer8;
        const size_t b_bytes = (static_cast<size_t>(kMaxMoeK) * kSliceN / 8u) * kBytesPer8;
        const size_t c_bytes = (static_cast<size_t>(kMaxMoeM) * kSliceN / 8u) * kBytesPer8;
        for (int r = 0; r < kMoeRingSlots; ++r) {
            moe_a[r] = gemm->NewBuffer(a_bytes, &err);
            if (moe_a[r] < 0) return false;
            for (int s = 0; s < kMoeSlices; ++s) {
                moe_b[r][s] = gemm->NewBuffer(b_bytes, &err);
                moe_c[r][s] = gemm->NewBuffer(c_bytes, &err);
                if (moe_b[r][s] < 0 || moe_c[r][s] < 0) return false;
            }
        }
        moe_ring_ready = true;
        return true;
    }

    uint32_t pick_pad_m(uint32_t valid_rows, uint32_t k_dim) const {
        static constexpr uint32_t kCands[] = {64u, 128u, 256u, 512u, 1024u, 2048u};
        for (uint32_t m : kCands) {
            if (m >= valid_rows && gemm->FindKernel(m, k_dim, kSliceN) >= 0) return m;
        }
        return 0u;
    }
};

}  // namespace

extern "C" {

int tki_fv51_npu_create(const char* npu_dir, void** out_ctx, char* err_buf, size_t err_cap) {
    if (!npu_dir || !out_ctx) {
        put_err(err_buf, err_cap, "tki_fv51_npu_create: null argument");
        return -1;
    }
    *out_ctx = nullptr;
    namespace fs = std::filesystem;
    const fs::path dir(npu_dir);
    const fs::path xclbin = dir / "talus_npu_neutrino_aie2p.xclbin";
    if (!fs::exists(xclbin)) {
        put_err(err_buf, err_cap, "missing " + xclbin.string());
        return -2;
    }

    struct Shape { uint32_t m, k, n; };
    const Shape shapes[] = {
        {512,  2304, 1024},
        {256,  2304, 1024},
        {1024, 2304, 1024},
        {2048, 2304, 1024},
        {128,  2304, 1024},
        {64,   2304, 1024},
        {512,  3072, 1024},
        {256,  3072, 1024},
        {1024, 3072, 1024},
        {2048, 3072, 1024},
        {512,  1152, 1024},
        {256,  1152, 1024},
        {128,  1152, 1024},
        {64,   1152, 1024},
        {1024, 1152, 1024},
    };
    std::vector<Shape> avail;
    for (const auto& sh : shapes) {
        const fs::path inst = dir / ("insts_" + std::to_string(sh.m) + "x" +
                                     std::to_string(sh.k) + "x" + std::to_string(sh.n) + ".bin");
        if (fs::exists(inst)) avail.push_back(sh);
    }
    if (avail.empty()) {
        put_err(err_buf, err_cap, "no insts_*x{2304,3072,1152}x1024.bin found in " + dir.string());
        return -3;
    }

    talus::npu::NpuGemm::Config cfg;
    cfg.xclbin = xclbin.string();
    cfg.tokens = avail[0].m;
    cfg.k = avail[0].k;
    cfg.n = avail[0].n;
    cfg.kernel_name = "GEMM_" + std::to_string(cfg.tokens) + "_" +
                      std::to_string(cfg.k) + "_" + std::to_string(cfg.n);
    cfg.insts = (dir / ("insts_" + std::to_string(cfg.tokens) + "x" +
                        std::to_string(cfg.k) + "x" + std::to_string(cfg.n) + ".bin")).string();
    cfg.timeout_ms = 4000;
    if (const char* t = std::getenv("TALUS_NPU_TIMEOUT_MS")) {
        cfg.timeout_ms = static_cast<uint32_t>(std::max(1, std::atoi(t)));
    }
    cfg.isolate = false;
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
        const std::string kname = "GEMM_" + std::to_string(sh.m) + "_" +
                                  std::to_string(sh.k) + "_" + std::to_string(sh.n);
        const std::string ipath = (dir / ("insts_" + std::to_string(sh.m) + "x" +
                                          std::to_string(sh.k) + "x" + std::to_string(sh.n) + ".bin")).string();
        std::string rerr;
        if (gemm->RegisterKernel(kname, ipath, sh.m, sh.k, sh.n, &rerr) < 0) {
            std::fprintf(stderr, "talus-fv51-npu: warning: register %s failed: %s\n",
                         kname.c_str(), rerr.c_str());
        }
    }

    auto ctx = std::make_unique<TkiFv51NpuCtx>();
    ctx->gemm = std::move(gemm);

    int low_prio = 0, high_prio = 0;
    (void)hipDeviceGetStreamPriorityRange(&low_prio, &high_prio);
    if (hipStreamCreateWithPriority(&ctx->stage_stream, hipStreamNonBlocking, high_prio) != hipSuccess) {
        if (hipStreamCreateWithFlags(&ctx->stage_stream, hipStreamNonBlocking) != hipSuccess) {
            put_err(err_buf, err_cap, "hipStreamCreate failed for fv51 NPU stage_stream");
            return -5;
        }
    }
    for (int i = 0; i < kEvPoolSize; ++i) {
        if (hipEventCreateWithFlags(&ctx->ev_pool[i], hipEventDisableTiming) != hipSuccess) {
            put_err(err_buf, err_cap, "hipEventCreate failed for fv51 NPU ev_pool");
            return -6;
        }
    }

    *out_ctx = ctx.release();
    return 0;
}

void tki_fv51_npu_destroy(void* ctx_v) {
    delete static_cast<TkiFv51NpuCtx*>(ctx_v);
}

int tki_fv51_npu_healthy(const void* ctx_v) {
    const auto* ctx = static_cast<const TkiFv51NpuCtx*>(ctx_v);
    return (ctx && ctx->gemm && ctx->gemm->Healthy()) ? 1 : 0;
}

int tki_fv51_npu_has_shape(const void* ctx_v, int M, int K, int N) {
    const auto* ctx = static_cast<const TkiFv51NpuCtx*>(ctx_v);
    if (!ctx || !ctx->gemm) return 0;
    return ctx->gemm->FindKernel(static_cast<uint32_t>(M),
                                 static_cast<uint32_t>(K),
                                 static_cast<uint32_t>(N)) >= 0 ? 1 : 0;
}

void tki_fv51_npu_get_stats(const void* ctx_v,
                            uint64_t* submits, uint64_t* waits, uint64_t* slices_run,
                            uint64_t* npu_wait_us, uint64_t* host_wait_us) {
    const auto* ctx = static_cast<const TkiFv51NpuCtx*>(ctx_v);
    talus_npu_stats_t st{};
    if (ctx && ctx->gemm) ctx->gemm->Stats(&st);
    if (submits) *submits = st.submits;
    if (waits) *waits = st.waits;
    if (slices_run) *slices_run = st.slices_run;
    if (npu_wait_us) *npu_wait_us = st.npu_wait_us_total;
    if (host_wait_us) *host_wait_us = st.host_wait_us_total;
}

int tki_fv51_npu_encode_nf4_slices(
    void* ctx_v, const void* pay, const void* sc_f16,
    int in_cols, int out_cols, int col_start, int n_slices,
    int32_t* out_b_ids, void* stream) {
    auto* ctx = static_cast<TkiFv51NpuCtx*>(ctx_v);
    if (!ctx || !ctx->gemm || !pay || !sc_f16 || !out_b_ids || n_slices <= 0) return -1;
    if ((col_start % 32) != 0 || (in_cols % 128) != 0) return -2;

    const size_t b_bytes = (static_cast<size_t>(in_cols) * kSliceN / 8u) * kBytesPer8;
    if (!ctx->ensure_w_f16(static_cast<size_t>(kSliceN) * static_cast<size_t>(in_cols))) return -3;
    hipStream_t s = stream ? S(stream) : ctx->stage_stream;

    for (int sl = 0; sl < n_slices; ++sl) {
        const int r0 = col_start + sl * static_cast<int>(kSliceN);
        const int valid_rows = std::min(static_cast<int>(kSliceN), out_cols - r0);
        if (valid_rows <= 0) return -4;
        std::string err;
        const int bid = ctx->gemm->NewBuffer(b_bytes, &err);
        if (bid < 0) return -5;
        if (tki_fv51_dequant_nf4_slice_f16(pay, sc_f16, ctx->d_w_f16, in_cols, r0, valid_rows, s) != 0) {
            return -6;
        }
        talus::npu::LaunchEncodeWeightsF16(
            ctx->d_w_f16, static_cast<uint32_t>(in_cols), 0u,
            kSliceN, static_cast<uint32_t>(valid_rows),
            static_cast<uint32_t>(in_cols), 0u, static_cast<uint32_t>(in_cols),
            ctx->gemm->Staged(bid), kTileN, s);
        if (hipStreamSynchronize(s) != hipSuccess) return -7;
        ctx->gemm->FinalizeWeights(bid);
        out_b_ids[sl] = bid;
    }
    return 0;
}

int tki_fv51_npu_submit_f16(
    void* ctx_v, int op_slot, const void* x_f16,
    int T, int pad_M, int K,
    const int32_t* b_ids, int n_slices,
    void* ready_stream) {
    auto* ctx = static_cast<TkiFv51NpuCtx*>(ctx_v);
    if (!ctx || !ctx->gemm || !x_f16 || !b_ids || n_slices <= 0 || n_slices > kMaxAttnSlices) return -1;
    if (!ctx->gemm->Healthy()) return -6;
    if (!ctx->ensure_attn_slot(op_slot)) return -2;

    const int kid = ctx->gemm->FindKernel(static_cast<uint32_t>(pad_M),
                                          static_cast<uint32_t>(K), kSliceN);
    if (kid < 0) return -3;

    // Wait on stage_stream for ready_stream (e.g. R51) and any prior consumer decode of this slot
    if (ctx->last_decode_ev[op_slot] != nullptr) {
        if (hipStreamWaitEvent(ctx->stage_stream, ctx->last_decode_ev[op_slot], 0) != hipSuccess) return -4;
    }
    if (ready_stream != nullptr) {
        hipEvent_t ev = ctx->next_ev();
        if (hipEventRecord(ev, S(ready_stream)) != hipSuccess) return -4;
        if (hipStreamWaitEvent(ctx->stage_stream, ev, 0) != hipSuccess) return -4;
    }
    talus::npu::LaunchEncodeActivationsF16(
        static_cast<const uint16_t*>(x_f16), static_cast<size_t>(K),
        static_cast<uint32_t>(pad_M), static_cast<uint32_t>(T),
        static_cast<uint32_t>(K), 0u, static_cast<uint32_t>(K),
        ctx->gemm->Staged(ctx->attn_a[op_slot]), ctx->stage_stream);

    if (!ctx->gemm->SubmitKernel(kid, ctx->stage_stream, ctx->attn_a[op_slot],
                                 b_ids, ctx->attn_c[op_slot], n_slices,
                                 static_cast<uint32_t>(T), /*sync_b=*/false)) {
        return -5;
    }
    return 0;
}

int tki_fv51_npu_finish_f32(
    void* ctx_v, int op_slot,
    int T, int pad_M, int n_slices, int col_start, int out_cols,
    float* out_f32, const void* eora_a_f16, const float* eora_t,
    void* consumer_stream) {
    auto* ctx = static_cast<TkiFv51NpuCtx*>(ctx_v);
    if (!ctx || !ctx->gemm || !out_f32 || op_slot < 0 || op_slot >= kMaxOpSlots) return -1;
    if (!ctx->attn_ready[op_slot] || n_slices <= 0 || n_slices > kMaxAttnSlices) return -2;

    hipStream_t cs = S(consumer_stream);
    if (!ctx->gemm->Wait(cs)) return -3;
    if (!ctx->gemm->Healthy()) return -4;

    for (int sl = 0; sl < n_slices; ++sl) {
        const int col0 = col_start + sl * static_cast<int>(kSliceN);
        const int valid_cols = std::min(static_cast<int>(kSliceN), out_cols - col0);
        if (valid_cols <= 0) break;
        talus::npu::LaunchDecodeOutput(
            ctx->gemm->Staged(ctx->attn_c[op_slot][sl]), out_f32,
            static_cast<uint32_t>(pad_M), static_cast<uint32_t>(T),
            kSliceN, static_cast<size_t>(out_cols),
            static_cast<uint32_t>(col0), false,
            static_cast<uint32_t>(valid_cols), kTileN, cs);
    }
    if (eora_a_f16 != nullptr && eora_t != nullptr) {
        const int total_cols = std::min(n_slices * static_cast<int>(kSliceN), out_cols - col_start);
        if (tki_fv51_eora_a_add_f32(eora_a_f16, eora_t, out_f32, T, col_start, total_cols, out_cols, cs) != 0) {
            return -5;
        }
    }
    hipEvent_t done_ev = ctx->next_ev();
    if (hipEventRecord(done_ev, cs) == hipSuccess) {
        ctx->last_decode_ev[op_slot] = done_ev;
    }
    return 0;
}

int tki_fv51_npu_moe_stream_launch(
    void* ctx_v, int is_gu,
    const void* pay, const void* al_f16, const void* meta_u4,
    const int32_t* exp_offsets_host, const int32_t* exp_tok_idx_dev,
    const float* exp_weights_dev,
    const void* x_rot_f16, const void* exp_cb128k_f16,
    float* y_out_f32,
    const int32_t* npu_experts_host, int n_npu_experts,
    void* main_stream) {
    auto* ctx = static_cast<TkiFv51NpuCtx*>(ctx_v);
    if (!ctx || !ctx->gemm || n_npu_experts <= 0) return 0;
    if (!ctx->gemm->Healthy()) return -6;
    if (!ctx->ensure_moe_ring()) return -2;

    const uint32_t k_dim = is_gu ? 2304u : 1152u;

    hipStream_t ms = S(main_stream);
    hipStream_t ss = ctx->stage_stream;
    // Wait for main_stream's R51 + moe_group_tokens before touching x_rot_f16 / exp_tok_idx_dev
    hipEvent_t ev_in = ctx->next_ev();
    if (hipEventRecord(ev_in, ms) != hipSuccess) return -4;
    if (hipStreamWaitEvent(ss, ev_in, 0) != hipSuccess) return -4;

    // Continuous per-slot ring pipelining via WaitSeq:
    // While NPU crunches slots (s+1) and (s+2), stage_stream waits ONLY for slot s's seq,
    // decodes slot s, directly encodes Trellis -> v8bfp16ebs8 into slot s (ZERO d_w_f16!),
    // reuses B slices across multi-tile experts with sync_b=false, and submits!
    struct SlotState {
        bool active{false};
        uint64_t seq{0};
        uint64_t b_last_seq{0}; // latest seq still reading moe_b[slot]
        int p0{0};
        uint32_t mc{0};
        uint32_t pad_m{0};
    };
    SlotState slots[kMoeRingSlots];

    auto finish_slot = [&](int s) -> int {
        SlotState& f = slots[s];
        if (!f.active) return 0;
        if (!ctx->gemm->WaitSeq(ss, f.seq)) return -7;
        if (!ctx->gemm->Healthy()) return -8;
        for (int sl = 0; sl < kMoeSlices; ++sl) {
            const uint32_t col0 = static_cast<uint32_t>(sl) * kSliceN;
            const uint32_t valid_cols = std::min<uint32_t>(kSliceN, 2304u - col0);
            if (is_gu) {
                talus::npu::LaunchDecodeOutput(
                    ctx->gemm->Staged(ctx->moe_c[s][sl]),
                    y_out_f32 + static_cast<size_t>(f.p0) * 2304u,
                    f.pad_m, f.mc, kSliceN, 2304u,
                    col0, false, valid_cols, kTileN, ss);
            } else {
                launch_decode_moe_scatter(
                    ctx->gemm->Staged(ctx->moe_c[s][sl]),
                    exp_tok_idx_dev + f.p0,
                    exp_weights_dev + f.p0,
                    y_out_f32, f.pad_m, f.mc, col0, valid_cols, ss);
            }
        }
        f.active = false;
        return 0;
    };

    // Pick ONE uniform pad_m across all experts in this visit so XDNA2 NEVER suffers a ~2 ms
    // PDI kernel-switch penalty mid-visit, while avoiding outlier inflation by minimizing
    // total padded rows + per-call dispatch overhead across candidates {64, 128, 256, 512}.
    static constexpr uint32_t kMoeMCands[] = {64u, 128u, 256u, 512u};
    uint32_t uniform_pad_m = 0u;
    int uniform_kid = -1;
    uint64_t best_cost = UINT64_MAX;
    for (uint32_t cand : kMoeMCands) {
        const int kid = ctx->gemm->FindKernel(cand, k_dim, kSliceN);
        if (kid < 0) continue;
        uint64_t cost = 0u;
        for (int ei = 0; ei < n_npu_experts; ++ei) {
            const int e = npu_experts_host[ei];
            const int cnt = exp_offsets_host[e + 1] - exp_offsets_host[e];
            if (cnt <= 0) continue;
            const uint64_t calls = (static_cast<uint64_t>(cnt) + cand - 1u) / cand;
            cost += calls * (static_cast<uint64_t>(cand) + 48u);
        }
        if (cost > 0u && cost < best_cost) {
            best_cost = cost;
            uniform_pad_m = cand;
            uniform_kid = kid;
        }
    }
    if (uniform_pad_m == 0u || uniform_kid < 0) return 0;

    int slot_cursor = 0;
    for (int ei = 0; ei < n_npu_experts; ++ei) {
        const int e = npu_experts_host[ei];
        const int start = exp_offsets_host[e];
        const int end = exp_offsets_host[e + 1];
        if (start >= end) continue;

        int b_slot = -1;
        int tile_idx = 0;
        for (int p0 = start; p0 < end; p0 += static_cast<int>(uniform_pad_m), ++tile_idx) {
            const uint32_t mc = static_cast<uint32_t>(std::min(static_cast<int>(uniform_pad_m), end - p0));
            const uint32_t pad_m = uniform_pad_m;
            const int kid = uniform_kid;

            int slot;
            const bool first_tile = (tile_idx == 0);
            if (first_tile) {
                slot = slot_cursor;
                slot_cursor = (slot_cursor + 1) % kMoeRingSlots;
                b_slot = slot;
                if (slots[slot].active) {
                    const int rc = finish_slot(slot);
                    if (rc != 0) return rc;
                }
                // Wait if a later tile from a prior multi-tile expert was still reading moe_b[slot].
                if (slots[slot].b_last_seq > slots[slot].seq) {
                    if (!ctx->gemm->WaitSeq(ss, slots[slot].b_last_seq)) return -7;
                    if (!ctx->gemm->Healthy()) return -8;
                    slots[slot].b_last_seq = slots[slot].seq;
                }
                // 1. Direct fused Trellis -> v8bfp16ebs8 (ZERO intermediate FP16 DRAM traffic!)
                for (int sl = 0; sl < kMoeSlices; ++sl) {
                    const int row0 = sl * static_cast<int>(kSliceN);
                    const int valid_rows = std::min(static_cast<int>(kSliceN), 2304 - row0);
                    if (tki_fv51_dequant_trellis_expert_bfp16(
                            pay, al_f16, meta_u4, exp_cb128k_f16,
                            ctx->gemm->Staged(ctx->moe_b[b_slot][sl]),
                            is_gu, e, row0, valid_rows, ss) != 0) {
                        return -10;
                    }
                }
            } else {
                // Multi-tile expert: keep b_slot intact and cycle A/C across the remaining ring slots!
                slot = (b_slot + 1 + ((tile_idx - 1) % (kMoeRingSlots - 1))) % kMoeRingSlots;
                slot_cursor = (slot + 1) % kMoeRingSlots;
                if (slots[slot].active) {
                    const int rc = finish_slot(slot);
                    if (rc != 0) return rc;
                }
            }

            // 2. Encode expert e's activations directly from FP16 x_rot
            if (is_gu) {
                talus::npu::LaunchEncodeActivationsF16Indexed(
                    static_cast<const uint16_t*>(x_rot_f16), static_cast<size_t>(k_dim),
                    exp_tok_idx_dev + p0, pad_m, mc, k_dim, 0u, k_dim,
                    ctx->gemm->Staged(ctx->moe_a[slot]), ss);
            } else {
                talus::npu::LaunchEncodeActivationsF16(
                    static_cast<const uint16_t*>(x_rot_f16) + static_cast<size_t>(p0) * static_cast<size_t>(k_dim),
                    static_cast<size_t>(k_dim), pad_m, mc, k_dim, 0u, k_dim,
                    ctx->gemm->Staged(ctx->moe_a[slot]), ss);
            }

            // 3. Submit async to NPU: sync_b=true ONLY on first tile of expert e, false on reuse!
            if (!ctx->gemm->SubmitKernel(kid, ss, ctx->moe_a[slot],
                                         ctx->moe_b[b_slot], ctx->moe_c[slot], kMoeSlices,
                                         mc, /*sync_b=*/first_tile)) {
                return -11;
            }
            const uint64_t seq = ctx->gemm->LastEnqueuedSeq();
            slots[slot].active = true;
            slots[slot].seq = seq;
            if (first_tile) {
                slots[slot].b_last_seq = seq;
            } else if (seq > slots[b_slot].b_last_seq) {
                slots[b_slot].b_last_seq = seq;
            }
            slots[slot].p0 = p0;
            slots[slot].mc = mc;
            slots[slot].pad_m = pad_m;
        }
    }

    // Drain remaining active slots in FIFO order
    for (int i = 0; i < kMoeRingSlots; ++i) {
        const int s = (slot_cursor + i) % kMoeRingSlots;
        const int rc = finish_slot(s);
        if (rc != 0) return rc;
    }

    // Record unique ev_out on stage_stream; caller launches GPU masked MoE concurrently, then calls
    // tki_fv51_npu_moe_stream_join(ctx, main_stream) so both streams overlap 100%!
    hipEvent_t ev_out = ctx->next_ev();
    if (hipEventRecord(ev_out, ss) != hipSuccess) return -12;
    ctx->last_moe_ev = ev_out;
    return 0;
}

int tki_fv51_npu_moe_stream_join(void* ctx_v, void* main_stream) {
    auto* ctx = static_cast<TkiFv51NpuCtx*>(ctx_v);
    if (!ctx || !ctx->last_moe_ev) return 0;
    hipEvent_t ev = ctx->last_moe_ev;
    ctx->last_moe_ev = nullptr;
    if (hipStreamWaitEvent(S(main_stream), ev, 0) != hipSuccess) return -1;
    // Wait for NPU stage_stream completion so Healthy() reflects the actual XRT outcome of
    // this visit BEFORE main_stream consumes moe_gu / moe_out. GPU masked MoE was already
    // enqueued on main_stream prior to join, so GPU and NPU still overlap 100%.
    if (hipEventSynchronize(ev) != hipSuccess) return -1;
    if (!ctx->gemm || !ctx->gemm->Healthy()) {
        std::fprintf(stderr,
                     "talus-fv51-npu: NPU unhealthy on MoE visit join; falling back to GPU\n");
        return -2;
    }
    return 0;
}

}  // extern "C"
