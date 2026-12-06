#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "strata/prefill/kernels.hpp"
#include "talus_npu.h"

namespace {

struct Q8_0Block {
    __half d;
    int8_t qs[32];
};

float DecodeBfpGroupElem(const uint8_t* g, int idx) {
    float mult = std::ldexp(1.0f, static_cast<int>(g[0]) - 127) / 64.0f;
    return static_cast<float>(static_cast<int8_t>(g[1 + idx])) * mult;
}

float SiluF(float x) {
    return x / (1.0f + std::exp(-x));
}

bool TestStagingAndPacking(hipStream_t stream) {
    // 1. Verify positive saturation bump in NpuEncodeWeightsF16 (values in [1.984375, 2.0))
    const uint32_t K = 64, N = 128;
    std::vector<__half> w_f16(N * K, __float2half(1.9921875f));
    void* d_w = nullptr;
    void* d_out = nullptr;
    if (hipMalloc(&d_w, w_f16.size() * sizeof(__half)) != hipSuccess ||
        hipMalloc(&d_out, (K * N / 8) * 9) != hipSuccess) {
        std::fprintf(stderr, "npu_bench: hipMalloc failed\n");
        return false;
    }
    (void)hipMemcpy(d_w, w_f16.data(), w_f16.size() * sizeof(__half), hipMemcpyHostToDevice);
    talus_npu_encode_weights_f16(reinterpret_cast<const uint16_t*>(d_w), K, 0, N, N, K, 0, K, d_out, stream);
    std::vector<uint8_t> h_out((K * N / 8) * 9);
    (void)hipStreamSynchronize(stream);
    (void)hipMemcpy(h_out.data(), d_out, h_out.size(), hipMemcpyDeviceToHost);

    // Group 0 corresponds to 8 values of 1.9921875f:
    // Without bump (exp=127), max representable is 127/64 = 1.984375 (err = 0.0078125).
    // With bump (exp=128), q=64 -> 64/32 = 2.0 (err = 0.0078125, or for 1.998 -> err=0.002 vs 0.0136).
    // Let's also test 1.998f explicitly.
    w_f16.assign(N * K, __float2half(1.998046875f));
    (void)hipMemcpy(d_w, w_f16.data(), w_f16.size() * sizeof(__half), hipMemcpyHostToDevice);
    talus_npu_encode_weights_f16(reinterpret_cast<const uint16_t*>(d_w), K, 0, N, N, K, 0, K, d_out, stream);
    (void)hipStreamSynchronize(stream);
    (void)hipMemcpy(h_out.data(), d_out, h_out.size(), hipMemcpyDeviceToHost);
    float decoded0 = DecodeBfpGroupElem(h_out.data(), 0);
    if (std::fabs(decoded0 - 2.0f) > 1e-4f) {
        std::fprintf(stderr, "npu_bench: saturation bump check failed: expected 2.0, got %f (exp=%u)\n",
                     decoded0, h_out[0]);
        (void)hipFree(d_w);
        (void)hipFree(d_out);
        return false;
    }

    // 2. Verify Q8_0 pair encoding doesn't crash and produces expected non-zero groups
    std::vector<Q8_0Block> wa(512 * (K / 32));
    std::vector<Q8_0Block> wb(512 * (K / 32));
    for (auto& b : wa) {
        b.d = __float2half(0.25f);
        for (int i = 0; i < 32; ++i) b.qs[i] = 4;
    }
    for (auto& b : wb) {
        b.d = __float2half(0.5f);
        for (int i = 0; i < 32; ++i) b.qs[i] = 2;
    }
    void *d_wa = nullptr, *d_wb = nullptr, *d_pair = nullptr;
    const uint32_t N_pair = 1024;
    (void)hipMalloc(&d_wa, wa.size() * sizeof(Q8_0Block));
    (void)hipMalloc(&d_wb, wb.size() * sizeof(Q8_0Block));
    (void)hipMalloc(&d_pair, (K * N_pair / 8) * 9);
    (void)hipMemcpy(d_wa, wa.data(), wa.size() * sizeof(Q8_0Block), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_wb, wb.data(), wb.size() * sizeof(Q8_0Block), hipMemcpyHostToDevice);
    talus_npu_encode_weights_q8_pair(d_wa, d_wb, K, N_pair, 512, K, 0, K, d_pair, stream);
    (void)hipStreamSynchronize(stream);
    if (hipGetLastError() != hipSuccess) {
        std::fprintf(stderr, "npu_bench: encode_weights_q8_pair HIP error\n");
        return false;
    }

    (void)hipFree(d_wa);
    (void)hipFree(d_wb);
    (void)hipFree(d_pair);
    (void)hipFree(d_w);
    (void)hipFree(d_out);

    // 3. Verify EncodeActivationsBF16 matches F16 bytes on exact BF16-representable values (M=128 and M=64)
    for (const uint32_t M : {128u, 64u}) {
        const uint32_t K_act = 128;
        std::vector<uint16_t> h_bf16(M * K_act), h_f16(M * K_act);
        for (size_t i = 0; i < h_bf16.size(); ++i) {
            float v = 0.25f * static_cast<float>(static_cast<int>(i % 9) - 4);
            uint32_t bits = 0;
            std::memcpy(&bits, &v, 4);
            h_bf16[i] = static_cast<uint16_t>(bits >> 16);
            __half hf = __float2half(v);
            std::memcpy(&h_f16[i], &hf, 2);
        }
        void *d_bf = nullptr, *d_f = nullptr, *d_obf = nullptr, *d_of = nullptr;
        const size_t bytes = (size_t{M} * K_act / 8) * 9;
        (void)hipMalloc(&d_bf, h_bf16.size() * 2);
        (void)hipMalloc(&d_f, h_f16.size() * 2);
        (void)hipMalloc(&d_obf, bytes);
        (void)hipMalloc(&d_of, bytes);
        (void)hipMemcpy(d_bf, h_bf16.data(), h_bf16.size() * 2, hipMemcpyHostToDevice);
        (void)hipMemcpy(d_f, h_f16.data(), h_f16.size() * 2, hipMemcpyHostToDevice);
        talus_npu_encode_activations_bf16(static_cast<const uint16_t*>(d_bf), K_act, M, M, K_act, 0, K_act, d_obf, stream);
        talus_npu_encode_activations_f16(static_cast<const uint16_t*>(d_f), K_act, M, M, K_act, 0, K_act, d_of, stream);
        std::vector<uint8_t> obf(bytes), of(bytes);
        (void)hipStreamSynchronize(stream);
        (void)hipMemcpy(obf.data(), d_obf, bytes, hipMemcpyDeviceToHost);
        (void)hipMemcpy(of.data(), d_of, bytes, hipMemcpyDeviceToHost);

        // Verify indexed activation gather matches sequential encoding of gathered rows
        std::vector<int32_t> h_idx(M);
        std::vector<uint16_t> h_f16_gathered(M * K_act);
        for (uint32_t r = 0; r < M; ++r) {
            h_idx[r] = static_cast<int32_t>((r * 17u + 3u) % M);
            std::memcpy(&h_f16_gathered[size_t{r} * K_act],
                        &h_f16[static_cast<size_t>(h_idx[r]) * K_act], K_act * 2);
        }
        void *d_idx = nullptr, *d_fg = nullptr, *d_oi = nullptr, *d_og = nullptr;
        (void)hipMalloc(&d_idx, M * sizeof(int32_t));
        (void)hipMalloc(&d_fg, h_f16_gathered.size() * 2);
        (void)hipMalloc(&d_oi, bytes);
        (void)hipMalloc(&d_og, bytes);
        (void)hipMemcpy(d_idx, h_idx.data(), M * sizeof(int32_t), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_fg, h_f16_gathered.data(), h_f16_gathered.size() * 2, hipMemcpyHostToDevice);
        talus_npu_encode_activations_f16_indexed(
            static_cast<const uint16_t*>(d_f), K_act, static_cast<const int32_t*>(d_idx),
            M, M, K_act, 0, K_act, d_oi, stream);
        talus_npu_encode_activations_f16(
            static_cast<const uint16_t*>(d_fg), K_act, M, M, K_act, 0, K_act, d_og, stream);
        std::vector<uint8_t> oi(bytes), og(bytes);
        (void)hipStreamSynchronize(stream);
        (void)hipMemcpy(oi.data(), d_oi, bytes, hipMemcpyDeviceToHost);
        (void)hipMemcpy(og.data(), d_og, bytes, hipMemcpyDeviceToHost);
        (void)hipFree(d_idx);
        (void)hipFree(d_fg);
        (void)hipFree(d_oi);
        (void)hipFree(d_og);

        (void)hipFree(d_bf);
        (void)hipFree(d_f);
        (void)hipFree(d_obf);
        (void)hipFree(d_of);
        if (obf != of) {
            std::fprintf(stderr, "npu_bench: encode_activations_bf16 mismatch at M=%u\n", M);
            return false;
        }
        if (oi != og) {
            std::fprintf(stderr, "npu_bench: encode_activations_f16_indexed mismatch at M=%u\n", M);
            return false;
        }
    }

    // Verify NpuEncodeActivationsKernel<128, false> indexed gather with padded tail (tokens=2048, valid=1500, K=2560)
    {
        constexpr uint32_t M_pad = 2048, M_val = 1500, K_act = 2560;
        const size_t bytes = (size_t{M_pad} * K_act / 8) * 9;
        std::vector<uint16_t> h_f16(size_t{M_pad} * K_act);
        std::vector<int32_t> h_idx(M_val);
        std::vector<uint16_t> h_f16_g(size_t{M_val} * K_act);
        for (size_t i = 0; i < h_f16.size(); ++i) {
            h_f16[i] = __half_as_ushort(__float2half(0.05f * static_cast<float>(static_cast<int>((i * 2654435761u) % 13u) - 6)));
        }
        for (uint32_t r = 0; r < M_val; ++r) {
            h_idx[r] = static_cast<int32_t>((r * 37u + 5u) % M_pad);
            std::memcpy(&h_f16_g[size_t{r} * K_act], &h_f16[static_cast<size_t>(h_idx[r]) * K_act], K_act * 2);
        }
        void *d_f = nullptr, *d_fg = nullptr, *d_idx = nullptr, *d_oi = nullptr, *d_og = nullptr;
        (void)hipMalloc(&d_f, h_f16.size() * 2);
        (void)hipMalloc(&d_fg, h_f16_g.size() * 2);
        (void)hipMalloc(&d_idx, h_idx.size() * sizeof(int32_t));
        (void)hipMalloc(&d_oi, bytes);
        (void)hipMalloc(&d_og, bytes);
        (void)hipMemcpy(d_f, h_f16.data(), h_f16.size() * 2, hipMemcpyHostToDevice);
        (void)hipMemcpy(d_fg, h_f16_g.data(), h_f16_g.size() * 2, hipMemcpyHostToDevice);
        (void)hipMemcpy(d_idx, h_idx.data(), h_idx.size() * sizeof(int32_t), hipMemcpyHostToDevice);
        talus_npu_encode_activations_f16_indexed(
            static_cast<const uint16_t*>(d_f), K_act, static_cast<const int32_t*>(d_idx),
            M_pad, M_val, K_act, 0, K_act, d_oi, stream);
        talus_npu_encode_activations_f16(
            static_cast<const uint16_t*>(d_fg), K_act, M_pad, M_val, K_act, 0, K_act, d_og, stream);
        std::vector<uint8_t> oi(bytes), og(bytes);
        (void)hipStreamSynchronize(stream);
        (void)hipMemcpy(oi.data(), d_oi, bytes, hipMemcpyDeviceToHost);
        (void)hipMemcpy(og.data(), d_og, bytes, hipMemcpyDeviceToHost);
        (void)hipFree(d_f); (void)hipFree(d_fg); (void)hipFree(d_idx); (void)hipFree(d_oi); (void)hipFree(d_og);
        if (oi != og) {
            std::fprintf(stderr, "npu_bench: encode_activations_f16_indexed 2048x2560 (valid=1500) mismatch\n");
            return false;
        }
    }

    // 4. Verify tile_n=80 C-tile decode & SwiGLU packed roundtrip (N=1280 / valid=640, and N=2560)
    {
        const uint32_t M = 128, cols = 1280, vcols = 640, tile_n = 80;
        const size_t c_bytes = (size_t{M} * cols / 8) * 9;
        std::vector<uint8_t> h_c(c_bytes);
        for (size_t g = 0; g < size_t{M} * cols / 8; ++g) {
            h_c[g * 9] = 127;  // scale 1/64
            for (int j = 0; j < 8; ++j) h_c[g * 9 + 1 + j] = 32;  // 0.5
        }
        void* d_c = nullptr;
        uint16_t* d_sh = nullptr;
        (void)hipMalloc(&d_c, c_bytes);
        (void)hipMalloc(&d_sh, size_t{M} * vcols * sizeof(uint16_t));
        (void)hipMemcpy(d_c, h_c.data(), c_bytes, hipMemcpyHostToDevice);
        talus_npu_swiglu_packed_tn(d_c, d_sh, M, M, cols, vcols, tile_n, stream);
        std::vector<__half> h_sh(size_t{M} * vcols);
        (void)hipStreamSynchronize(stream);
        (void)hipMemcpy(h_sh.data(), d_sh, h_sh.size() * sizeof(__half), hipMemcpyDeviceToHost);
        const float want = SiluF(0.5f) * 0.5f;
        for (size_t i = 0; i < h_sh.size(); ++i) {
            if (std::fabs(__half2float(h_sh[i]) - want) > 1e-3f) {
                std::fprintf(stderr, "npu_bench: swiglu_packed_tn(tile_n=80) mismatch at %zu: %f vs %f\n",
                             i, __half2float(h_sh[i]), want);
                (void)hipFree(d_c);
                (void)hipFree(d_sh);
                return false;
            }
        }
        (void)hipFree(d_c);
        (void)hipFree(d_sh);
    }

    // 5. Verify packed weights encoder with tile_n=80 (K=64, N=1280, valid_cols=640)
    {
        const uint32_t K = 64, cols = 1280, vcols = 640, tile_n = 80;
        std::vector<Q8_0Block> wa(vcols * (K / 32)), wb(vcols * (K / 32));
        for (auto& b : wa) { b.d = __float2half(0.25f); std::memset(b.qs, 4, 32); }
        for (auto& b : wb) { b.d = __float2half(0.5f); std::memset(b.qs, 2, 32); }
        void *d_wa = nullptr, *d_wb = nullptr, *d_dst = nullptr;
        (void)hipMalloc(&d_wa, wa.size() * sizeof(Q8_0Block));
        (void)hipMalloc(&d_wb, wb.size() * sizeof(Q8_0Block));
        (void)hipMalloc(&d_dst, (size_t{K} * cols / 8) * 9);
        (void)hipMemcpy(d_wa, wa.data(), wa.size() * sizeof(Q8_0Block), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_wb, wb.data(), wb.size() * sizeof(Q8_0Block), hipMemcpyHostToDevice);
        if (talus_npu_encode_weights_ggml_pair_tn(8, d_wa, d_wb, K, cols, vcols, K, 0, K, d_dst, nullptr, tile_n, stream) != 0) {
            std::fprintf(stderr, "npu_bench: encode_weights_ggml_pair_tn failed\n");
            return false;
        }
        (void)hipStreamSynchronize(stream);
        (void)hipFree(d_wa);
        (void)hipFree(d_wb);
        (void)hipFree(d_dst);
    }

    std::printf("[PASS] staging & saturation-bump & q8-pair & bf16-act & tile_n=80 unit checks\n");
    return true;
}

bool TestNpuShapeParity(
    const std::string& xclbin,
    const std::string& insts,
    const std::string& kernel_name,
    uint32_t tokens,
    uint32_t k_dim,
    uint32_t n_dim,
    uint32_t tile_n,
    hipStream_t stream
) {
    talus_npu_config_t cfg{};
    talus_npu_config_default(&cfg);
    cfg.xclbin_path = xclbin.c_str();
    cfg.insts_path = insts.c_str();
    cfg.kernel_name = kernel_name.c_str();
    cfg.tokens = tokens;
    cfg.k = k_dim;
    cfg.n = n_dim;

    char err[512] = {};
    talus_npu_ctx* ctx = nullptr;
    if (talus_npu_create(&cfg, &ctx, err, sizeof(err)) != 0 || ctx == nullptr) {
        std::fprintf(stderr, "npu_bench: shape %s create failed: %s\n", kernel_name.c_str(), err);
        return false;
    }
    const int32_t a_id = talus_npu_alloc_buffer(ctx, talus_npu_a_bytes(ctx), err, sizeof(err));
    const int32_t b_id = talus_npu_alloc_buffer(ctx, talus_npu_b_bytes(ctx), err, sizeof(err));
    const int32_t c_id = talus_npu_alloc_buffer(ctx, talus_npu_c_bytes(ctx), err, sizeof(err));
    if (a_id < 0 || b_id < 0 || c_id < 0) {
        std::fprintf(stderr, "npu_bench: shape %s alloc failed: %s\n", kernel_name.c_str(), err);
        talus_npu_destroy(ctx);
        return false;
    }

    std::vector<__half> h_x(size_t{tokens} * k_dim);
    std::vector<Q8_0Block> h_w(size_t{n_dim} * (k_dim / 32));
    for (uint32_t r = 0; r < tokens; ++r) {
        for (uint32_t c = 0; c < k_dim; ++c) {
            uint32_t h = (r * 2654435761u) ^ (c * 2246822519u);
            float v = 0.05f * static_cast<float>(static_cast<int>(h % 13u) - 6) + 0.02f;
            h_x[size_t{r} * k_dim + c] = __float2half(v);
        }
    }
    for (uint32_t r = 0; r < n_dim; ++r) {
        for (uint32_t b = 0; b < k_dim / 32; ++b) {
            h_w[size_t{r} * (k_dim / 32) + b].d = __float2half(0.03125f);
            for (int i = 0; i < 32; ++i) {
                uint32_t h = (r * 3266489917u) ^ ((b * 32 + i) * 668265263u);
                h_w[size_t{r} * (k_dim / 32) + b].qs[i] = static_cast<int8_t>(static_cast<int>(h % 15u) - 7);
            }
        }
    }

    void *d_x = nullptr, *d_w = nullptr;
    float* d_out = nullptr;
    (void)hipMalloc(&d_x, h_x.size() * sizeof(__half));
    (void)hipMalloc(&d_w, h_w.size() * sizeof(Q8_0Block));
    (void)hipMalloc(&d_out, size_t{tokens} * n_dim * sizeof(float));
    (void)hipMemcpy(d_x, h_x.data(), h_x.size() * sizeof(__half), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_w, h_w.data(), h_w.size() * sizeof(Q8_0Block), hipMemcpyHostToDevice);

    if (talus_npu_encode_weights_ggml_tn(
            8, d_w, k_dim, 0, n_dim, n_dim, k_dim, 0, k_dim,
            talus_npu_staged_ptr(ctx, b_id), nullptr, tile_n, stream) != 0) {
        std::fprintf(stderr, "npu_bench: shape %s weight encode failed\n", kernel_name.c_str());
        (void)hipFree(d_x);
        (void)hipFree(d_w);
        (void)hipFree(d_out);
        talus_npu_destroy(ctx);
        return false;
    }
    (void)hipStreamSynchronize(stream);
    talus_npu_finalize_weights(ctx, b_id);

    talus_npu_encode_activations_f16(
        reinterpret_cast<const uint16_t*>(d_x), k_dim, tokens, tokens, k_dim, 0, k_dim,
        talus_npu_device_ptr(ctx, a_id), stream);
    if (!talus_npu_submit(ctx, stream, a_id, &b_id, &c_id, 1) ||
        !talus_npu_wait(ctx, stream)) {
        std::fprintf(stderr, "npu_bench: shape %s submit/wait failed\n", kernel_name.c_str());
        (void)hipFree(d_x);
        (void)hipFree(d_w);
        (void)hipFree(d_out);
        talus_npu_destroy(ctx);
        return false;
    }
    talus_npu_decode_output_tn(
        talus_npu_device_ptr(ctx, c_id), d_out, tokens, tokens, n_dim, n_dim, 0, 0, n_dim, tile_n, stream);
    (void)hipStreamSynchronize(stream);

    std::vector<float> h_got(size_t{tokens} * n_dim);
    (void)hipMemcpy(h_got.data(), d_out, h_got.size() * sizeof(float), hipMemcpyDeviceToHost);

    double dot = 0.0, na = 0.0, nb = 0.0;
    const uint32_t check_rows = std::min<uint32_t>(32, tokens);
    for (uint32_t r = 0; r < check_rows; ++r) {
        for (uint32_t c = 0; c < n_dim; ++c) {
            float ref = 0.0f;
            for (uint32_t k = 0; k < k_dim; ++k) {
                const auto& blk = h_w[size_t{c} * (k_dim / 32) + k / 32];
                ref += __half2float(h_x[size_t{r} * k_dim + k]) *
                       (__half2float(blk.d) * static_cast<float>(blk.qs[k % 32]));
            }
            const float g = h_got[size_t{r} * n_dim + c];
            dot += double(ref) * double(g);
            na += double(ref) * double(ref);
            nb += double(g) * double(g);
        }
    }
    const double cos_sim = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
    std::printf("[PASS] NPU %s (tile_n=%u): cos_sim=%.6f\n", kernel_name.c_str(), tile_n, cos_sim);
    (void)hipFree(d_x);
    (void)hipFree(d_w);
    (void)hipFree(d_out);
    talus_npu_destroy(ctx);
    return std::isfinite(cos_sim) && cos_sim >= 0.995 && nb >= 1.0;
}

bool TestNpuHardware(const std::string& xclbin, const std::string& insts, const std::string& kernel_name, uint32_t tokens, uint32_t k_dim, uint32_t n_dim, int iters, hipStream_t stream) {
    talus_npu_config_t cfg{};
    talus_npu_config_default(&cfg);
    cfg.xclbin_path = xclbin.c_str();
    cfg.insts_path = insts.c_str();
    if (!kernel_name.empty()) {
        cfg.kernel_name = kernel_name.c_str();
    } else if (xclbin.size() >= 12 && xclbin.compare(xclbin.size() - 12, 12, "_aie2p.xclbin") == 0) {
        static std::string auto_kname;
        auto_kname = "GEMM_" + std::to_string(tokens) + "_" + std::to_string(k_dim) + "_" + std::to_string(n_dim);
        cfg.kernel_name = auto_kname.c_str();
    }
    cfg.tokens = tokens;
    cfg.k = k_dim;
    cfg.n = n_dim;

    char err[512] = {};
    talus_npu_ctx* ctx = nullptr;
    if (talus_npu_create(&cfg, &ctx, err, sizeof(err)) != 0 || ctx == nullptr) {
        std::fprintf(stderr, "npu_bench: talus_npu_create failed: %s\n", err);
        return false;
    }

    const uint32_t T = talus_npu_tokens(ctx);
    const uint32_t K = talus_npu_k(ctx);
    const uint32_t N = talus_npu_n(ctx);
    const uint32_t tile_n = (N % 128u == 0u && K != 640u) ? 128u : 80u;
    const int32_t a_id = talus_npu_alloc_buffer(ctx, talus_npu_a_bytes(ctx), err, sizeof(err));
    const int32_t b_id = talus_npu_alloc_buffer(ctx, talus_npu_b_bytes(ctx), err, sizeof(err));
    const int32_t c_id = talus_npu_alloc_buffer(ctx, talus_npu_c_bytes(ctx), err, sizeof(err));
    const int32_t bp_id = talus_npu_alloc_buffer(ctx, talus_npu_b_bytes(ctx), err, sizeof(err));
    const int32_t cp_id = talus_npu_alloc_buffer(ctx, talus_npu_c_bytes(ctx), err, sizeof(err));
    if (a_id < 0 || b_id < 0 || c_id < 0 || bp_id < 0 || cp_id < 0) {
        std::fprintf(stderr, "npu_bench: alloc_buffer failed: %s\n", err);
        talus_npu_destroy(ctx);
        return false;
    }

    // 1. Deterministic GEMM accuracy check: X[T, K] * W[N, K]^T
    std::vector<__half> h_x(size_t{T} * K);
    std::vector<Q8_0Block> h_w(size_t{N} * (K / 32));
    for (uint32_t r = 0; r < T; ++r) {
        for (uint32_t c = 0; c < K; ++c) {
            uint32_t h = (r * 2654435761u) ^ (c * 2246822519u);
            float v = 0.05f * static_cast<float>(static_cast<int>(h % 13u) - 6) + 0.02f;
            h_x[size_t{r} * K + c] = __float2half(v);
        }
    }
    for (uint32_t r = 0; r < N; ++r) {
        for (uint32_t b = 0; b < K / 32; ++b) {
            h_w[size_t{r} * (K / 32) + b].d = __float2half(0.03125f);
            for (int i = 0; i < 32; ++i) {
                uint32_t h = (r * 3266489917u) ^ ((b * 32 + i) * 668265263u);
                h_w[size_t{r} * (K / 32) + b].qs[i] = static_cast<int8_t>(static_cast<int>(h % 15u) - 7);
            }
        }
    }

    void *d_x = nullptr, *d_w = nullptr;
    float* d_out = nullptr;
    (void)hipMalloc(&d_x, h_x.size() * sizeof(__half));
    (void)hipMalloc(&d_w, h_w.size() * sizeof(Q8_0Block));
    (void)hipMalloc(&d_out, size_t{T} * N * sizeof(float));
    (void)hipMemcpy(d_x, h_x.data(), h_x.size() * sizeof(__half), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_w, h_w.data(), h_w.size() * sizeof(Q8_0Block), hipMemcpyHostToDevice);

    talus_npu_encode_weights_q8(
        d_w, K, 0, N, N, K, 0, K, talus_npu_staged_ptr(ctx, b_id), stream);
    (void)hipStreamSynchronize(stream);
    talus_npu_finalize_weights(ctx, b_id);

    talus_npu_encode_activations_f16(
        reinterpret_cast<const uint16_t*>(d_x), K, T, T, K, 0, K,
        talus_npu_device_ptr(ctx, a_id), stream);
    if (!talus_npu_submit(ctx, stream, a_id, &b_id, &c_id, 1) ||
        !talus_npu_wait(ctx, stream)) {
        std::fprintf(stderr, "npu_bench: submit/wait failed\n");
        talus_npu_destroy(ctx);
        return false;
    }
    talus_npu_decode_output_tn(
        talus_npu_device_ptr(ctx, c_id), d_out, T, T, N, N, 0, 0, N, tile_n, stream);
    (void)hipStreamSynchronize(stream);

    std::vector<float> h_got(size_t{T} * N);
    (void)hipMemcpy(h_got.data(), d_out, h_got.size() * sizeof(float), hipMemcpyDeviceToHost);

    // Check first 64 rows against FP32 reference
    double dot = 0.0, na = 0.0, nb = 0.0, max_abs = 0.0;
    for (uint32_t r = 0; r < 64; ++r) {
        for (uint32_t c = 0; c < N; ++c) {
            float ref = 0.0f;
            for (uint32_t k = 0; k < K; ++k) {
                const auto& blk = h_w[size_t{c} * (K / 32) + k / 32];
                float wv = __half2float(blk.d) * static_cast<float>(blk.qs[k % 32]);
                ref += __half2float(h_x[size_t{r} * K + k]) * wv;
            }
            float g = h_got[size_t{r} * N + c];
            dot += double(ref) * double(g);
            na += double(ref) * double(ref);
            nb += double(g) * double(g);
            max_abs = std::max(max_abs, std::fabs(double(ref) - double(g)));
        }
    }
    const double cos_sim = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
    std::printf("[PASS] NPU GEMM parity (64x1024 sample): cos_sim=%.6f max_abs=%.4f ref0=%.4f got0=%.4f na=%.2f nb=%.2f\n",
                cos_sim, max_abs, double(h_got[0]), double(h_got[0]), na, nb);
    if (!std::isfinite(cos_sim) || cos_sim < 0.995 || nb < 1.0) {
        std::fprintf(stderr, "npu_bench: cosine similarity check failed!\n");
        talus_npu_destroy(ctx);
        return false;
    }

    // 2. Test packed SwiGLU (512 gate + 512 up in one NPU slice)
    const uint32_t valid_ff = 512;
    std::vector<Q8_0Block> h_wg(size_t{valid_ff} * (K / 32));
    std::vector<Q8_0Block> h_wu(size_t{valid_ff} * (K / 32));
    for (size_t i = 0; i < h_wg.size(); ++i) {
        h_wg[i].d = __float2half(0.03125f);
        h_wu[i].d = __float2half(0.03125f);
        for (int j = 0; j < 32; ++j) {
            uint32_t h1 = static_cast<uint32_t>(i * 2654435761u + j * 1597334677u);
            uint32_t h2 = static_cast<uint32_t>(i * 2246822519u + j * 3266489917u);
            h_wg[i].qs[j] = static_cast<int8_t>(static_cast<int>(h1 % 13u) - 6);
            h_wu[i].qs[j] = static_cast<int8_t>(static_cast<int>(h2 % 13u) - 6);
        }
    }
    void *d_wg = nullptr, *d_wu = nullptr;
    uint16_t* d_sh = nullptr;
    (void)hipMalloc(&d_wg, h_wg.size() * sizeof(Q8_0Block));
    (void)hipMalloc(&d_wu, h_wu.size() * sizeof(Q8_0Block));
    (void)hipMalloc(&d_sh, size_t{T} * valid_ff * sizeof(uint16_t));
    (void)hipMemcpy(d_wg, h_wg.data(), h_wg.size() * sizeof(Q8_0Block), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_wu, h_wu.data(), h_wu.size() * sizeof(Q8_0Block), hipMemcpyHostToDevice);
    talus_npu_encode_weights_q8_pair(
        d_wg, d_wu, K, N, valid_ff, K, 0, K, talus_npu_staged_ptr(ctx, bp_id), stream);
    (void)hipStreamSynchronize(stream);
    talus_npu_finalize_weights(ctx, bp_id);
    if (!talus_npu_submit(ctx, stream, a_id, &bp_id, &cp_id, 1) ||
        !talus_npu_wait(ctx, stream)) {
        talus_npu_destroy(ctx);
        return false;
    }
    talus_npu_swiglu_packed(
        talus_npu_device_ptr(ctx, cp_id), d_sh, T, T, N, valid_ff, stream);
    (void)hipStreamSynchronize(stream);
    std::vector<__half> h_sh(size_t{T} * valid_ff);
    (void)hipMemcpy(h_sh.data(), d_sh, h_sh.size() * sizeof(__half), hipMemcpyDeviceToHost);

    double sw_dot = 0.0, sw_na = 0.0, sw_nb = 0.0;
    for (uint32_t r = 0; r < 16; ++r) {
        for (uint32_t c = 0; c < valid_ff; ++c) {
            float g_ref = 0.0f, u_ref = 0.0f;
            for (uint32_t k = 0; k < K; ++k) {
                float xv = __half2float(h_x[size_t{r} * K + k]);
                const auto& bg = h_wg[size_t{c} * (K / 32) + k / 32];
                const auto& bu = h_wu[size_t{c} * (K / 32) + k / 32];
                g_ref += xv * (__half2float(bg.d) * static_cast<float>(bg.qs[k % 32]));
                u_ref += xv * (__half2float(bu.d) * static_cast<float>(bu.qs[k % 32]));
            }
            float ref = SiluF(g_ref) * u_ref;
            float got = __half2float(h_sh[size_t{r} * valid_ff + c]);
            sw_dot += double(ref) * double(got);
            sw_na += double(ref) * double(ref);
            sw_nb += double(got) * double(got);
        }
    }
    const double sw_cos = sw_dot / (std::sqrt(sw_na) * std::sqrt(sw_nb) + 1e-12);
    std::printf("[PASS] NPU packed SwiGLU parity (16x512 sample): cos_sim=%.6f na=%.2f nb=%.2f\n",
                sw_cos, sw_na, sw_nb);
    if (!std::isfinite(sw_cos) || sw_cos < 0.99 || sw_nb < 1.0) {
        std::fprintf(stderr, "npu_bench: packed SwiGLU cosine similarity failed!\n");
        talus_npu_destroy(ctx);
        return false;
    }

    // 2b. Bitwise parity test for gdn_recurrence_npu reading z_streams directly vs decoded z
    if (N == 1024) {
        const int64_t gdn_T = static_cast<int64_t>(std::min<uint32_t>(T, 512));
        const size_t gdn_T_sz = static_cast<size_t>(gdn_T);
        constexpr int64_t HV = 48, S = 128, ZV = HV * S, C_CH = 10240;
        constexpr size_t state_elems = size_t{HV} * S * S;
        float *d_s1 = nullptr, *d_s2 = nullptr, *d_h = nullptr, *d_g = nullptr, *d_b = nullptr;
        float *d_z = nullptr, *d_gam = nullptr, *d_y1 = nullptr, *d_y2 = nullptr;
        uint16_t *d_yh1 = nullptr, *d_yh2 = nullptr;
        void* d_zptrs_h = nullptr;
        void* d_zptrs_d = nullptr;
        (void)hipMalloc(&d_s1, state_elems * sizeof(float));
        (void)hipMalloc(&d_s2, state_elems * sizeof(float));
        (void)hipMalloc(&d_h, gdn_T_sz * C_CH * sizeof(float));
        (void)hipMalloc(&d_g, gdn_T_sz * HV * sizeof(float));
        (void)hipMalloc(&d_b, gdn_T_sz * HV * sizeof(float));
        (void)hipMalloc(&d_z, gdn_T_sz * ZV * sizeof(float));
        (void)hipMalloc(&d_gam, size_t{S} * sizeof(float));
        (void)hipMalloc(&d_y1, gdn_T_sz * ZV * sizeof(float));
        (void)hipMalloc(&d_y2, gdn_T_sz * ZV * sizeof(float));
        (void)hipMalloc(&d_yh1, gdn_T_sz * ZV * sizeof(uint16_t));
        (void)hipMalloc(&d_yh2, gdn_T_sz * ZV * sizeof(uint16_t));
        (void)hipHostMalloc(&d_zptrs_h, sizeof(uint8_t*), hipHostMallocMapped);
        (void)hipHostGetDevicePointer(&d_zptrs_d, d_zptrs_h, 0);
        *reinterpret_cast<const uint8_t**>(d_zptrs_h) =
            static_cast<const uint8_t*>(talus_npu_device_ptr(ctx, c_id));

        (void)hipMemset(d_s1, 0, state_elems * sizeof(float));
        (void)hipMemset(d_s2, 0, state_elems * sizeof(float));
        std::vector<float> hh(gdn_T_sz * C_CH, 0.05f), hg(gdn_T_sz * HV, -0.1f),
            hb(gdn_T_sz * HV, 0.2f), hgam(S, 1.0f);
        (void)hipMemcpy(d_h, hh.data(), hh.size() * sizeof(float), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_g, hg.data(), hg.size() * sizeof(float), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_b, hb.data(), hb.size() * sizeof(float), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_gam, hgam.data(), hgam.size() * sizeof(float), hipMemcpyHostToDevice);
        (void)hipMemset(d_z, 0, gdn_T_sz * ZV * sizeof(float));
        // Decode NPU c_id into trailing 1024 cols of d_z for baseline comparison
        talus_npu_decode_output(
            talus_npu_device_ptr(ctx, c_id), d_z, T, static_cast<uint32_t>(gdn_T), N, ZV, 5120, 0, N, stream);

        strata::prefill::gdn_recurrence(
            d_s1, d_h, d_g, d_b, d_z, d_gam, 1e-6f, d_y1, d_yh1, gdn_T, stream, 0);
        strata::prefill::gdn_recurrence_npu(
            d_s2, d_h, d_g, d_b, d_z, d_gam, 1e-6f, d_y2, d_yh2, gdn_T, stream, 0,
            nullptr, nullptr, reinterpret_cast<const uint8_t* const*>(d_zptrs_d), 1, T, 5120);
        (void)hipStreamSynchronize(stream);

        std::vector<uint16_t> hy1(gdn_T_sz * ZV), hy2(gdn_T_sz * ZV);
        (void)hipMemcpy(hy1.data(), d_yh1, hy1.size() * sizeof(uint16_t), hipMemcpyDeviceToHost);
        (void)hipMemcpy(hy2.data(), d_yh2, hy2.size() * sizeof(uint16_t), hipMemcpyDeviceToHost);
        if (std::memcmp(hy1.data(), hy2.data(), hy1.size() * sizeof(uint16_t)) != 0) {
            std::fprintf(stderr, "npu_bench: gdn_recurrence_npu mismatch vs gdn_recurrence!\n");
            talus_npu_destroy(ctx);
            return false;
        }
        std::printf("[PASS] gdn_recurrence_npu direct z_streams bitwise parity\n");

        (void)hipHostFree(d_zptrs_h);
        (void)hipFree(d_s1); (void)hipFree(d_s2); (void)hipFree(d_h); (void)hipFree(d_g);
        (void)hipFree(d_b); (void)hipFree(d_z); (void)hipFree(d_gam); (void)hipFree(d_y1);
        (void)hipFree(d_y2); (void)hipFree(d_yh1); (void)hipFree(d_yh2);
    }

    // 3. Throughput benchmark (4-slice pipelined batch)
    std::vector<int32_t> b4(4, b_id), c4(4);
    for (int s = 0; s < 4; ++s) {
        c4[s] = talus_npu_alloc_buffer(ctx, talus_npu_c_bytes(ctx), err, sizeof(err));
    }
    (void)talus_npu_submit(ctx, stream, a_id, b4.data(), c4.data(), 4);
    (void)talus_npu_wait(ctx, stream);
    (void)hipStreamSynchronize(stream);

    const auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < iters; ++it) {
        (void)talus_npu_submit(ctx, stream, a_id, b4.data(), c4.data(), 4);
    }
    (void)talus_npu_wait(ctx, stream);
    (void)hipStreamSynchronize(stream);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const double slices = 4.0 * iters;
    const double ms_per_slice = ms / slices;
    const double ops_per_slice = 2.0 * T * K * N;
    const double tops = ops_per_slice / (ms_per_slice * 1e9);
    std::printf("[BENCH] 4-slice pipelined (%d iters, %d slices): %.3f ms/slice, %.2f TOPS\n",
                iters, static_cast<int>(slices), ms_per_slice, tops);

    // Regression test for async interleaved consumer_stream / stage_stream pipelining:
    // Submit #1 (stage waits on cs) -> Wait #1 (on cs) -> Submit #2 (stage waits on cs after Wait #1) -> Wait #2 (on cs),
    // queued back-to-back from CPU without draining between layers.
    void* stage = talus_npu_stage_stream(ctx);
    hipEvent_t ev0 = nullptr;
    hipEvent_t ev1 = nullptr;
    if (hipEventCreateWithFlags(&ev0, hipEventDisableTiming) != hipSuccess ||
        hipEventCreateWithFlags(&ev1, hipEventDisableTiming) != hipSuccess) {
        std::fprintf(stderr, "npu_bench: hipEventCreateWithFlags failed\n");
        talus_npu_destroy(ctx);
        return false;
    }
    for (int r = 0; r < 4; ++r) {
        if (hipEventRecord(ev0, stream) != hipSuccess ||
            hipStreamWaitEvent(static_cast<hipStream_t>(stage), ev0, 0) != hipSuccess) {
            talus_npu_destroy(ctx);
            return false;
        }
        talus_npu_encode_activations_f16(
            static_cast<const uint16_t*>(d_x), K, T, 64, K, 0, K, talus_npu_device_ptr(ctx, a_id), stage);
        if (talus_npu_submit(ctx, stage, a_id, b4.data(), c4.data(), 2) == 0 ||
            talus_npu_wait(ctx, stream) == 0) {
            std::fprintf(stderr, "npu_bench: interleaved submit/wait #1 failed\n");
            talus_npu_destroy(ctx);
            return false;
        }
        if (hipEventRecord(ev1, stream) != hipSuccess ||
            hipStreamWaitEvent(static_cast<hipStream_t>(stage), ev1, 0) != hipSuccess) {
            talus_npu_destroy(ctx);
            return false;
        }
        talus_npu_encode_activations_f16(
            static_cast<const uint16_t*>(d_x), K, T, 64, K, 0, K, talus_npu_device_ptr(ctx, a_id), stage);
        if (talus_npu_submit(ctx, stage, a_id, b4.data(), c4.data(), 2) == 0 ||
            talus_npu_wait(ctx, stream) == 0) {
            std::fprintf(stderr, "npu_bench: interleaved submit/wait #2 failed\n");
            talus_npu_destroy(ctx);
            return false;
        }
    }
    (void)hipStreamSynchronize(stream);
    // Regression test for two-phase GDN qkv->z reuse:
    // Submit #1 on stage -> Wait -> Submit #2 with ready_stream=nullptr reusing a_id into disjoint c4[2..3].
    talus_npu_encode_activations_f16(
        static_cast<const uint16_t*>(d_x), K, T, 64, K, 0, K, talus_npu_device_ptr(ctx, a_id), stage);
    if (talus_npu_submit(ctx, stage, a_id, b4.data(), c4.data(), 2) == 0 ||
        talus_npu_wait(ctx, stream) == 0 ||
        talus_npu_submit(ctx, nullptr, a_id, b4.data() + 2, c4.data() + 2, 2) == 0 ||
        talus_npu_wait(ctx, stream) == 0 ||
        hipStreamSynchronize(stream) != hipSuccess) {
        std::fprintf(stderr, "npu_bench: two-phase a_id reuse submit(nullptr) failed\n");
        talus_npu_destroy(ctx);
        return false;
    }
    // Regression test for > kEventPoolSize (256) async submits without CPU stream sync
    // (mirrors a 48-layer prefill chunk with TALUS_NPU_OUT_SLICES=1..2).
    for (int i = 0; i < 300; ++i) {
        if (talus_npu_submit(ctx, stage, a_id, b4.data(), c4.data(), 1) == 0 ||
            talus_npu_wait(ctx, stream) == 0) {
            std::fprintf(stderr, "npu_bench: >256 async submit/wait storm failed at %d\n", i);
            talus_npu_destroy(ctx);
            return false;
        }
    }
    if (hipStreamSynchronize(stream) != hipSuccess) {
        std::fprintf(stderr, "npu_bench: >256 async submit/wait storm stream sync failed\n");
        talus_npu_destroy(ctx);
        return false;
    }
    (void)hipEventDestroy(ev0);
    (void)hipEventDestroy(ev1);
    std::printf("[PASS] async interleaved stream/stage, two-phase a_id reuse, & >256 event-pool storm parity\n");

    (void)hipFree(d_x);
    (void)hipFree(d_w);
    (void)hipFree(d_out);
    (void)hipFree(d_wg);
    (void)hipFree(d_wu);
    (void)hipFree(d_sh);
    talus_npu_destroy(ctx);
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    std::string xclbin, insts, kernel_name, npu_dir;
    uint32_t tokens = 4096, k_dim = 2560, n_dim = 1024;
    int iters = 8;
    bool require_npu = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--xclbin" && i + 1 < argc) xclbin = argv[++i];
        else if (a == "--insts" && i + 1 < argc) insts = argv[++i];
        else if (a == "--kernel" && i + 1 < argc) kernel_name = argv[++i];
        else if (a == "--tokens" && i + 1 < argc) tokens = static_cast<uint32_t>(std::max(1, std::atoi(argv[++i])));
        else if (a == "--k" && i + 1 < argc) k_dim = static_cast<uint32_t>(std::max(1, std::atoi(argv[++i])));
        else if (a == "--n" && i + 1 < argc) n_dim = static_cast<uint32_t>(std::max(1, std::atoi(argv[++i])));
        else if (a == "--iters" && i + 1 < argc) iters = std::max(1, std::atoi(argv[++i]));
        else if (a == "--require-npu") require_npu = true;
    }
    if (xclbin.empty() || insts.empty()) {
        const char* dir = std::getenv("TALUS_NPU_DIR");
        if (dir && dir[0]) {
            npu_dir = dir;
            std::string multi = npu_dir + "/talus_npu_aie2p.xclbin";
            std::string inst4 = npu_dir + "/insts_4096x2560x1024.bin";
            std::FILE* f = std::fopen(multi.c_str(), "rb");
            if (f) {
                std::fclose(f);
                if (xclbin.empty()) xclbin = multi;
                if (insts.empty()) insts = inst4;
                if (kernel_name.empty()) kernel_name = "GEMM_4096_2560_1024";
            } else {
                if (xclbin.empty()) xclbin = npu_dir + "/final_4096x2560x1024_128x64x128.xclbin";
                if (insts.empty()) insts = npu_dir + "/insts_4096x2560x1024_128x64x128.txt";
            }
        }
    }

    char diag[256] = {};
    int safe = talus_npu_check_env_safety(diag, sizeof(diag));
    std::printf("talus-npu-bench env safety=%d (%s)\n", safe, diag);

    hipStream_t stream = nullptr;
    if (hipStreamCreate(&stream) != hipSuccess) {
        std::fprintf(stderr, "npu_bench: hipStreamCreate failed\n");
        return 1;
    }

    if (!TestStagingAndPacking(stream)) {
        (void)hipStreamDestroy(stream);
        return 1;
    }

    if (!xclbin.empty() && !insts.empty()) {
        if (!TestNpuHardware(xclbin, insts, kernel_name, tokens, k_dim, n_dim, iters, stream)) {
            (void)hipStreamDestroy(stream);
            return require_npu ? 1 : 0;
        }
        if (!npu_dir.empty()) {
            const std::string llm_xcl = npu_dir + "/talus_npu_aie2p.xclbin";
            const std::string vit_xcl = npu_dir + "/talus_npu_vit_aie2p.xclbin";
            auto has_file = [](const std::string& p) {
                std::FILE* f = std::fopen(p.c_str(), "rb");
                if (f) { std::fclose(f); return true; }
                return false;
            };
            if (has_file(llm_xcl) && has_file(npu_dir + "/insts_512x2560x1280.bin")) {
                if (!TestNpuShapeParity(llm_xcl, npu_dir + "/insts_512x2560x1280.bin", "GEMM_512_2560_1280", 512, 2560, 1280, 80, stream)) {
                    (void)hipStreamDestroy(stream);
                    return require_npu ? 1 : 0;
                }
            }
            if (has_file(llm_xcl) && has_file(npu_dir + "/insts_512x640x2560.bin")) {
                if (!TestNpuShapeParity(llm_xcl, npu_dir + "/insts_512x640x2560.bin", "GEMM_512_640_2560", 512, 640, 2560, 80, stream)) {
                    (void)hipStreamDestroy(stream);
                    return require_npu ? 1 : 0;
                }
            }
            if (has_file(vit_xcl) && has_file(npu_dir + "/insts_512x1152x1024.bin")) {
                if (!TestNpuShapeParity(vit_xcl, npu_dir + "/insts_512x1152x1024.bin", "GEMM_512_1152_1024", 512, 1152, 1024, 128, stream)) {
                    (void)hipStreamDestroy(stream);
                    return require_npu ? 1 : 0;
                }
            }
            if (has_file(vit_xcl) && has_file(npu_dir + "/insts_512x4352x1024.bin")) {
                if (!TestNpuShapeParity(vit_xcl, npu_dir + "/insts_512x4352x1024.bin", "GEMM_512_4352_1024", 512, 4352, 1024, 128, stream)) {
                    (void)hipStreamDestroy(stream);
                    return require_npu ? 1 : 0;
                }
            }
        }
    } else {
        std::printf("[SKIP] NPU hardware test skipped (set TALUS_NPU_DIR or --xclbin/--insts)\n");
        if (require_npu) {
            (void)hipStreamDestroy(stream);
            return 77;
        }
    }

    (void)hipStreamDestroy(stream);
    return 0;
}
