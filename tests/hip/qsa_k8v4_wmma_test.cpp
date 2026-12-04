#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_prompt_attn.hpp"

using namespace strata::kernels;

namespace {

uint16_t f32_to_f16_bits(float x) {
    __half h = __float2half_rn(x);
    uint16_t b = 0;
    std::memcpy(&b, &h, sizeof(b));
    return b;
}

float det_rand(uint64_t& s) {
    s = s * 6364136223846793005ULL + 1442695040888963407ULL;
    const int32_t v = static_cast<int32_t>((s >> 33) & 0xFFFF) - 32768;
    return static_cast<float>(v) / 32768.0f;
}

bool run_case(int page_size, int n_q, int cap, int width, bool mask_some, int pipe, int fast, bool bench_only) {
    QsaShapes s{};
    s.n_head = 24;
    s.n_head_kv = 2;
    s.head_dim = 256;
    s.page_size = page_size;

    const int n_pages = 64;
    const int n_kv_heads = static_cast<int>(s.n_head_kv);
    const int hd = static_cast<int>(s.head_dim);
    const size_t total_rows = static_cast<size_t>(n_pages) * n_kv_heads * page_size;
    const size_t q4_row_bytes = kv_q4_bytes_per_head(hd);

    uint64_t rng = 0x9e3779b97f4a7c15ULL ^ (page_size * 131 + width * 17 + pipe * 7 + fast);

    std::vector<float> h_q(static_cast<size_t>(n_q) * s.n_head * hd);
    for (auto& x : h_q) x = det_rand(rng) * 1.5f;

    std::vector<int8_t> h_kq(total_rows * hd);
    std::vector<uint16_t> h_ks(total_rows * (hd / KV_Q8_GROUP));
    std::vector<uint8_t> h_vq4(total_rows * q4_row_bytes);

    for (size_t r = 0; r < total_rows; ++r) {
        for (int g = 0; g < hd / KV_Q8_GROUP; ++g) {
            h_ks[r * (hd / KV_Q8_GROUP) + g] = f32_to_f16_bits(0.02f + 0.04f * std::fabs(det_rand(rng)));
        }
        for (int d = 0; d < hd; ++d) {
            int qv = static_cast<int>(std::lrintf(det_rand(rng) * 110.0f));
            h_kq[r * hd + d] = static_cast<int8_t>(std::max(-127, std::min(127, qv)));
        }
        for (int b = 0; b < hd / QK4_0; ++b) {
            block_q4_0 blk{};
            blk.d = f32_to_f16_bits(0.05f + 0.25f * std::fabs(det_rand(rng)));
            for (int j = 0; j < QK4_0 / 2; ++j) {
                const uint8_t lo = static_cast<uint8_t>(static_cast<int>(std::fabs(det_rand(rng)) * 15.9f) & 0x0F);
                const uint8_t hi = static_cast<uint8_t>(static_cast<int>(std::fabs(det_rand(rng)) * 15.9f) & 0x0F);
                blk.qs[j] = static_cast<uint8_t>(lo | (hi << 4));
            }
            std::memcpy(h_vq4.data() + r * q4_row_bytes + b * sizeof(block_q4_0), &blk, sizeof(block_q4_0));
        }
    }

    const int max_logical_pages = (cap + page_size - 1) / page_size + 4;
    std::vector<int32_t> h_pt(max_logical_pages);
    for (int p = 0; p < max_logical_pages; ++p) {
        if (mask_some && (p % 7 == 3)) h_pt[p] = -1;
        else h_pt[p] = (p * 13 + 5) % n_pages;
    }

    std::vector<int32_t> h_ids(static_cast<size_t>(n_q) * cap, 0);
    std::vector<int32_t> h_steps(static_cast<size_t>(n_q) * kStepCount, 0);
    const int max_cell = max_logical_pages * page_size;
    for (int q_i = 0; q_i < n_q; ++q_i) {
        const int w = std::max(1, width - (q_i % 5));
        h_steps[q_i * kStepCount + kStepWidth] = w;
        for (int c = 0; c < w; ++c) {
            h_ids[static_cast<size_t>(q_i) * cap + c] = (q_i * 7 + c * 3) % max_cell;
        }
    }

    float *d_q = nullptr, *d_attn_ref = nullptr, *d_attn_wmma = nullptr, *d_scratch = nullptr;
    int8_t* d_kq = nullptr;
    uint16_t* d_ks = nullptr;
    uint8_t* d_vq4 = nullptr;
    int32_t *d_pt = nullptr, *d_ids = nullptr, *d_steps = nullptr;

    const uint64_t scratch_floats = qsa_decode_attn_scratch_floats(cap, s) * n_q;
    (void)hipMalloc(&d_q, h_q.size() * sizeof(float));
    (void)hipMalloc(&d_attn_ref, h_q.size() * sizeof(float));
    (void)hipMalloc(&d_attn_wmma, h_q.size() * sizeof(float));
    (void)hipMalloc(&d_scratch, scratch_floats * sizeof(float));
    (void)hipMalloc(&d_kq, h_kq.size());
    (void)hipMalloc(&d_ks, h_ks.size() * sizeof(uint16_t));
    (void)hipMalloc(&d_vq4, h_vq4.size());
    (void)hipMalloc(&d_pt, h_pt.size() * sizeof(int32_t));
    (void)hipMalloc(&d_ids, h_ids.size() * sizeof(int32_t));
    (void)hipMalloc(&d_steps, h_steps.size() * sizeof(int32_t));

    (void)hipMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_kq, h_kq.data(), h_kq.size(), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_ks, h_ks.data(), h_ks.size() * sizeof(uint16_t), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_vq4, h_vq4.data(), h_vq4.size(), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_pt, h_pt.data(), h_pt.size() * sizeof(int32_t), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_steps, h_steps.data(), h_steps.size() * sizeof(int32_t), hipMemcpyHostToDevice);

    QsaAttnPools pools{};
    pools.k_q = d_kq;
    pools.k_scale = d_ks;
    pools.v_q4 = d_vq4;
    pools.page_table = d_pt;

    hipStream_t st = nullptr;
    (void)hipStreamCreate(&st);

    qsa_decode_attn_batch(d_q, pools, d_ids, d_steps, cap, s, d_scratch, d_attn_ref, n_q, st);
    (void)hipStreamSynchronize(st);

    qsa_prompt_attn_force(pipe, fast);
    const bool launched = qsa_prompt_attn_batch(d_q, pools, d_ids, d_steps, cap, s, d_attn_wmma, n_q, st);
    (void)hipStreamSynchronize(st);
    if (!launched) {
        std::fprintf(stderr, "qsa_prompt_attn_batch returned false for k8v4 (pipe=%d fast=%d ps=%d)\n",
                     pipe, fast, page_size);
        return false;
    }

    std::vector<float> h_ref(h_q.size()), h_got(h_q.size());
    (void)hipMemcpy(h_ref.data(), d_attn_ref, h_ref.size() * sizeof(float), hipMemcpyDeviceToHost);
    (void)hipMemcpy(h_got.data(), d_attn_wmma, h_got.size() * sizeof(float), hipMemcpyDeviceToHost);

    double dot = 0.0, na = 0.0, nb = 0.0, max_abs = 0.0;
    for (size_t i = 0; i < h_ref.size(); ++i) {
        const double r = h_ref[i];
        const double g = h_got[i];
        if (!std::isfinite(g)) {
            std::fprintf(stderr, "non-finite output at %zu\n", i);
            return false;
        }
        dot += r * g;
        na += r * r;
        nb += g * g;
        max_abs = std::max(max_abs, std::fabs(r - g));
    }
    const double cos_sim = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-30);
    const double tol = fast ? 5e-3 : 1e-3;
    std::printf("[%s] k8v4 ps=%d n_q=%d cap=%d w=%d mask=%d pipe=%d fast=%d -> cos_sim=%.7f max_abs=%.6f\n",
                (cos_sim > 0.9999 && max_abs < tol) ? "PASS" : "FAIL",
                page_size, n_q, cap, width, mask_some ? 1 : 0, pipe, fast, cos_sim, max_abs);

    if (bench_only) {
        hipEvent_t e0 = nullptr, e1 = nullptr;
        (void)hipEventCreate(&e0);
        (void)hipEventCreate(&e1);
        for (int w = 0; w < 3; ++w) {
            qsa_decode_attn_batch(d_q, pools, d_ids, d_steps, cap, s, d_scratch, d_attn_ref, n_q, st);
            (void)qsa_prompt_attn_batch(d_q, pools, d_ids, d_steps, cap, s, d_attn_wmma, n_q, st);
        }
        (void)hipStreamSynchronize(st);
        const int iters = 10;
        (void)hipEventRecord(e0, st);
        for (int it = 0; it < iters; ++it) {
            qsa_decode_attn_batch(d_q, pools, d_ids, d_steps, cap, s, d_scratch, d_attn_ref, n_q, st);
        }
        (void)hipEventRecord(e1, st);
        (void)hipEventSynchronize(e1);
        float ms_ref = 0.0f;
        (void)hipEventElapsedTime(&ms_ref, e0, e1);

        (void)hipEventRecord(e0, st);
        for (int it = 0; it < iters; ++it) {
            (void)qsa_prompt_attn_batch(d_q, pools, d_ids, d_steps, cap, s, d_attn_wmma, n_q, st);
        }
        (void)hipEventRecord(e1, st);
        (void)hipEventSynchronize(e1);
        float ms_wmma = 0.0f;
        (void)hipEventElapsedTime(&ms_wmma, e0, e1);
        std::printf("[BENCH] k8v4 n_q=%d width=%d: decode_fallback=%.3f ms, wmma=%.3f ms (%.2fx)\n",
                    n_q, width, ms_ref / iters, ms_wmma / iters, ms_ref / ms_wmma);
        (void)hipEventDestroy(e0);
        (void)hipEventDestroy(e1);
    }

    (void)hipStreamDestroy(st);
    (void)hipFree(d_q);
    (void)hipFree(d_attn_ref);
    (void)hipFree(d_attn_wmma);
    (void)hipFree(d_scratch);
    (void)hipFree(d_kq);
    (void)hipFree(d_ks);
    (void)hipFree(d_vq4);
    (void)hipFree(d_pt);
    (void)hipFree(d_ids);
    (void)hipFree(d_steps);
    return cos_sim > 0.9999 && max_abs < tol;
}

}  // namespace

int main() {
    setenv("STRATA_HIP_WMMA", "1", 1);
    bool ok = true;
    ok &= run_case(64, 32, 512, 500, false, 1, 0, false);
    ok &= run_case(64, 32, 512, 500, true, 1, 0, false);
    ok &= run_case(64, 32, 512, 500, false, 1, 1, false);
    ok &= run_case(64, 32, 512, 500, true, 2, 1, false);
    ok &= run_case(48, 32, 512, 411, true, 2, 1, false);
    ok &= run_case(64, 512, 2048, 2048, false, 1, 0, true);
    ok &= run_case(64, 512, 2048, 2048, false, 2, 1, true);
    return ok ? 0 : 1;
}
