// tests/hip/inkling2_kernels_test.cpp - Unit parity tests for libtalus_kernels_inkling2.so
// Compares every tki_* HIP kernel against exact FP32 CPU reference math.
// SPDX-License-Identifier: MIT

#include "talus_inkling2_kernels.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK_HIP(expr)                                                          \
    do {                                                                         \
        hipError_t _e = (expr);                                                  \
        if (_e != hipSuccess) {                                                  \
            std::fprintf(stderr, "HIP error %d (%s) at %s:%d\n",                 \
                         int(_e), hipGetErrorString(_e), __FILE__, __LINE__);    \
            std::exit(1);                                                        \
        }                                                                        \
    } while (0)

static float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) mx = std::max(mx, std::fabs(a[i] - b[i]));
    return mx;
}

static std::vector<float> make_vec(size_t n, uint32_t seed, float scale = 0.5f) {
    std::vector<float> v(n);
    uint32_t s = seed;
    for (size_t i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        v[i] = (static_cast<float>(s >> 8) / 16777216.0f * 2.0f - 1.0f) * scale;
    }
    return v;
}

static void ref_rms(const float* x, const float* w, float* out, int n, float eps) {
    float ss = 0.0f;
    for (int i = 0; i < n; ++i) ss += x[i] * x[i];
    float inv = 1.0f / std::sqrt(ss / float(n) + eps);
    for (int i = 0; i < n; ++i) out[i] = x[i] * inv * (w ? w[i] : 1.0f);
}

static void test_attn_res_and_loop_ctrl() {
    const int M = 2, D = 256, rank = 64, n_blocks = 3;
    const float eps = 1e-6f;
    auto b0 = make_vec(M * D, 1);
    auto b1 = make_vec(M * D, 2);
    auto b2 = make_vec(M * D, 3);
    auto cur = make_vec(M * D, 4);
    auto q4 = make_vec(4 * D, 5);
    auto nw = make_vec(D, 6, 1.0f);

    // CPU reference for nq=4
    std::vector<float> ref_out(M * 4 * D, 0.0f);
    for (int m = 0; m < M; ++m) {
        std::vector<const float*> st = {b0.data() + m * D, b1.data() + m * D, b2.data() + m * D, cur.data() + m * D};
        std::vector<std::vector<float>> nr(4, std::vector<float>(D));
        for (int s = 0; s < 4; ++s) ref_rms(st[s], nullptr, nr[s].data(), D, eps);
        for (int q = 0; q < 4; ++q) {
            float sc[4], mx = -1e30f, sum = 0.0f;
            for (int s = 0; s < 4; ++s) {
                float d = 0.0f;
                for (int i = 0; i < D; ++i) d += nr[s][i] * q4[q * D + i];
                sc[s] = d / std::sqrt(float(D));
                mx = std::max(mx, sc[s]);
            }
            for (int s = 0; s < 4; ++s) { sc[s] = std::exp(sc[s] - mx); sum += sc[s]; }
            for (int s = 0; s < 4; ++s) {
                float w = sc[s] / sum;
                for (int i = 0; i < D; ++i) ref_out[(m * 4 + q) * D + i] += w * nr[s][i];
            }
        }
    }

    float *db0, *db1, *db2, *dcur, *dq4, *dout;
    CHECK_HIP(hipMalloc(&db0, M * D * 4)); CHECK_HIP(hipMalloc(&db1, M * D * 4));
    CHECK_HIP(hipMalloc(&db2, M * D * 4)); CHECK_HIP(hipMalloc(&dcur, M * D * 4));
    CHECK_HIP(hipMalloc(&dq4, 4 * D * 4)); CHECK_HIP(hipMalloc(&dout, M * 4 * D * 4));
    CHECK_HIP(hipMemcpy(db0, b0.data(), M * D * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(db1, b1.data(), M * D * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(db2, b2.data(), M * D * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dcur, cur.data(), M * D * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dq4, q4.data(), 4 * D * 4, hipMemcpyHostToDevice));

    tki_block_ptrs12_t bp{};
    bp.p[0] = db0; bp.p[1] = db1; bp.p[2] = db2;
    CHECK_HIP(hipError_t(tki_attn_res_mix_multi(bp, n_blocks, dcur, dq4, dout, M, 4, D, eps, nullptr)));
    CHECK_HIP(hipDeviceSynchronize());
    std::vector<float> got(M * 4 * D);
    CHECK_HIP(hipMemcpy(got.data(), dout, got.size() * 4, hipMemcpyDeviceToHost));
    float diff = max_abs_diff(ref_out, got);
    std::printf("attn_res_mix_multi(4): max_diff=%.3e\n", diff);
    if (diff > 1e-4f) std::exit(2);

    // Loop ctrl F32 test
    auto wd = make_vec(rank * 2 * D, 10, 0.2f);
    auto wg = make_vec(D * rank, 11, 0.2f);
    auto wf = make_vec(D * rank, 12, 0.2f);
    std::vector<float> ref_lc(M * D);
    for (int m = 0; m < M; ++m) {
        std::vector<float> nc(D), nm(D), g(rank, 0.0f);
        ref_rms(cur.data() + m * D, nullptr, nc.data(), D, eps);
        ref_rms(ref_out.data() + (m * 4 + 3) * D, nullptr, nm.data(), D, eps);
        for (int r = 0; r < rank; ++r) {
            float s = 0.0f;
            for (int i = 0; i < D; ++i) s += wd[r * 2 * D + i] * nc[i] + wd[r * 2 * D + D + i] * nm[i];
            g[r] = s;
        }
        for (int i = 0; i < D; ++i) {
            float ga = 0.0f, fa = 0.0f;
            for (int r = 0; r < rank; ++r) { ga += wg[i * rank + r] * g[r]; fa += wf[i * rank + r] * g[r]; }
            ref_lc[m * D + i] = (1.0f - std::tanh(fa)) * cur[m * D + i] + std::tanh(ga) * ref_out[(m * 4 + 3) * D + i];
        }
    }
    float *dwd, *dwg, *dwf, *dinv, *dgate, *dlc;
    CHECK_HIP(hipMalloc(&dwd, wd.size() * 4)); CHECK_HIP(hipMalloc(&dwg, wg.size() * 4));
    CHECK_HIP(hipMalloc(&dwf, wf.size() * 4)); CHECK_HIP(hipMalloc(&dinv, 2 * M * 4));
    CHECK_HIP(hipMalloc(&dgate, M * rank * 4)); CHECK_HIP(hipMalloc(&dlc, M * D * 4));
    CHECK_HIP(hipMemcpy(dwd, wd.data(), wd.size() * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dwg, wg.data(), wg.size() * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dwf, wf.data(), wf.size() * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipError_t(tki_loop_ctrl_step(dcur, dout, 4, 3, dwd, dwg, dwf, 0, dinv, dgate, dlc, M, D, rank, eps, nullptr)));
    CHECK_HIP(hipDeviceSynchronize());
    std::vector<float> got_lc(M * D);
    CHECK_HIP(hipMemcpy(got_lc.data(), dlc, got_lc.size() * 4, hipMemcpyDeviceToHost));
    float ldiff = max_abs_diff(ref_lc, got_lc);
    std::printf("loop_ctrl_step(f32):   max_diff=%.3e\n", ldiff);
    if (ldiff > 1e-4f) std::exit(3);

    CHECK_HIP(hipFree(db0)); CHECK_HIP(hipFree(db1)); CHECK_HIP(hipFree(db2));
    CHECK_HIP(hipFree(dcur)); CHECK_HIP(hipFree(dq4)); CHECK_HIP(hipFree(dout));
    CHECK_HIP(hipFree(dwd)); CHECK_HIP(hipFree(dwg)); CHECK_HIP(hipFree(dwf));
    CHECK_HIP(hipFree(dinv)); CHECK_HIP(hipFree(dgate)); CHECK_HIP(hipFree(dlc));
}

static void test_shortconv_and_attn() {
    const int T = 6, n_head = 24, n_kv = 8, head_dim = 128, d_rel = 16, rel_extent = 32, swa_win = 1024;
    const int kv_dim = n_kv * head_dim;
    const int q_dim = n_head * head_dim;

    // ShortConv4 dynamic seq parity
    auto cur = make_vec(T * kv_dim, 20);
    auto sw = make_vec(kv_dim * 4, 21);
    auto dyn = make_vec(T * n_kv * 4, 22);
    std::vector<float> h_hist(3 * kv_dim, 0.0f), ref_sc(T * kv_dim);
    for (int t = 0; t < T; ++t) {
        for (int c = 0; c < kv_dim; ++c) {
            float x = cur[t * kv_dim + c];
            const float* w = &sw[c * 4];
            float acc = h_hist[0 * kv_dim + c] * w[0] + h_hist[1 * kv_dim + c] * w[1]
                      + h_hist[2 * kv_dim + c] * w[2] + x * w[3];
            const float* dt = &dyn[(t * n_kv + c / head_dim) * 4];
            acc += x * dt[0] + h_hist[2 * kv_dim + c] * dt[1] + h_hist[1 * kv_dim + c] * dt[2] + h_hist[0 * kv_dim + c] * dt[3];
            ref_sc[t * kv_dim + c] = (x + acc) / 3.0f;
            h_hist[0 * kv_dim + c] = h_hist[1 * kv_dim + c];
            h_hist[1 * kv_dim + c] = h_hist[2 * kv_dim + c];
            h_hist[2 * kv_dim + c] = x;
        }
    }
    float *dcur, *dsw, *ddyn, *dhist, *dsc;
    CHECK_HIP(hipMalloc(&dcur, cur.size() * 4)); CHECK_HIP(hipMalloc(&dsw, sw.size() * 4));
    CHECK_HIP(hipMalloc(&ddyn, dyn.size() * 4)); CHECK_HIP(hipMalloc(&dhist, 3 * kv_dim * 4));
    CHECK_HIP(hipMalloc(&dsc, ref_sc.size() * 4));
    CHECK_HIP(hipMemcpy(dcur, cur.data(), cur.size() * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dsw, sw.data(), sw.size() * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(ddyn, dyn.data(), dyn.size() * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemset(dhist, 0, 3 * kv_dim * 4));
    CHECK_HIP(hipError_t(tki_sconv4_seq(dcur, dsw, ddyn, dhist, dsc, T, kv_dim, n_kv, nullptr)));
    CHECK_HIP(hipDeviceSynchronize());
    std::vector<float> got_sc(ref_sc.size());
    CHECK_HIP(hipMemcpy(got_sc.data(), dsc, got_sc.size() * 4, hipMemcpyDeviceToHost));
    float sdiff = max_abs_diff(ref_sc, got_sc);
    std::printf("sconv4_seq(dynamic):   max_diff=%.3e\n", sdiff);
    if (sdiff > 1e-5f) std::exit(4);

    // RelPos Sink GQA prefill F16 parity
    auto q = make_vec(T * q_dim, 30);
    auto r = make_vec(T * n_head * d_rel, 31);
    auto k = make_vec(T * kv_dim, 32);
    auto v = make_vec(T * kv_dim, 33);
    auto sinks = make_vec(T * n_head, 34);
    auto gate = make_vec(T * q_dim, 35);
    auto rel_t = make_vec(rel_extent * d_rel, 36);

    std::vector<float> ref_ao(T * q_dim, 0.0f);
    const float sc_a = 1.0f / std::sqrt(float(head_dim));
    const int n_rep = n_head / n_kv;
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < n_head; ++h) {
            int kvh = h / n_rep;
            float hm = sinks[t * n_head + h], hs = 1.0f;
            float* oh = &ref_ao[(t * n_head + h) * head_dim];
            for (int kp = 0; kp <= t; ++kp) {
                float dot = 0.0f;
                for (int j = 0; j < head_dim; ++j) dot += q[(t * n_head + h) * head_dim + j] * k[(kp * n_kv + kvh) * head_dim + j];
                float rb = 0.0f;
                int dist = t - kp;
                if (dist < rel_extent) {
                    for (int rc = 0; rc < d_rel; ++rc) rb += r[(t * n_head + h) * d_rel + rc] * rel_t[dist * d_rel + rc];
                }
                float sc = dot * sc_a + rb;
                if (sc > hm) {
                    float eo = std::exp(hm - sc);
                    hs = hs * eo + 1.0f;
                    for (int j = 0; j < head_dim; ++j) oh[j] = oh[j] * eo + v[(kp * n_kv + kvh) * head_dim + j];
                    hm = sc;
                } else {
                    float w = std::exp(sc - hm);
                    hs += w;
                    for (int j = 0; j < head_dim; ++j) oh[j] += w * v[(kp * n_kv + kvh) * head_dim + j];
                }
            }
            for (int j = 0; j < head_dim; ++j) {
                float sig = 1.0f / (1.0f + std::exp(-gate[(t * n_head + h) * head_dim + j]));
                oh[j] = (oh[j] / hs) * sig;
            }
        }
    }

    float *dq, *dr, *dk, *dv, *dsink, *dgate, *drel, *dao;
    void *dkb, *dvb;
    CHECK_HIP(hipMalloc(&dq, q.size() * 4)); CHECK_HIP(hipMalloc(&dr, r.size() * 4));
    CHECK_HIP(hipMalloc(&dk, k.size() * 4)); CHECK_HIP(hipMalloc(&dv, v.size() * 4));
    CHECK_HIP(hipMalloc(&dsink, sinks.size() * 4)); CHECK_HIP(hipMalloc(&dgate, gate.size() * 4));
    CHECK_HIP(hipMalloc(&drel, rel_t.size() * 4)); CHECK_HIP(hipMalloc(&dao, ref_ao.size() * 4));
    CHECK_HIP(hipMalloc(&dkb, T * kv_dim * 2)); CHECK_HIP(hipMalloc(&dvb, T * kv_dim * 2));
    CHECK_HIP(hipMemcpy(dq, q.data(), q.size() * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dr, r.data(), r.size() * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dk, k.data(), k.size() * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dv, v.data(), v.size() * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dsink, sinks.data(), sinks.size() * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dgate, gate.data(), gate.size() * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(drel, rel_t.data(), rel_t.size() * 4, hipMemcpyHostToDevice));

    CHECK_HIP(hipError_t(tki_kv_store_seq(dk, dv, dkb, dvb, nullptr, nullptr, nullptr, 0, T, n_kv, head_dim, T, 0, TKI_KV_F16, 0, nullptr)));
    CHECK_HIP(hipError_t(tki_attn_prefill_seq(dq, dr, dsink, dgate, drel, dkb, dvb, nullptr, nullptr, nullptr, dao,
                                              0, T, n_head, n_kv, head_dim, d_rel, rel_extent, swa_win, T, 0, TKI_KV_F16, 0, nullptr)));
    CHECK_HIP(hipDeviceSynchronize());
    std::vector<float> got_ao(ref_ao.size());
    CHECK_HIP(hipMemcpy(got_ao.data(), dao, got_ao.size() * 4, hipMemcpyDeviceToHost));
    float adiff = max_abs_diff(ref_ao, got_ao);
    std::printf("attn_prefill_seq(f16): max_diff=%.3e\n", adiff);
    if (adiff > 1e-3f) std::exit(5);

    CHECK_HIP(hipFree(dcur)); CHECK_HIP(hipFree(dsw)); CHECK_HIP(hipFree(ddyn));
    CHECK_HIP(hipFree(dhist)); CHECK_HIP(hipFree(dsc));
    CHECK_HIP(hipFree(dq)); CHECK_HIP(hipFree(dr)); CHECK_HIP(hipFree(dk)); CHECK_HIP(hipFree(dv));
    CHECK_HIP(hipFree(dsink)); CHECK_HIP(hipFree(dgate)); CHECK_HIP(hipFree(drel)); CHECK_HIP(hipFree(dao));
    CHECK_HIP(hipFree(dkb)); CHECK_HIP(hipFree(dvb));
}

static void test_route_situ_nvfp4() {
    const int T = 4, E = 128, K = 8;
    auto logits = make_vec(T * E, 40, 2.0f);
    auto bias = make_vec(E, 41, 0.2f);
    float *dlog, *dbias, *dw;
    int32_t *dids;
    CHECK_HIP(hipMalloc(&dlog, logits.size() * 4)); CHECK_HIP(hipMalloc(&dbias, bias.size() * 4));
    CHECK_HIP(hipMalloc(&dids, T * K * 4)); CHECK_HIP(hipMalloc(&dw, T * K * 4));
    CHECK_HIP(hipMemcpy(dlog, logits.data(), logits.size() * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dbias, bias.data(), bias.size() * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipError_t(tki_route_sigmoid_bias_topk(dlog, dbias, dids, dw, T, E, K, 8.0f, nullptr)));
    CHECK_HIP(hipDeviceSynchronize());
    std::vector<int32_t> gids(T * K); std::vector<float> gw(T * K);
    CHECK_HIP(hipMemcpy(gids.data(), dids, T * K * 4, hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(gw.data(), dw, T * K * 4, hipMemcpyDeviceToHost));
    for (int t = 0; t < T; ++t) {
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) sum += gw[t * K + k];
        if (std::fabs(sum - 8.0f) > 1e-4f) { std::fprintf(stderr, "route weight sum %.6f != 8\n", sum); std::exit(6); }
    }
    std::printf("route_sigmoid_bias_topk: OK (weight sum = 8.0)\n");

    // SITU interleaved
    const int inter = 1152;
    auto gu = make_vec(T * 2 * inter, 50, 3.0f);
    std::vector<float> ref_si(T * inter);
    for (int i = 0; i < T * inter; ++i) {
        float g = gu[2 * i], u = gu[2 * i + 1];
        ref_si[i] = (4.0f * std::tanh(g / 4.0f) / (1.0f + std::exp(-g))) * (25.0f * std::tanh(u / 25.0f));
    }
    float *dgu, *dsi;
    CHECK_HIP(hipMalloc(&dgu, gu.size() * 4)); CHECK_HIP(hipMalloc(&dsi, ref_si.size() * 4));
    CHECK_HIP(hipMemcpy(dgu, gu.data(), gu.size() * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipError_t(tki_situ_interleaved(dgu, dsi, T, inter, 4.0f, 25.0f, nullptr)));
    CHECK_HIP(hipDeviceSynchronize());
    std::vector<float> got_si(ref_si.size());
    CHECK_HIP(hipMemcpy(got_si.data(), dsi, got_si.size() * 4, hipMemcpyDeviceToHost));
    float sidiff = max_abs_diff(ref_si, got_si);
    std::printf("situ_interleaved:      max_diff=%.3e\n", sidiff);
    if (sidiff > 1e-5f) std::exit(7);

    CHECK_HIP(hipFree(dlog)); CHECK_HIP(hipFree(dbias)); CHECK_HIP(hipFree(dids)); CHECK_HIP(hipFree(dw));
    CHECK_HIP(hipFree(dgu)); CHECK_HIP(hipFree(dsi));
}

int main() {
    if (tki_abi_version() != TKI_ABI_VERSION) {
        std::fprintf(stderr, "ABI mismatch\n");
        return 1;
    }
    test_attn_res_and_loop_ctrl();
    test_shortconv_and_attn();
    test_route_situ_nvfp4();
    std::printf("inkling2_kernels_test: ALL PASS\n");
    return 0;
}
