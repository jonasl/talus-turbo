// tests/hip/inkling2_kernels_test.cpp - Unit parity tests for libtalus_kernels_inkling2.so
// Compares every tki_* HIP kernel against exact FP32 CPU reference math.
// SPDX-License-Identifier: MIT

#include "talus_inkling2_kernels.h"

#include <hip/hip_fp16.h>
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

    // GQA-3 Shared Split-KV verify (T=6, n_split=8) & decode (last token, n_split=8) parity!
    float* dsplit = nullptr;
    int32_t* dpos = nullptr;
    std::vector<int32_t> hpos(T);
    for (int t = 0; t < T; ++t) hpos[t] = t;
    CHECK_HIP(hipMalloc(&dsplit, T * n_head * 8 * (head_dim + 2) * 4));
    CHECK_HIP(hipMalloc(&dpos, T * 4));
    CHECK_HIP(hipMemcpy(dpos, hpos.data(), T * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemset(dao, 0, ref_ao.size() * 4));
    CHECK_HIP(hipError_t(tki_attn_prefill_seq_dev_split(
        dq, dr, dsink, dgate, drel, dkb, dvb, nullptr, nullptr, nullptr, dsplit, dao,
        dpos, T, n_head, n_kv, head_dim, d_rel, rel_extent, swa_win, T, 0, TKI_KV_F16, 0, 8, nullptr)));
    CHECK_HIP(hipDeviceSynchronize());
    CHECK_HIP(hipMemcpy(got_ao.data(), dao, got_ao.size() * 4, hipMemcpyDeviceToHost));
    float avdiff = max_abs_diff(ref_ao, got_ao);
    std::printf("attn_verify_gqa3_split:max_diff=%.3e\n", avdiff);
    if (avdiff > 1e-3f) std::exit(6);

    tki_attn_slot_desc_t hdesc{};
    hdesc.k_buf = dkb; hdesc.v_buf = dvb; hdesc.k_scale = nullptr; hdesc.v_scale = nullptr;
    hdesc.page_table = nullptr; hdesc.pos = T - 1; hdesc.kv_cap = T;
    tki_attn_slot_desc_t* ddesc = nullptr;
    CHECK_HIP(hipMalloc(&ddesc, sizeof(hdesc)));
    CHECK_HIP(hipMemcpy(ddesc, &hdesc, sizeof(hdesc), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemset(dao, 0, q_dim * 4));
    CHECK_HIP(hipError_t(tki_attn_decode_slots_split(
        dq + (T - 1) * q_dim, dr + (T - 1) * n_head * d_rel, dsink + (T - 1) * n_head,
        dgate + (T - 1) * q_dim, drel, ddesc, dsplit, dao,
        1, n_head, n_kv, head_dim, d_rel, rel_extent, swa_win, 0, TKI_KV_F16, 0, 8, nullptr)));
    CHECK_HIP(hipDeviceSynchronize());
    std::vector<float> got_dec(q_dim), ref_dec(ref_ao.begin() + (T - 1) * q_dim, ref_ao.end());
    CHECK_HIP(hipMemcpy(got_dec.data(), dao, q_dim * 4, hipMemcpyDeviceToHost));
    float addiff = max_abs_diff(ref_dec, got_dec);
    std::printf("attn_decode_gqa3_split:max_diff=%.3e\n", addiff);
    if (addiff > 1e-3f) std::exit(7);

    // 4-bit symmetric g64 global KV (TKI_KV_Q4) parity check on verify & decode GQA-3 split-KV!
    void *dkq4 = nullptr, *dvq4 = nullptr, *dks4 = nullptr, *dvs4 = nullptr;
    const int n_grp = head_dim / 64;
    CHECK_HIP(hipMalloc(&dkq4, T * kv_dim / 2));
    CHECK_HIP(hipMalloc(&dvq4, T * kv_dim / 2));
    CHECK_HIP(hipMalloc(&dks4, T * n_kv * n_grp * 2));
    CHECK_HIP(hipMalloc(&dvs4, T * n_kv * n_grp * 2));
    CHECK_HIP(hipError_t(tki_kv_store_seq(dk, dv, dkq4, dvq4, dks4, dvs4, nullptr,
                                          0, T, n_kv, head_dim, T, 0, TKI_KV_Q4, 0, nullptr)));
    CHECK_HIP(hipMemset(dao, 0, ref_ao.size() * 4));
    CHECK_HIP(hipError_t(tki_attn_prefill_seq_dev_split(
        dq, dr, dsink, dgate, drel, dkq4, dvq4, dks4, dvs4, nullptr, dsplit, dao,
        dpos, T, n_head, n_kv, head_dim, d_rel, rel_extent, swa_win, T, 0, TKI_KV_Q4, 0, 8, nullptr)));
    CHECK_HIP(hipDeviceSynchronize());
    CHECK_HIP(hipMemcpy(got_ao.data(), dao, got_ao.size() * 4, hipMemcpyDeviceToHost));
    float aq4v = max_abs_diff(ref_ao, got_ao);
    std::printf("attn_verify_q4_gqa3:   max_diff=%.3e\n", aq4v);
    if (aq4v > 0.08f) std::exit(8);

    hdesc.k_buf = dkq4; hdesc.v_buf = dvq4; hdesc.k_scale = dks4; hdesc.v_scale = dvs4;
    CHECK_HIP(hipMemcpy(ddesc, &hdesc, sizeof(hdesc), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemset(dao, 0, q_dim * 4));
    CHECK_HIP(hipError_t(tki_attn_decode_slots_split(
        dq + (T - 1) * q_dim, dr + (T - 1) * n_head * d_rel, dsink + (T - 1) * n_head,
        dgate + (T - 1) * q_dim, drel, ddesc, dsplit, dao,
        1, n_head, n_kv, head_dim, d_rel, rel_extent, swa_win, 0, TKI_KV_Q4, 0, 8, nullptr)));
    CHECK_HIP(hipDeviceSynchronize());
    CHECK_HIP(hipMemcpy(got_dec.data(), dao, q_dim * 4, hipMemcpyDeviceToHost));
    float aq4d = max_abs_diff(ref_dec, got_dec);
    std::printf("attn_decode_q4_gqa3:   max_diff=%.3e\n", aq4d);
    if (aq4d > 0.08f) std::exit(9);
    CHECK_HIP(hipFree(dkq4)); CHECK_HIP(hipFree(dvq4)); CHECK_HIP(hipFree(dks4)); CHECK_HIP(hipFree(dvs4));
    CHECK_HIP(hipFree(dsplit)); CHECK_HIP(hipFree(dpos)); CHECK_HIP(hipFree(ddesc));

    // Shared RHT + Lloyd-Max KV formats (rht_k4v4, rht_k4v2, rht_k2v2):
    // Verify BOTH quality vs FP16 reference (cosine sim) AND exact cross-kernel parity across:
    //   1. Wave32 prefill (tki_attn_prefill_seq)
    //   2. WMMA 16x16x16 prefill (tki_attn_prefill_seq_dev_split, T=32 > 16)
    //   3. GQA-3 Split-KV verify (tki_attn_prefill_seq_dev_split, T=8 <= 16)
    //   4. GQA-3 Split-KV decode (tki_attn_decode_slots_split, last token)
    {
        const int Tr = 23; // non-multiple of 16 to exercise partial-tile n_k < 16 EXEC masks!
        auto qr = make_vec(Tr * q_dim, 60);
        auto rr = make_vec(Tr * n_head * d_rel, 61);
        auto kr = make_vec(Tr * kv_dim, 62);
        auto vr = make_vec(Tr * kv_dim, 63);
        // Inject heavy channel outliers into K/V (simulating real transformer attention channels)
        for (int t = 0; t < Tr; ++t) {
            for (int kh = 0; kh < n_kv; ++kh) {
                kr[(t * n_kv + kh) * head_dim + 3] *= 12.0f;
                vr[(t * n_kv + kh) * head_dim + 7] *= 8.0f;
            }
        }
        auto sr = make_vec(Tr * n_head, 64);
        auto gr = make_vec(Tr * q_dim, 65);
        std::vector<int32_t> hpos32(Tr);
        for (int t = 0; t < Tr; ++t) hpos32[t] = t;

        float *dqr, *drr, *dkr, *dvr, *dsr, *dgr, *daor, *dspl32;
        int32_t *dpos32;
        void *dkf16, *dvf16;
        CHECK_HIP(hipMalloc(&dqr, qr.size() * 4)); CHECK_HIP(hipMalloc(&drr, rr.size() * 4));
        CHECK_HIP(hipMalloc(&dkr, kr.size() * 4)); CHECK_HIP(hipMalloc(&dvr, vr.size() * 4));
        CHECK_HIP(hipMalloc(&dsr, sr.size() * 4)); CHECK_HIP(hipMalloc(&dgr, gr.size() * 4));
        CHECK_HIP(hipMalloc(&daor, Tr * q_dim * 4));
        CHECK_HIP(hipMalloc(&dspl32, Tr * n_head * 8 * (head_dim + 2) * 4));
        CHECK_HIP(hipMalloc(&dpos32, Tr * 4));
        CHECK_HIP(hipMalloc(&dkf16, Tr * kv_dim * 2)); CHECK_HIP(hipMalloc(&dvf16, Tr * kv_dim * 2));
        CHECK_HIP(hipMemcpy(dqr, qr.data(), qr.size() * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(drr, rr.data(), rr.size() * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dkr, kr.data(), kr.size() * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dvr, vr.data(), vr.size() * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dsr, sr.data(), sr.size() * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dgr, gr.data(), gr.size() * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dpos32, hpos32.data(), Tr * 4, hipMemcpyHostToDevice));

        CHECK_HIP(hipError_t(tki_kv_store_seq(dkr, dvr, dkf16, dvf16, nullptr, nullptr, nullptr,
                                              0, Tr, n_kv, head_dim, Tr, 0, TKI_KV_F16, 0, nullptr)));
        CHECK_HIP(hipError_t(tki_attn_prefill_seq(dqr, drr, dsr, dgr, drel, dkf16, dvf16, nullptr, nullptr, nullptr, daor,
                                                  0, Tr, n_head, n_kv, head_dim, d_rel, rel_extent, swa_win, Tr, 0, TKI_KV_F16, 0, nullptr)));
        CHECK_HIP(hipDeviceSynchronize());
        std::vector<float> ref_f16(Tr * q_dim);
        CHECK_HIP(hipMemcpy(ref_f16.data(), daor, ref_f16.size() * 4, hipMemcpyDeviceToHost));

        auto cosine_sim = [](const std::vector<float>& a, const std::vector<float>& b) {
            double dot = 0.0, na = 0.0, nb = 0.0;
            for (size_t i = 0; i < a.size(); ++i) {
                dot += double(a[i]) * double(b[i]);
                na += double(a[i]) * double(a[i]);
                nb += double(b[i]) * double(b[i]);
            }
            return float(dot / (std::sqrt(na * nb) + 1e-12));
        };

        struct RhtCase { int fmt; const char* name; size_t kb; size_t vb; float min_cos; };
        const RhtCase cases[3] = {
            {TKI_KV_RHT_K4V4, "rht_k4v4", size_t(Tr) * kv_dim / 2, size_t(Tr) * kv_dim / 2, 0.990f},
            {TKI_KV_RHT_K4V2, "rht_k4v2", size_t(Tr) * kv_dim / 2, size_t(Tr) * kv_dim / 4, 0.925f},
            {TKI_KV_RHT_K2V2, "rht_k2v2", size_t(Tr) * kv_dim / 4, size_t(Tr) * kv_dim / 4, 0.910f},
        };
        tki_attn_slot_desc_t* ddesc_r = nullptr;
        CHECK_HIP(hipMalloc(&ddesc_r, sizeof(tki_attn_slot_desc_t)));

        for (const auto& tc : cases) {
            void *dkc, *dvc, *dksc, *dvsc;
            CHECK_HIP(hipMalloc(&dkc, tc.kb)); CHECK_HIP(hipMalloc(&dvc, tc.vb));
            CHECK_HIP(hipMalloc(&dksc, size_t(Tr) * n_kv * n_grp * 2));
            CHECK_HIP(hipMalloc(&dvsc, size_t(Tr) * n_kv * n_grp * 2));
            CHECK_HIP(hipError_t(tki_kv_store_seq(dkr, dvr, dkc, dvc, dksc, dvsc, nullptr,
                                                  0, Tr, n_kv, head_dim, Tr, 0, tc.fmt, 0, nullptr)));

            // 1. Wave32 prefill reference on quantized RHT KV
            CHECK_HIP(hipMemset(daor, 0, Tr * q_dim * 4));
            CHECK_HIP(hipError_t(tki_attn_prefill_seq(dqr, drr, dsr, dgr, drel, dkc, dvc, dksc, dvsc, nullptr, daor,
                                                      0, Tr, n_head, n_kv, head_dim, d_rel, rel_extent, swa_win, Tr, 0, tc.fmt, 0, nullptr)));
            CHECK_HIP(hipDeviceSynchronize());
            std::vector<float> got_w32(Tr * q_dim);
            CHECK_HIP(hipMemcpy(got_w32.data(), daor, got_w32.size() * 4, hipMemcpyDeviceToHost));
            float csim = cosine_sim(ref_f16, got_w32);

            // 2. WMMA prefill (T=32 > 16) parity vs Wave32
            CHECK_HIP(hipMemset(daor, 0, Tr * q_dim * 4));
            CHECK_HIP(hipError_t(tki_attn_prefill_seq_dev_split(
                dqr, drr, dsr, dgr, drel, dkc, dvc, dksc, dvsc, nullptr, dspl32, daor,
                dpos32, Tr, n_head, n_kv, head_dim, d_rel, rel_extent, swa_win, Tr, 0, tc.fmt, 0, 8, nullptr)));
            CHECK_HIP(hipDeviceSynchronize());
            std::vector<float> got_wmma(Tr * q_dim);
            CHECK_HIP(hipMemcpy(got_wmma.data(), daor, got_wmma.size() * 4, hipMemcpyDeviceToHost));
            float dwmma = max_abs_diff(got_w32, got_wmma);

            // 3. GQA-3 Split-KV verify (last 8 tokens, T=8 <= 16) parity vs Wave32
            const int Tv = 8, voff = Tr - Tv;
            CHECK_HIP(hipMemset(daor, 0, Tv * q_dim * 4));
            CHECK_HIP(hipError_t(tki_attn_prefill_seq_dev_split(
                dqr + voff * q_dim, drr + voff * n_head * d_rel, dsr + voff * n_head, dgr + voff * q_dim,
                drel, dkc, dvc, dksc, dvsc, nullptr, dspl32, daor,
                dpos32 + voff, Tv, n_head, n_kv, head_dim, d_rel, rel_extent, swa_win, Tr, 0, tc.fmt, 0, 8, nullptr)));
            CHECK_HIP(hipDeviceSynchronize());
            std::vector<float> got_ver(Tv * q_dim), ref_ver(got_w32.begin() + voff * q_dim, got_w32.end());
            CHECK_HIP(hipMemcpy(got_ver.data(), daor, got_ver.size() * 4, hipMemcpyDeviceToHost));
            float dver = max_abs_diff(ref_ver, got_ver);

            // 4. GQA-3 Split-KV decode (last token) parity vs Wave32
            tki_attn_slot_desc_t hr{};
            hr.k_buf = dkc; hr.v_buf = dvc; hr.k_scale = dksc; hr.v_scale = dvsc;
            hr.page_table = nullptr; hr.pos = Tr - 1; hr.kv_cap = Tr;
            CHECK_HIP(hipMemcpy(ddesc_r, &hr, sizeof(hr), hipMemcpyHostToDevice));
            CHECK_HIP(hipMemset(daor, 0, q_dim * 4));
            CHECK_HIP(hipError_t(tki_attn_decode_slots_split(
                dqr + (Tr - 1) * q_dim, drr + (Tr - 1) * n_head * d_rel, dsr + (Tr - 1) * n_head,
                dgr + (Tr - 1) * q_dim, drel, ddesc_r, dspl32, daor,
                1, n_head, n_kv, head_dim, d_rel, rel_extent, swa_win, 0, tc.fmt, 0, 8, nullptr)));
            CHECK_HIP(hipDeviceSynchronize());
            std::vector<float> got_dr(q_dim), ref_dr(got_w32.begin() + (Tr - 1) * q_dim, got_w32.end());
            CHECK_HIP(hipMemcpy(got_dr.data(), daor, q_dim * 4, hipMemcpyDeviceToHost));
            float ddec = max_abs_diff(ref_dr, got_dr);

            std::printf("attn_%s:         cos_vs_f16=%.5f  wmma_diff=%.3e  ver_diff=%.3e  dec_diff=%.3e\n",
                        tc.name, csim, dwmma, dver, ddec);
            if (csim < tc.min_cos || dwmma > 5e-3f || dver > 5e-3f || ddec > 5e-3f) std::exit(10);

            CHECK_HIP(hipFree(dkc)); CHECK_HIP(hipFree(dvc));
            CHECK_HIP(hipFree(dksc)); CHECK_HIP(hipFree(dvsc));
        }

        CHECK_HIP(hipFree(ddesc_r));
        CHECK_HIP(hipFree(dqr)); CHECK_HIP(hipFree(drr)); CHECK_HIP(hipFree(dkr)); CHECK_HIP(hipFree(dvr));
        CHECK_HIP(hipFree(dsr)); CHECK_HIP(hipFree(dgr)); CHECK_HIP(hipFree(daor));
        CHECK_HIP(hipFree(dspl32)); CHECK_HIP(hipFree(dpos32));
        CHECK_HIP(hipFree(dkf16)); CHECK_HIP(hipFree(dvf16));
    }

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

static void cpu_fwht(std::vector<float>& a) {
    const size_t n = a.size();
    for (size_t s = 1; s < n; s <<= 1) {
        for (size_t i = 0; i < n; i += 2 * s) {
            for (size_t j = 0; j < s; ++j) {
                float u = a[i + j];
                float v = a[i + j + s];
                a[i + j] = u + v;
                a[i + j + s] = u - v;
            }
        }
    }
    float inv = 1.0f / std::sqrt(float(n));
    for (float& x : a) x *= inv;
}

static void cpu_trellis_hash(uint16_t s, uint16_t& idx_out, uint16_t& h_out) {
    uint32_t h = ((uint32_t(s) ^ (uint32_t(s) >> 8)) * 34997u) & 0xFFFFu;
    h = ((h ^ (h >> 7)) * 56109u) & 0xFFFFu;
    h_out = uint16_t(h);
    uint32_t u = h ^ (h >> 9);
    idx_out = uint16_t((u & 0x0FFFu) | ((u >> 2) & 0x3000u));
}

static void cpu_trellis_walk_chunk(const uint8_t* chunk, uint32_t r, uint32_t lane,
                                   uint16_t states_out[144]) {
    auto fshl = [](uint32_t hi, uint32_t lo, uint32_t sh) { return (hi << sh) | (lo >> (32u - sh)); };
    auto read_u32 = [](const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; };
    auto read_u16 = [](const uint8_t* p) { uint16_t v; std::memcpy(&v, p, 2); return v; };
    if (r == 4u) {
        uint32_t prev = read_u32(chunk + (256u + lane) * 8u + 4u);
        for (uint32_t g = 0; g < 9; ++g) {
            const uint8_t* p = chunk + (g * 32u + lane) * 8u;
            uint32_t a = read_u32(p), b = read_u32(p + 4);
            uint16_t* o = states_out + g * 16;
            o[0] = uint16_t(fshl(prev, a, 4)); o[1] = uint16_t(fshl(prev, a, 8));
            o[2] = uint16_t(fshl(prev, a, 12)); o[3] = uint16_t(a >> 16);
            o[4] = uint16_t(a >> 12); o[5] = uint16_t(a >> 8); o[6] = uint16_t(a >> 4); o[7] = uint16_t(a);
            o[8] = uint16_t(fshl(a, b, 4)); o[9] = uint16_t(fshl(a, b, 8));
            o[10] = uint16_t(fshl(a, b, 12)); o[11] = uint16_t(b >> 16);
            o[12] = uint16_t(b >> 12); o[13] = uint16_t(b >> 8); o[14] = uint16_t(b >> 4); o[15] = uint16_t(b);
            prev = b;
        }
    } else if (r == 5u) {
        uint32_t prev = read_u16(chunk + 2816u + lane * 2u);
        for (uint32_t g = 0; g < 9; ++g) {
            const uint8_t* gp = chunk + g * 320u;
            uint32_t a = read_u32(gp + lane * 8u), b = read_u32(gp + lane * 8u + 4u);
            uint16_t w2 = read_u16(gp + 256u + lane * 2u);
            uint32_t c = w2;
            uint16_t* o = states_out + g * 16;
            o[0] = uint16_t(fshl(prev, a, 5)); o[1] = uint16_t(fshl(prev, a, 10));
            o[2] = uint16_t(fshl(prev, a, 15)); o[3] = uint16_t(a >> 12);
            o[4] = uint16_t(a >> 7); o[5] = uint16_t(a >> 2);
            o[6] = uint16_t(fshl(a, b, 3)); o[7] = uint16_t(fshl(a, b, 8));
            o[8] = uint16_t(fshl(a, b, 13)); o[9] = uint16_t(b >> 14);
            o[10] = uint16_t(b >> 9); o[11] = uint16_t(b >> 4);
            o[12] = uint16_t((b << 1) | (c >> 15)); o[13] = uint16_t((b << 6) | (c >> 10));
            o[14] = uint16_t((b << 11) | (c >> 5)); o[15] = w2;
            prev = c;
        }
    } else if (r == 6u) {
        uint32_t prev = read_u32(chunk + 3328u + lane * 4u);
        for (uint32_t g = 0; g < 9; ++g) {
            const uint8_t* gp = chunk + g * 384u;
            uint32_t a = read_u32(gp + lane * 8u), b = read_u32(gp + lane * 8u + 4u);
            uint32_t c = read_u32(gp + 256u + lane * 4u);
            uint16_t* o = states_out + g * 16;
            o[0] = uint16_t(fshl(prev, a, 6)); o[1] = uint16_t(fshl(prev, a, 12));
            o[2] = uint16_t(a >> 14); o[3] = uint16_t(a >> 8); o[4] = uint16_t(a >> 2);
            o[5] = uint16_t(fshl(a, b, 4)); o[6] = uint16_t(fshl(a, b, 10)); o[7] = uint16_t(b >> 16);
            o[8] = uint16_t(b >> 10); o[9] = uint16_t(b >> 4);
            o[10] = uint16_t(fshl(b, c, 2)); o[11] = uint16_t(fshl(b, c, 8));
            o[12] = uint16_t(fshl(b, c, 14)); o[13] = uint16_t(c >> 12); o[14] = uint16_t(c >> 6); o[15] = uint16_t(c);
            prev = c;
        }
    } else if (r == 7u) {
        uint32_t prev = read_u16(chunk + 3968u + lane * 2u);
        for (uint32_t g = 0; g < 9; ++g) {
            const uint8_t* gp = chunk + g * 448u;
            uint32_t a = read_u32(gp + lane * 8u), b = read_u32(gp + lane * 8u + 4u);
            uint32_t c = read_u32(gp + 256u + lane * 4u);
            uint16_t ds = read_u16(gp + 384u + lane * 2u);
            uint32_t d = ds;
            uint16_t* o = states_out + g * 16;
            o[0] = uint16_t(fshl(prev, a, 7)); o[1] = uint16_t(fshl(prev, a, 14));
            o[2] = uint16_t(a >> 11); o[3] = uint16_t(a >> 4);
            o[4] = uint16_t(fshl(a, b, 3)); o[5] = uint16_t(fshl(a, b, 10));
            o[6] = uint16_t(b >> 15); o[7] = uint16_t(b >> 8); o[8] = uint16_t(b >> 1);
            o[9] = uint16_t(fshl(b, c, 6)); o[10] = uint16_t(fshl(b, c, 13)); o[11] = uint16_t(c >> 12);
            o[12] = uint16_t(c >> 5); o[13] = uint16_t((c << 2) | (d >> 14));
            o[14] = uint16_t((c << 9) | (d >> 7)); o[15] = ds;
            prev = d;
        }
    } else {
        uint32_t prev = read_u32(chunk + (256u + lane) * 16u + 12u);
        for (uint32_t g = 0; g < 9; ++g) {
            const uint8_t* p = chunk + (g * 32u + lane) * 16u;
            uint32_t a = read_u32(p), b = read_u32(p + 4), c = read_u32(p + 8), d = read_u32(p + 12);
            uint16_t* o = states_out + g * 16;
            o[0] = uint16_t(fshl(prev, a, 8)); o[1] = uint16_t(a >> 16); o[2] = uint16_t(a >> 8); o[3] = uint16_t(a);
            o[4] = uint16_t(fshl(a, b, 8)); o[5] = uint16_t(b >> 16); o[6] = uint16_t(b >> 8); o[7] = uint16_t(b);
            o[8] = uint16_t(fshl(b, c, 8)); o[9] = uint16_t(c >> 16); o[10] = uint16_t(c >> 8); o[11] = uint16_t(c);
            o[12] = uint16_t(fshl(c, d, 8)); o[13] = uint16_t(d >> 16); o[14] = uint16_t(d >> 8); o[15] = uint16_t(d);
            prev = d;
        }
    }
}

static void test_fv51_kernels() {
    auto to_half_vec = [](const std::vector<float>& v) {
        std::vector<__half> h(v.size());
        for (size_t i = 0; i < v.size(); ++i) h[i] = __float2half(v[i]);
        return h;
    };
    auto make_bytes = [](size_t n, uint32_t seed) {
        std::vector<uint8_t> b(n);
        uint32_t s = seed;
        for (size_t i = 0; i < n; ++i) {
            s = s * 1664525u + 1013904223u;
            b[i] = static_cast<uint8_t>(s >> 24);
        }
        return b;
    };

    // 1. R51-2304 + EoRA-B (orthogonal Q9 = identity/rotation, signs = +/-1)
    {
        const int rows = 5;
        auto x = make_vec(rows * 2304, 101, 0.5f);
        std::vector<float> sg(2304);
        for (int i = 0; i < 2304; ++i) sg[i] = ((i * 7 + 3) & 1) ? 1.0f : -1.0f;
        // Orthogonal 9x9 matrix (Householder reflection I - 2 u u^T)
        std::vector<float> q9(81, 0.0f);
        for (int i = 0; i < 9; ++i)
            for (int j = 0; j < 9; ++j)
                q9[i * 9 + j] = (i == j ? 1.0f : 0.0f) - 2.0f / 9.0f;
        auto eb_f = make_vec(32 * 2304, 102, 0.2f);
        auto eb_h = to_half_vec(eb_f);

        std::vector<float> ref_rot(rows * 2304, 0.0f), ref_et(rows * 32, 0.0f);
        for (int r = 0; r < rows; ++r) {
            for (int blk = 0; blk < 9; ++blk) {
                std::vector<float> tmp(256, 0.0f);
                for (int t = 0; t < 256; ++t) {
                    float acc = 0.0f;
                    for (int j = 0; j < 9; ++j)
                        acc += q9[blk * 9 + j] * sg[j * 256 + t] * x[r * 2304 + j * 256 + t];
                    tmp[t] = acc;
                }
                cpu_fwht(tmp);
                for (int t = 0; t < 256; ++t) ref_rot[r * 2304 + blk * 256 + t] = __half2float(__float2half(tmp[t]));
            }
            for (int k = 0; k < 32; ++k) {
                float acc = 0.0f;
                for (int c = 0; c < 2304; ++c) acc += __half2float(eb_h[k * 2304 + c]) * x[r * 2304 + c];
                ref_et[r * 32 + k] = acc;
            }
        }

        float *dx, *dsg, *dq9, *det; __half *drot, *deb;
        CHECK_HIP(hipMalloc(&dx, x.size() * 4)); CHECK_HIP(hipMalloc(&dsg, sg.size() * 4));
        CHECK_HIP(hipMalloc(&dq9, q9.size() * 4)); CHECK_HIP(hipMalloc(&drot, rows * 2304 * 2));
        CHECK_HIP(hipMalloc(&deb, eb_h.size() * 2)); CHECK_HIP(hipMalloc(&det, rows * 32 * 4));
        CHECK_HIP(hipMemcpy(dx, x.data(), x.size() * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dsg, sg.data(), sg.size() * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dq9, q9.data(), q9.size() * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(deb, eb_h.data(), eb_h.size() * 2, hipMemcpyHostToDevice));

        CHECK_HIP(hipError_t(tki_fv51_r51_2304(dx, dsg, dq9, drot, deb, det, rows, nullptr)));
        CHECK_HIP(hipDeviceSynchronize());

        std::vector<__half> got_rot_h(rows * 2304);
        std::vector<float> got_rot(rows * 2304), got_et(rows * 32);
        CHECK_HIP(hipMemcpy(got_rot_h.data(), drot, got_rot_h.size() * 2, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(got_et.data(), det, got_et.size() * 4, hipMemcpyDeviceToHost));
        for (size_t i = 0; i < got_rot.size(); ++i) got_rot[i] = __half2float(got_rot_h[i]);

        float d_rot = max_abs_diff(ref_rot, got_rot);
        float d_et = max_abs_diff(ref_et, got_et);
        std::printf("fv51_r51_2304+eora:    rot_diff=%.3e eora_diff=%.3e\n", d_rot, d_et);
        if (d_rot > 1e-3f || d_et > 1e-3f) std::exit(20);

        CHECK_HIP(hipFree(dx)); CHECK_HIP(hipFree(dsg)); CHECK_HIP(hipFree(dq9));
        CHECK_HIP(hipFree(drot)); CHECK_HIP(hipFree(deb)); CHECK_HIP(hipFree(det));
    }

    // 2. R51-3072 + EoRA-B
    {
        const int rows = 5;
        auto x = make_vec(rows * 3072, 103, 0.5f);
        std::vector<float> sg(3072);
        for (int i = 0; i < 3072; ++i) sg[i] = ((i * 11 + 1) & 1) ? 1.0f : -1.0f;
        std::vector<float> q3(9, 0.0f);
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                q3[i * 3 + j] = (i == j ? 1.0f : 0.0f) - 2.0f / 3.0f;
        auto eb_h = to_half_vec(make_vec(32 * 3072, 104, 0.2f));

        std::vector<float> ref_rot(rows * 3072, 0.0f), ref_et(rows * 32, 0.0f);
        const float inv_s8 = 1.0f / std::sqrt(8.0f);
        for (int r = 0; r < rows; ++r) {
            for (int blk = 0; blk < 24; ++blk) {
                int go = blk >> 3, ho = blk & 7;
                std::vector<float> tmp(128, 0.0f);
                for (int t = 0; t < 128; ++t) {
                    float z[3] = {0, 0, 0};
                    for (int h = 0; h < 8; ++h) {
                        float sgn = (__builtin_popcount(ho & h) & 1) ? -inv_s8 : inv_s8;
                        for (int g = 0; g < 3; ++g) {
                            int idx = (g * 8 + h) * 128 + t;
                            z[g] += sgn * x[r * 3072 + idx] * sg[idx];
                        }
                    }
                    tmp[t] = q3[go * 3 + 0] * z[0] + q3[go * 3 + 1] * z[1] + q3[go * 3 + 2] * z[2];
                }
                cpu_fwht(tmp);
                for (int t = 0; t < 128; ++t) ref_rot[r * 3072 + blk * 128 + t] = __half2float(__float2half(tmp[t]));
            }
            for (int k = 0; k < 32; ++k) {
                float acc = 0.0f;
                for (int c = 0; c < 3072; ++c) acc += __half2float(eb_h[k * 3072 + c]) * x[r * 3072 + c];
                ref_et[r * 32 + k] = acc;
            }
        }

        float *dx, *dsg, *dq3, *det; __half *drot, *deb;
        CHECK_HIP(hipMalloc(&dx, x.size() * 4)); CHECK_HIP(hipMalloc(&dsg, sg.size() * 4));
        CHECK_HIP(hipMalloc(&dq3, q3.size() * 4)); CHECK_HIP(hipMalloc(&drot, rows * 3072 * 2));
        CHECK_HIP(hipMalloc(&deb, eb_h.size() * 2)); CHECK_HIP(hipMalloc(&det, rows * 32 * 4));
        CHECK_HIP(hipMemcpy(dx, x.data(), x.size() * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dsg, sg.data(), sg.size() * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dq3, q3.data(), q3.size() * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(deb, eb_h.data(), eb_h.size() * 2, hipMemcpyHostToDevice));

        CHECK_HIP(hipError_t(tki_fv51_r51_3072(dx, dsg, dq3, drot, deb, det, rows, nullptr)));
        CHECK_HIP(hipDeviceSynchronize());

        std::vector<__half> got_rot_h(rows * 3072);
        std::vector<float> got_rot(rows * 3072), got_et(rows * 32);
        CHECK_HIP(hipMemcpy(got_rot_h.data(), drot, got_rot_h.size() * 2, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(got_et.data(), det, got_et.size() * 4, hipMemcpyDeviceToHost));
        for (size_t i = 0; i < got_rot.size(); ++i) got_rot[i] = __half2float(got_rot_h[i]);

        float d_rot = max_abs_diff(ref_rot, got_rot);
        float d_et = max_abs_diff(ref_et, got_et);
        std::printf("fv51_r51_3072+eora:    rot_diff=%.3e eora_diff=%.3e\n", d_rot, d_et);
        if (d_rot > 1e-3f || d_et > 1e-3f) std::exit(21);

        CHECK_HIP(hipFree(dx)); CHECK_HIP(hipFree(dsg)); CHECK_HIP(hipFree(dq3));
        CHECK_HIP(hipFree(drot)); CHECK_HIP(hipFree(deb)); CHECK_HIP(hipFree(det));
    }

    // 3. NF4-g128 (+ EoRA-A), NF5-g64, NF3-g128 (both 1-row and 5-row paths!)
    {
        static const float nf4[16] = {
            -2.732421875f, -2.068359375f, -1.6181640625f, -1.255859375f,
            -0.9423828125f, -0.65673828125f, -0.387939453125f, -0.12841796875f,
             0.12841796875f,  0.387939453125f,  0.65673828125f,  0.9423828125f,
             1.255859375f,  1.6181640625f,  2.068359375f,  2.732421875f};
        static const float nf5[32] = {
            -3.26171875f, -2.69140625f, -2.318359375f, -2.029296875f,
            -1.7880859375f, -1.5771484375f, -1.3876953125f, -1.212890625f,
            -1.0498046875f, -0.8955078125f, -0.748046875f, -0.60546875f,
            -0.46728515625f, -0.331787109375f, -0.1983642578125f, -0.06597900390625f,
             0.06597900390625f,  0.1983642578125f,  0.331787109375f,  0.46728515625f,
             0.60546875f,  0.748046875f,  0.8955078125f,  1.0498046875f,
             1.212890625f,  1.3876953125f,  1.5771484375f,  1.7880859375f,
             2.029296875f,  2.318359375f,  2.69140625f,  3.26171875f};
        static const float nf3[8] = {
            -2.15234375f, -1.34375f, -0.755859375f, -0.2451171875f,
             0.2451171875f,  0.755859375f,  1.34375f,  2.15234375f};

        const int in_cols = 2304, out_cols = 64, n_blks = out_cols / 32;
        const int g128 = in_cols / 128, g64 = in_cols / 64;
        auto x_h = to_half_vec(make_vec(5 * in_cols, 201, 0.3f));
        auto pay4 = make_bytes(size_t(n_blks) * g128 * 128 * 16, 202);
        auto sc4 = to_half_vec(make_vec(size_t(n_blks) * g128 * 32, 203, 0.1f));
        auto ea_h = to_half_vec(make_vec(size_t(n_blks) * 256 * 4, 204, 0.1f));
        auto et = make_vec(5 * 32, 205, 0.2f);
        auto pay5 = make_bytes(size_t(n_blks) * g64 * 1280, 206);
        auto sc5 = to_half_vec(make_vec(size_t(n_blks) * g64 * 32, 207, 0.1f));
        auto pay3 = make_bytes(size_t(n_blks) * g128 * 1536, 208);
        auto sc3 = to_half_vec(make_vec(size_t(n_blks) * g128 * 32, 209, 0.1f));
        std::vector<uint32_t> perm(out_cols);
        for (int i = 0; i < out_cols; ++i) perm[i] = uint32_t(out_cols - 1 - i);

        void *dx, *dp4, *ds4, *dea, *det, *dp5, *ds5, *dp3, *ds3, *dperm;
        float *dout;
        CHECK_HIP(hipMalloc(&dx, x_h.size() * 2));
        CHECK_HIP(hipMalloc(&dp4, pay4.size())); CHECK_HIP(hipMalloc(&ds4, sc4.size() * 2));
        CHECK_HIP(hipMalloc(&dea, ea_h.size() * 2)); CHECK_HIP(hipMalloc(&det, et.size() * 4));
        CHECK_HIP(hipMalloc(&dp5, pay5.size())); CHECK_HIP(hipMalloc(&ds5, sc5.size() * 2));
        CHECK_HIP(hipMalloc(&dp3, pay3.size())); CHECK_HIP(hipMalloc(&ds3, sc3.size() * 2));
        CHECK_HIP(hipMalloc(&dperm, perm.size() * 4));
        CHECK_HIP(hipMalloc(&dout, 5 * out_cols * 4));
        CHECK_HIP(hipMemcpy(dx, x_h.data(), x_h.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dp4, pay4.data(), pay4.size(), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(ds4, sc4.data(), sc4.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dea, ea_h.data(), ea_h.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(det, et.data(), et.size() * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dp5, pay5.data(), pay5.size(), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(ds5, sc5.data(), sc5.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dp3, pay3.data(), pay3.size(), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(ds3, sc3.data(), sc3.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dperm, perm.data(), perm.size() * 4, hipMemcpyHostToDevice));

        for (int rows : {1, 5}) {
            // NF4 + EoRA
            std::vector<float> ref4(rows * out_cols, 0.0f);
            for (int r = 0; r < rows; ++r) {
                for (int rb = 0; rb < n_blks; ++rb) {
                    for (int lane = 0; lane < 32; ++lane) {
                        float acc = 0.0f;
                        for (int g = 0; g < g128; ++g) {
                            size_t idx_g = size_t(rb) * g128 + g;
                            float sc = __half2float(sc4[idx_g * 32 + lane]);
                            float gacc = 0.0f;
                            for (int k = 0; k < 4; ++k) {
                                const uint8_t* wp = pay4.data() + (idx_g * 128 + lane + k * 32) * 16;
                                for (int wi = 0; wi < 4; ++wi) {
                                    uint32_t word; std::memcpy(&word, wp + wi * 4, 4);
                                    for (int j = 0; j < 8; ++j) {
                                        float w = nf4[(word >> (4 * j)) & 15u];
                                        float xv = __half2float(x_h[r * in_cols + g * 128 + k * 32 + wi * 8 + j]);
                                        gacc += w * xv;
                                    }
                                }
                            }
                            acc += gacc * sc;
                        }
                        for (int k = 0; k < 8; ++k) {
                            size_t ab = (size_t(rb) * 256 + lane + k * 32) * 4;
                            for (int j = 0; j < 4; ++j)
                                acc += __half2float(ea_h[ab + j]) * et[r * 32 + k * 4 + j];
                        }
                        ref4[r * out_cols + rb * 32 + lane] = acc;
                    }
                }
            }
            CHECK_HIP(hipError_t(tki_fv51_nf4_g128(dp4, ds4, dx, dout, dea, static_cast<float*>(det),
                                                   nullptr, 0, rows, in_cols, out_cols, out_cols, nullptr)));
            CHECK_HIP(hipDeviceSynchronize());
            std::vector<float> got4(rows * out_cols);
            CHECK_HIP(hipMemcpy(got4.data(), dout, got4.size() * 4, hipMemcpyDeviceToHost));
            float d4 = max_abs_diff(ref4, got4);
            std::printf("fv51_nf4_g128(r=%d):    max_diff=%.3e\n", rows, d4);
            if (d4 > 1e-4f) std::exit(22);

            // NF5
            std::vector<float> ref5(rows * out_cols, 0.0f);
            for (int r = 0; r < rows; ++r) {
                for (int rb = 0; rb < n_blks; ++rb) {
                    for (int lane = 0; lane < 32; ++lane) {
                        float acc = 0.0f;
                        for (int g = 0; g < g64; ++g) {
                            size_t idx_g = size_t(rb) * g64 + g;
                            float sc = __half2float(sc5[idx_g * 32 + lane]);
                            const uint8_t* gp = pay5.data() + idx_g * 1280;
                            uint32_t lo_w[8];
                            std::memcpy(lo_w, gp + lane * 16, 16);
                            std::memcpy(lo_w + 4, gp + 512 + lane * 16, 16);
                            uint32_t hi[2]; std::memcpy(hi, gp + 1024 + lane * 8, 8);
                            float gacc = 0.0f;
                            for (int k = 0; k < 8; ++k) {
                                uint32_t lw = lo_w[k];
                                uint32_t hw = (k < 4 ? hi[0] : hi[1]) >> ((k & 3) * 8);
                                for (int j = 0; j < 8; ++j) {
                                    uint32_t q = ((lw >> (4 * j)) & 15u) | (((hw >> j) & 1u) << 4);
                                    gacc += nf5[q] * __half2float(x_h[r * in_cols + g * 64 + k * 8 + j]);
                                }
                            }
                            acc += gacc * sc;
                        }
                        ref5[r * out_cols + rb * 32 + lane] = acc;
                    }
                }
            }
            CHECK_HIP(hipError_t(tki_fv51_nf5_g64(dp5, ds5, dx, dout, rows, in_cols, out_cols, out_cols, nullptr)));
            CHECK_HIP(hipDeviceSynchronize());
            std::vector<float> got5(rows * out_cols);
            CHECK_HIP(hipMemcpy(got5.data(), dout, got5.size() * 4, hipMemcpyDeviceToHost));
            float d5 = max_abs_diff(ref5, got5);
            std::printf("fv51_nf5_g64(r=%d):     max_diff=%.3e\n", rows, d5);
            if (d5 > 1e-4f) std::exit(23);

            if (rows == 5) {
                // Direct RDNA 3.5 WMMA NF4 (+ EoRA) & NF5 parity!
                CHECK_HIP(hipError_t(tki_fv51_nf4_gemm_f16(nullptr, dp4, ds4, dx, dout, dea,
                                                           static_cast<float*>(det), nullptr,
                                                           rows, in_cols, out_cols, nullptr)));
                CHECK_HIP(hipDeviceSynchronize());
                CHECK_HIP(hipMemcpy(got4.data(), dout, got4.size() * 4, hipMemcpyDeviceToHost));
                float d4w = max_abs_diff(ref4, got4);
                std::printf("fv51_nf4_wmma(r=5):    max_diff=%.3e\n", d4w);
                if (d4w > 1e-3f) std::exit(30);

                CHECK_HIP(hipError_t(tki_fv51_nf5_gemm_f16(nullptr, dp5, ds5, dx, dout, nullptr,
                                                           rows, in_cols, out_cols, nullptr)));
                CHECK_HIP(hipDeviceSynchronize());
                CHECK_HIP(hipMemcpy(got5.data(), dout, got5.size() * 4, hipMemcpyDeviceToHost));
                float d5w = max_abs_diff(ref5, got5);
                std::printf("fv51_nf5_wmma(r=5):    max_diff=%.3e\n", d5w);
                if (d5w > 1e-3f) std::exit(31);
            }

            // NF3 + perm scatter
            std::vector<float> ref3(rows * out_cols, 0.0f);
            for (int r = 0; r < rows; ++r) {
                for (int rb = 0; rb < n_blks; ++rb) {
                    for (int lane = 0; lane < 32; ++lane) {
                        float acc = 0.0f;
                        for (int g = 0; g < g128; ++g) {
                            size_t idx_g = size_t(rb) * g128 + g;
                            float sc = __half2float(sc3[idx_g * 32 + lane]);
                            const uint8_t* gp = pay3.data() + idx_g * 1536;
                            uint32_t lo_w[8], hi_w[4];
                            std::memcpy(lo_w, gp + lane * 16, 16);
                            std::memcpy(lo_w + 4, gp + 512 + lane * 16, 16);
                            std::memcpy(hi_w, gp + 1024 + lane * 16, 16);
                            float gacc = 0.0f;
                            for (int k = 0; k < 8; ++k) {
                                uint32_t lw = lo_w[k];
                                uint32_t hw = hi_w[k >> 1] >> ((k & 1) * 16);
                                for (int j = 0; j < 16; ++j) {
                                    uint32_t q = ((lw >> (2 * j)) & 3u) | (((hw >> j) & 1u) << 2);
                                    gacc += nf3[q] * __half2float(x_h[r * in_cols + g * 128 + k * 16 + j]);
                                }
                            }
                            acc += gacc * sc;
                        }
                        ref3[r * out_cols + perm[rb * 32 + lane]] = acc;
                    }
                }
            }
            CHECK_HIP(hipError_t(tki_fv51_nf3_g128(dp3, ds3, dx, static_cast<uint32_t*>(dperm), 0,
                                                   dout, rows, in_cols, out_cols, out_cols, nullptr)));
            CHECK_HIP(hipDeviceSynchronize());
            std::vector<float> got3(rows * out_cols);
            CHECK_HIP(hipMemcpy(got3.data(), dout, got3.size() * 4, hipMemcpyDeviceToHost));
            float d3 = max_abs_diff(ref3, got3);
            std::printf("fv51_nf3_g128(r=%d):    max_diff=%.3e\n", rows, d3);
            if (d3 > 1e-4f) std::exit(24);
        }

        CHECK_HIP(hipFree(dx)); CHECK_HIP(hipFree(dp4)); CHECK_HIP(hipFree(ds4));
        CHECK_HIP(hipFree(dea)); CHECK_HIP(hipFree(det)); CHECK_HIP(hipFree(dp5));
        CHECK_HIP(hipFree(ds5)); CHECK_HIP(hipFree(dp3)); CHECK_HIP(hipFree(ds3));
        CHECK_HIP(hipFree(dperm)); CHECK_HIP(hipFree(dout));
    }

    // 4. Trellis MoE (all bit-rates r = 4, 5, 6, 7, 8!) + SITU-R51 + LM head T3 (r=8)
    {
        auto lut_h = to_half_vec(make_vec(1024 * 4, 301, 0.25f));
        std::vector<__half> cb_h(16384 * 4);
        for (uint32_t u = 0; u < 16384; ++u) {
            uint32_t idx = u & 0x3FFu;
            uint32_t s01 = (u >> 10) & 3u;
            uint32_t rot = (u >> 12) & 3u;
            for (uint32_t l4 = 0; l4 < 4; ++l4) {
                float v = __half2float(lut_h[idx * 4 + ((l4 + rot) & 3u)]);
                if (l4 < 2 && (s01 & (1u << l4))) v = -v;
                cb_h[u * 4 + l4] = __float2half(v);
            }
        }
        const int n_exp = 5;
        uint32_t rates[5] = {4, 5, 6, 7, 8};
        std::vector<uint32_t> meta(n_exp * 4, 0);
        size_t gu_total = 0, dn_total = 0;
        for (int e = 0; e < n_exp; ++e) {
            meta[e * 4 + 0] = rates[e];
            meta[e * 4 + 1] = rates[e];
            meta[e * 4 + 2] = uint32_t(gu_total);
            meta[e * 4 + 3] = uint32_t(dn_total);
            gu_total += size_t(72) * 4 * rates[e] * 576;
            dn_total += size_t(72) * 2 * rates[e] * 576;
        }
        auto gu_pay = make_bytes(gu_total, 302);
        auto dn_pay = make_bytes(dn_total, 303);
        auto gu_al = to_half_vec(make_vec(n_exp * 2304, 304, 0.1f));
        auto dn_al = to_half_vec(make_vec(n_exp * 2304, 305, 0.1f));
        auto x_rot = to_half_vec(make_vec(1 * 2304, 306, 0.3f));
        std::vector<int32_t> rids = {0, 1, 2, 3, 4};

        // Reference MoE GU (top_k = 5, n_tok = 1 -> tests all 5 bit-rates!)
        std::vector<float> ref_gu(5 * 2304, 0.0f);
        for (int rt = 0; rt < 5; ++rt) {
            uint32_t r = rates[rt];
            size_t off = meta[rt * 4 + 2];
            for (int rb = 0; rb < 72; ++rb) {
                for (int lane = 0; lane < 32; ++lane) {
                    float sum = 0.0f;
                    for (int ch = 0; ch < 4; ++ch) {
                        const uint8_t* chunk = gu_pay.data() + off + (size_t(rb) * 4 + ch) * r * 576;
                        uint16_t states[144];
                        cpu_trellis_walk_chunk(chunk, r, lane, states);
                        for (int j = 0; j < 144; ++j) {
                            uint16_t idx, h;
                            cpu_trellis_hash(states[j], idx, h);
                            float w0 = __half2float(cb_h[idx * 4 + 0]);
                            float w1 = __half2float(cb_h[idx * 4 + 1]);
                            float w2 = __half2float(cb_h[idx * 4 + 2]);
                            float w3 = __half2float(cb_h[idx * 4 + 3]);
                            if (h & 0x1000u) w2 = -w2;
                            if (h & 0x2000u) w3 = -w3;
                            int xb = ch * 576 + j * 4;
                            sum += w0 * __half2float(x_rot[xb + 0]) + w1 * __half2float(x_rot[xb + 1]) +
                                   w2 * __half2float(x_rot[xb + 2]) + w3 * __half2float(x_rot[xb + 3]);
                        }
                    }
                    int col = rb * 32 + lane;
                    ref_gu[rt * 2304 + col] = sum * __half2float(gu_al[rt * 2304 + col]) * (8.0f / 9.0f);
                }
            }
        }

        void *dcb, *dmeta, *dgup, *dgual, *ddnp, *ddnal, *dxr, *drids, *ddnrot;
        float *dguout, *ddnout;
        CHECK_HIP(hipMalloc(&dcb, cb_h.size() * 2));
        CHECK_HIP(hipMalloc(&dmeta, meta.size() * 4));
        CHECK_HIP(hipMalloc(&dgup, gu_pay.size())); CHECK_HIP(hipMalloc(&dgual, gu_al.size() * 2));
        CHECK_HIP(hipMalloc(&ddnp, dn_pay.size())); CHECK_HIP(hipMalloc(&ddnal, dn_al.size() * 2));
        CHECK_HIP(hipMalloc(&dxr, x_rot.size() * 2)); CHECK_HIP(hipMalloc(&drids, rids.size() * 4));
        CHECK_HIP(hipMalloc(&dguout, 5 * 2304 * 4));
        CHECK_HIP(hipMalloc(&ddnrot, 5 * 1152 * 2));
        CHECK_HIP(hipMalloc(&ddnout, 5 * 2304 * 4));
        CHECK_HIP(hipMemcpy(dcb, cb_h.data(), cb_h.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dmeta, meta.data(), meta.size() * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dgup, gu_pay.data(), gu_pay.size(), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dgual, gu_al.data(), gu_al.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(ddnp, dn_pay.data(), dn_pay.size(), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(ddnal, dn_al.data(), dn_al.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dxr, x_rot.data(), x_rot.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(drids, rids.data(), rids.size() * 4, hipMemcpyHostToDevice));

        CHECK_HIP(hipError_t(tki_fv51_moe_gu(dgup, dgual, dmeta, static_cast<int32_t*>(drids),
                                             dxr, dcb, dguout, 1, 5, nullptr)));
        CHECK_HIP(hipDeviceSynchronize());
        std::vector<float> got_gu(5 * 2304);
        CHECK_HIP(hipMemcpy(got_gu.data(), dguout, got_gu.size() * 4, hipMemcpyDeviceToHost));
        float dgu = max_abs_diff(ref_gu, got_gu);
        std::printf("fv51_moe_gu(r=4..8):   max_diff=%.3e\n", dgu);
        if (dgu > 1e-4f) std::exit(25);

        // MoE SITU + R51-1152 + MoE Down (r=4..8)
        std::vector<float> dn_sg(1152);
        for (int i = 0; i < 1152; ++i) dn_sg[i] = ((i * 5 + 1) & 1) ? 1.0f : -1.0f;
        std::vector<float> dn_q9(81, 0.0f);
        for (int i = 0; i < 9; ++i)
            for (int j = 0; j < 9; ++j)
                dn_q9[i * 9 + j] = (i == j ? 1.0f : 0.0f) - 2.0f / 9.0f;
        float *ddnsg, *ddnq9;
        CHECK_HIP(hipMalloc(&ddnsg, dn_sg.size() * 4)); CHECK_HIP(hipMalloc(&ddnq9, dn_q9.size() * 4));
        CHECK_HIP(hipMemcpy(ddnsg, dn_sg.data(), dn_sg.size() * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(ddnq9, dn_q9.data(), dn_q9.size() * 4, hipMemcpyHostToDevice));

        CHECK_HIP(hipError_t(tki_fv51_moe_situ_r51(dguout, ddnsg, ddnq9, ddnrot, 5, 4.0f, 25.0f, nullptr)));
        CHECK_HIP(hipError_t(tki_fv51_moe_dn(ddnp, ddnal, dmeta, static_cast<int32_t*>(drids),
                                             ddnrot, dcb, ddnout, 5, nullptr)));
        CHECK_HIP(hipDeviceSynchronize());

        std::vector<__half> got_dnrot(5 * 1152);
        CHECK_HIP(hipMemcpy(got_dnrot.data(), ddnrot, got_dnrot.size() * 2, hipMemcpyDeviceToHost));
        std::vector<float> ref_dn(5 * 2304, 0.0f);
        for (int rt = 0; rt < 5; ++rt) {
            uint32_t r = rates[rt];
            size_t off = meta[rt * 4 + 3];
            for (int rb = 0; rb < 72; ++rb) {
                for (int lane = 0; lane < 32; ++lane) {
                    float sum = 0.0f;
                    for (int ch = 0; ch < 2; ++ch) {
                        const uint8_t* chunk = dn_pay.data() + off + (size_t(rb) * 2 + ch) * r * 576;
                        uint16_t states[144];
                        cpu_trellis_walk_chunk(chunk, r, lane, states);
                        for (int j = 0; j < 144; ++j) {
                            uint16_t idx, h;
                            cpu_trellis_hash(states[j], idx, h);
                            float w0 = __half2float(cb_h[idx * 4 + 0]);
                            float w1 = __half2float(cb_h[idx * 4 + 1]);
                            float w2 = __half2float(cb_h[idx * 4 + 2]);
                            float w3 = __half2float(cb_h[idx * 4 + 3]);
                            if (h & 0x1000u) w2 = -w2;
                            if (h & 0x2000u) w3 = -w3;
                            int xb = rt * 1152 + ch * 576 + j * 4;
                            sum += w0 * __half2float(got_dnrot[xb + 0]) + w1 * __half2float(got_dnrot[xb + 1]) +
                                   w2 * __half2float(got_dnrot[xb + 2]) + w3 * __half2float(got_dnrot[xb + 3]);
                        }
                    }
                    int col = rb * 32 + lane;
                    ref_dn[rt * 2304 + col] = sum * __half2float(dn_al[rt * 2304 + col]) * (8.0f / 9.0f);
                }
            }
        }
        std::vector<float> got_dn(5 * 2304);
        CHECK_HIP(hipMemcpy(got_dn.data(), ddnout, got_dn.size() * 4, hipMemcpyDeviceToHost));
        float ddn = max_abs_diff(ref_dn, got_dn);
        std::printf("fv51_moe_dn(r=4..8):   max_diff=%.3e\n", ddn);
        if (ddn > 1e-4f) std::exit(26);

        // Expert-grouped multi-token Trellis MoE (12 tokens, top_k=3 across 5 experts -> tests M=1,2,4,8!)
        {
            const int n_tok = 12, top_k = 3, n_ids = n_tok * top_k;
            auto x12 = to_half_vec(make_vec(n_tok * 2304, 310, 0.25f));
            std::vector<int32_t> rids12(n_ids);
            std::vector<float> rw12(n_ids);
            // Expert 0 gets 10 tokens (>8 -> 2 passes: 8+2), Expert 1 gets 9, Expert 2 gets 8, Expert 3 gets 6, Expert 4 gets 3!
            for (int t = 0; t < n_tok; ++t) {
                rids12[t * 3 + 0] = (t < 10) ? 0 : 1;
                rids12[t * 3 + 1] = (t < 7) ? 1 : (t < 10 ? 2 : 3);
                rids12[t * 3 + 2] = (t < 5) ? 2 : (t < 9 ? 3 : 4);
                rw12[t * 3 + 0] = 0.5f; rw12[t * 3 + 1] = 0.3f; rw12[t * 3 + 2] = 0.2f;
            }
            void *dx12, *drids12, *drw12, *doff, *didx, *dew;
            float *dgu_u, *dgu_g, *ddn_u, *dmout_g;
            void *ddnr_u, *ddnr_g;
            CHECK_HIP(hipMalloc(&dx12, x12.size() * 2));
            CHECK_HIP(hipMalloc(&drids12, n_ids * 4));
            CHECK_HIP(hipMalloc(&drw12, n_ids * 4));
            CHECK_HIP(hipMalloc(&doff, (n_exp + 1) * 4));
            CHECK_HIP(hipMalloc(&didx, n_ids * 4));
            CHECK_HIP(hipMalloc(&dew, n_ids * 4));
            CHECK_HIP(hipMalloc(&dgu_u, n_ids * 2304 * 4));
            CHECK_HIP(hipMalloc(&dgu_g, n_ids * 2304 * 4));
            CHECK_HIP(hipMalloc(&ddnr_u, n_ids * 1152 * 2));
            CHECK_HIP(hipMalloc(&ddnr_g, n_ids * 1152 * 2));
            CHECK_HIP(hipMalloc(&ddn_u, n_ids * 2304 * 4));
            CHECK_HIP(hipMalloc(&dmout_g, n_tok * 2304 * 4));
            CHECK_HIP(hipMemcpy(dx12, x12.data(), x12.size() * 2, hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(drids12, rids12.data(), n_ids * 4, hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(drw12, rw12.data(), n_ids * 4, hipMemcpyHostToDevice));

            // Ungrouped path -> combine on CPU
            CHECK_HIP(hipError_t(tki_fv51_moe_gu(dgup, dgual, dmeta, static_cast<int32_t*>(drids12),
                                                 dx12, dcb, dgu_u, n_tok, top_k, nullptr)));
            CHECK_HIP(hipError_t(tki_fv51_moe_situ_r51(dgu_u, ddnsg, ddnq9, ddnr_u, n_ids, 4.0f, 25.0f, nullptr)));
            CHECK_HIP(hipError_t(tki_fv51_moe_dn(ddnp, ddnal, dmeta, static_cast<int32_t*>(drids12),
                                                 ddnr_u, dcb, ddn_u, n_ids, nullptr)));

            // Grouped path -> fused atomicAdd combine on GPU
            CHECK_HIP(hipError_t(tki_moe_group_tokens(static_cast<int32_t*>(drids12), static_cast<float*>(drw12),
                                                      static_cast<int32_t*>(doff), static_cast<int32_t*>(didx),
                                                      static_cast<float*>(dew), n_tok, top_k, n_exp, nullptr)));
            CHECK_HIP(hipError_t(tki_fv51_moe_gu_grouped(dgup, dgual, dmeta,
                                                         static_cast<int32_t*>(doff), static_cast<int32_t*>(didx),
                                                         dx12, dcb, dgu_g, n_exp, nullptr)));
            CHECK_HIP(hipError_t(tki_fv51_moe_situ_r51(dgu_g, ddnsg, ddnq9, ddnr_g, n_ids, 4.0f, 25.0f, nullptr)));
            CHECK_HIP(hipMemset(dmout_g, 0, n_tok * 2304 * 4));
            CHECK_HIP(hipError_t(tki_fv51_moe_dn_grouped(ddnp, ddnal, dmeta,
                                                         static_cast<int32_t*>(doff), static_cast<int32_t*>(didx),
                                                         static_cast<float*>(dew), ddnr_g, dcb, dmout_g, n_exp, nullptr)));
            CHECK_HIP(hipDeviceSynchronize());

            std::vector<float> dn_u_h(n_ids * 2304), mout_ref(n_tok * 2304, 0.0f), mout_g(n_tok * 2304);
            CHECK_HIP(hipMemcpy(dn_u_h.data(), ddn_u, dn_u_h.size() * 4, hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(mout_g.data(), dmout_g, mout_g.size() * 4, hipMemcpyDeviceToHost));
            for (int t = 0; t < n_tok; ++t)
                for (int k = 0; k < top_k; ++k)
                    for (int c = 0; c < 2304; ++c)
                        mout_ref[t * 2304 + c] += rw12[t * top_k + k] * dn_u_h[(t * top_k + k) * 2304 + c];

            float dgrp = max_abs_diff(mout_ref, mout_g);
            std::printf("fv51_moe_grouped(12t): max_diff=%.3e\n", dgrp);
            if (dgrp > 1e-4f) std::exit(28);

            // Streaming BK=64 LDS Trellis->WMMA MoE parity vs ungrouped reference!
            CHECK_HIP(hipError_t(tki_fv51_moe_gu_wmma(dgup, dgual, dmeta,
                                                      static_cast<int32_t*>(doff), static_cast<int32_t*>(didx),
                                                      dx12, dcb, dgu_g, n_exp, nullptr)));
            CHECK_HIP(hipError_t(tki_fv51_moe_situ_r51(dgu_g, ddnsg, ddnq9, ddnr_g, n_ids, 4.0f, 25.0f, nullptr)));
            CHECK_HIP(hipMemset(dmout_g, 0, n_tok * 2304 * 4));
            CHECK_HIP(hipError_t(tki_fv51_moe_dn_wmma(ddnp, ddnal, dmeta,
                                                      static_cast<int32_t*>(doff), static_cast<int32_t*>(didx),
                                                      static_cast<float*>(dew), ddnr_g, dcb, dmout_g, n_exp, nullptr)));
            CHECK_HIP(hipDeviceSynchronize());
            CHECK_HIP(hipMemcpy(mout_g.data(), dmout_g, mout_g.size() * 4, hipMemcpyDeviceToHost));
            float dwmma = max_abs_diff(mout_ref, mout_g);
            std::printf("fv51_moe_wmma(12t):    max_diff=%.3e\n", dwmma);
            if (dwmma > 1e-3f) std::exit(29);

            CHECK_HIP(hipFree(dx12)); CHECK_HIP(hipFree(drids12)); CHECK_HIP(hipFree(drw12));
            CHECK_HIP(hipFree(doff)); CHECK_HIP(hipFree(didx)); CHECK_HIP(hipFree(dew));
            CHECK_HIP(hipFree(dgu_u)); CHECK_HIP(hipFree(dgu_g));
            CHECK_HIP(hipFree(ddnr_u)); CHECK_HIP(hipFree(ddnr_g));
            CHECK_HIP(hipFree(ddn_u)); CHECK_HIP(hipFree(dmout_g));
        }

        // Large-mc BM=128 Trellis->WMMA MoE parity (110 tokens routed to expert 0 -> exercises all 4 M-slices!)
        {
            const int n_tok = 110, top_k = 1, n_ids = n_tok;
            auto x110 = to_half_vec(make_vec(n_tok * 2304, 315, 0.25f));
            std::vector<int32_t> rids110(n_ids, 0);
            std::vector<float> rw110(n_ids, 1.0f);
            void *dx110, *drids110, *drw110, *doff, *didx, *dew, *ddnr;
            float *dgu_g, *dgu_w, *dmout_g, *dmout_w;
            CHECK_HIP(hipMalloc(&dx110, x110.size() * 2));
            CHECK_HIP(hipMalloc(&drids110, n_ids * 4));
            CHECK_HIP(hipMalloc(&drw110, n_ids * 4));
            CHECK_HIP(hipMalloc(&doff, (n_exp + 1) * 4));
            CHECK_HIP(hipMalloc(&didx, n_ids * 4));
            CHECK_HIP(hipMalloc(&dew, n_ids * 4));
            CHECK_HIP(hipMalloc(&dgu_g, n_ids * 2304 * 4));
            CHECK_HIP(hipMalloc(&dgu_w, n_ids * 2304 * 4));
            CHECK_HIP(hipMalloc(&ddnr, n_ids * 1152 * 2));
            CHECK_HIP(hipMalloc(&dmout_g, n_tok * 2304 * 4));
            CHECK_HIP(hipMalloc(&dmout_w, n_tok * 2304 * 4));
            CHECK_HIP(hipMemcpy(dx110, x110.data(), x110.size() * 2, hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(drids110, rids110.data(), n_ids * 4, hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(drw110, rw110.data(), n_ids * 4, hipMemcpyHostToDevice));

            CHECK_HIP(hipError_t(tki_moe_group_tokens(static_cast<int32_t*>(drids110), static_cast<float*>(drw110),
                                                      static_cast<int32_t*>(doff), static_cast<int32_t*>(didx),
                                                      static_cast<float*>(dew), n_tok, top_k, n_exp, nullptr)));
            CHECK_HIP(hipError_t(tki_fv51_moe_gu_grouped(dgup, dgual, dmeta, static_cast<int32_t*>(doff),
                                                         static_cast<int32_t*>(didx), dx110, dcb, dgu_g, n_exp, nullptr)));
            CHECK_HIP(hipError_t(tki_fv51_moe_gu_wmma(dgup, dgual, dmeta, static_cast<int32_t*>(doff),
                                                      static_cast<int32_t*>(didx), dx110, dcb, dgu_w, n_exp, nullptr)));
            CHECK_HIP(hipError_t(tki_fv51_moe_situ_r51(dgu_g, ddnsg, ddnq9, ddnr, n_ids, 4.0f, 25.0f, nullptr)));
            CHECK_HIP(hipMemset(dmout_g, 0, n_tok * 2304 * 4));
            CHECK_HIP(hipMemset(dmout_w, 0, n_tok * 2304 * 4));
            CHECK_HIP(hipError_t(tki_fv51_moe_dn_grouped(ddnp, ddnal, dmeta, static_cast<int32_t*>(doff),
                                                         static_cast<int32_t*>(didx), static_cast<float*>(dew),
                                                         ddnr, dcb, dmout_g, n_exp, nullptr)));
            CHECK_HIP(hipError_t(tki_fv51_moe_dn_wmma(ddnp, ddnal, dmeta, static_cast<int32_t*>(doff),
                                                      static_cast<int32_t*>(didx), static_cast<float*>(dew),
                                                      ddnr, dcb, dmout_w, n_exp, nullptr)));
            CHECK_HIP(hipDeviceSynchronize());

            std::vector<float> hg(n_tok * 2304), hw(n_tok * 2304);
            CHECK_HIP(hipMemcpy(hg.data(), dgu_g, hg.size() * 4, hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(hw.data(), dgu_w, hw.size() * 4, hipMemcpyDeviceToHost));
            float dgu110 = max_abs_diff(hg, hw);
            CHECK_HIP(hipMemcpy(hg.data(), dmout_g, hg.size() * 4, hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(hw.data(), dmout_w, hw.size() * 4, hipMemcpyDeviceToHost));
            float ddn110 = max_abs_diff(hg, hw);
            std::printf("fv51_moe_wmma(110t):   gu_diff=%.3e  dn_diff=%.3e\n", dgu110, ddn110);
            if (dgu110 > 1e-3f || ddn110 > 1e-3f) std::exit(29);

            CHECK_HIP(hipFree(dx110)); CHECK_HIP(hipFree(drids110)); CHECK_HIP(hipFree(drw110));
            CHECK_HIP(hipFree(doff)); CHECK_HIP(hipFree(didx)); CHECK_HIP(hipFree(dew));
            CHECK_HIP(hipFree(dgu_g)); CHECK_HIP(hipFree(dgu_w)); CHECK_HIP(hipFree(ddnr));
            CHECK_HIP(hipFree(dmout_g)); CHECK_HIP(hipFree(dmout_w));
        }

        // Direct fused Trellis -> v8bfp16ebs8 NPU weight encoder bit-exact parity (both gu and dn)!
        {
            for (int is_gu = 0; is_gu <= 1; ++is_gu) {
                const int k_dim = is_gu ? 2304 : 1152;
                const int valid_rows = 1024;
                const size_t n_groups = static_cast<size_t>(k_dim) * 1024u / 8u;
                void *df16, *dbfp;
                CHECK_HIP(hipMalloc(&df16, static_cast<size_t>(valid_rows) * k_dim * 2));
                CHECK_HIP(hipMalloc(&dbfp, n_groups * 9u));
                CHECK_HIP(hipError_t(tki_fv51_dequant_trellis_expert_f16(
                    is_gu ? dgup : ddnp, is_gu ? dgual : ddnal, dmeta, dcb, df16,
                    is_gu, 0, 0, valid_rows, nullptr)));
                CHECK_HIP(hipError_t(tki_fv51_dequant_trellis_expert_bfp16(
                    is_gu ? dgup : ddnp, is_gu ? dgual : ddnal, dmeta, dcb, dbfp,
                    is_gu, 0, 0, valid_rows, nullptr)));
                CHECK_HIP(hipDeviceSynchronize());
                std::vector<uint16_t> hf16(static_cast<size_t>(valid_rows) * k_dim);
                std::vector<uint8_t> hbfp(n_groups * 9u);
                CHECK_HIP(hipMemcpy(hf16.data(), df16, hf16.size() * 2, hipMemcpyDeviceToHost));
                CHECK_HIP(hipMemcpy(hbfp.data(), dbfp, hbfp.size(), hipMemcpyDeviceToHost));
                // Decode every BFP16 group back to float and verify max diff vs FP16 reference!
                const uint32_t tiles_k = static_cast<uint32_t>(k_dim) / 64u;
                float max_err = 0.0f;
                for (size_t g = 0; g < n_groups; ++g) {
                    const size_t tile = g / 1024u;
                    const uint32_t gi = static_cast<uint32_t>(g % 1024u);
                    const uint32_t tile_col = static_cast<uint32_t>(tile / tiles_k);
                    const uint32_t tile_row = static_cast<uint32_t>(tile % tiles_k);
                    const uint32_t cib = gi & 7u, blk8 = (gi >> 3) & 1u, sr = (gi >> 4) & 7u, sc2 = gi >> 7;
                    const uint32_t kk = tile_row * 64u + sr * 8u;
                    const uint32_t nn = tile_col * 128u + (sc2 * 2u + blk8) * 8u + cib;
                    const uint8_t* p = &hbfp[g * 9u];
                    const float mult = std::ldexp(1.0f, static_cast<int>(p[0]) - 133);
                    for (int i = 0; i < 8; ++i) {
                        const float got = static_cast<float>(static_cast<int8_t>(p[1 + i])) * mult;
                        const float ref = __half2float(
                            *reinterpret_cast<const __half*>(&hf16[static_cast<size_t>(nn) * k_dim + kk + i]));
                        max_err = std::max(max_err, std::fabs(got - ref));
                    }
                }
                std::printf("fv51_trellis_bfp16(%s): max_err=%.3e\n", is_gu ? "gu" : "dn", max_err);
                if (max_err > 5e-3f) std::exit(30);
                CHECK_HIP(hipFree(df16));
                CHECK_HIP(hipFree(dbfp));
            }
        }

        CHECK_HIP(hipFree(dcb)); CHECK_HIP(hipFree(dmeta));
        CHECK_HIP(hipFree(dgup)); CHECK_HIP(hipFree(dgual));
        CHECK_HIP(hipFree(ddnp)); CHECK_HIP(hipFree(ddnal));
        CHECK_HIP(hipFree(dxr)); CHECK_HIP(hipFree(drids));
        CHECK_HIP(hipFree(dguout)); CHECK_HIP(hipFree(ddnrot));
        CHECK_HIP(hipFree(ddnout)); CHECK_HIP(hipFree(ddnsg)); CHECK_HIP(hipFree(ddnq9));
    }

    // 5. Embed (all 4 tiers: 0=NF4, 1=NF3, 2=Trellis r=7, 3=FP32) + inverse R51-2304 roundtrip!
    {
        std::vector<uint8_t> tier = {0, 1, 2, 3};
        std::vector<uint32_t> row_of = {0, 0, 0, 0};
        auto q4q = make_bytes(1152, 401);
        auto q4sc = to_half_vec(make_vec(18, 402, 0.2f));
        auto q3q = make_bytes(864, 403);
        auto q3sc = to_half_vec(make_vec(18, 404, 0.2f));
        auto tailp = make_bytes(4 * 126, 405);
        auto tailal = to_half_vec({0.35f});
        auto t0w = make_vec(2304, 406, 0.4f);
        std::vector<float> esg(2304);
        for (int i = 0; i < 2304; ++i) esg[i] = ((i * 3 + 1) & 1) ? 1.0f : -1.0f;
        std::vector<float> eq9(81, 0.0f);
        for (int i = 0; i < 9; ++i)
            for (int j = 0; j < 9; ++j)
                eq9[i * 9 + j] = (i == j ? 1.0f : 0.0f) - 2.0f / 9.0f;
        std::vector<int8_t> lut(1024 * 4);
        for (size_t i = 0; i < lut.size(); ++i) lut[i] = int8_t((int(i * 37) % 73) - 36);
        std::vector<int32_t> toks = {0, 1, 2, 3};

        // CPU reference for all 4 tiers
        static const float emb_nf4[16] = {
            -2.7325895f, -2.0690172f, -1.6180464f, -1.2562312f,
            -0.9423405f, -0.6567591f, -0.3880483f, -0.1283950f,
             0.1283950f,  0.3880483f,  0.6567591f,  0.9423405f,
             1.2562312f,  1.6180464f,  2.0690172f,  2.7325895f};
        static const float emb_nf3[8] = {
            -2.1519456f, -1.3439093f, -0.7560053f, -0.2450942f,
             0.2450942f,  0.7560053f,  1.3439093f,  2.1519456f};
        std::vector<float> ref_emb(4 * 2304, 0.0f);
        for (int ti = 0; ti < 4; ++ti) {
            if (ti == 3) {
                std::memcpy(ref_emb.data() + ti * 2304, t0w.data(), 2304 * 4);
                continue;
            }
            std::vector<float> qv(2304, 0.0f);
            if (ti == 0) {
                for (int idx = 0; idx < 2304; ++idx) {
                    uint8_t byte = q4q[idx >> 1];
                    uint32_t q = (idx & 1) ? (byte >> 4) : (byte & 0xF);
                    qv[idx] = emb_nf4[q] * __half2float(q4sc[idx >> 7]);
                }
            } else if (ti == 1) {
                for (int idx = 0; idx < 2304; ++idx) {
                    uint32_t grp = idx >> 7, oct = (idx >> 3) & 15u, bo = grp * 48 + oct * 3;
                    uint32_t w = q3q[bo] | (uint32_t(q3q[bo + 1]) << 8) | (uint32_t(q3q[bo + 2]) << 16);
                    uint32_t q = (w >> ((idx & 7) * 3)) & 7u;
                    qv[idx] = emb_nf3[q] * __half2float(q3sc[grp]);
                }
            } else {
                const uint32_t r = 7, pad = (r + 15) / r;
                uint16_t bits[4][152] = {};
                for (uint32_t ch = 0; ch < 4; ++ch) {
                    for (uint32_t g18 = 0; g18 < 18; ++g18) {
                        const uint8_t* src = tailp.data() + (ch * 18 + g18) * r;
                        uint64_t acc = 0;
                        for (uint32_t k = 0; k < r; ++k) acc = (acc << 8) | src[k];
                        for (uint32_t k = 0; k < 8; ++k)
                            bits[ch][pad + g18 * 8 + k] = uint16_t((acc >> ((7 - k) * r)) & ((1u << r) - 1));
                    }
                    for (uint32_t k = 0; k < pad; ++k) bits[ch][k] = bits[ch][144 + k];
                    float al = __half2float(tailal[0]);
                    for (uint32_t j = 0; j < 144; ++j) {
                        uint32_t st = 0;
                        for (uint32_t k = 0; k < pad; ++k) st = (st << r) | bits[ch][j + k + 1];
                        uint32_t h = (st ^ ((st >> 8) & 0xFFu)) * 34997u;
                        h = (h ^ ((h >> 7) & 0x1FFu)) * 56109u;
                        uint32_t idx = ((h >> 9) & 0x7Fu) ^ (h & 0x3FFu);
                        uint32_t signs = (h >> 10) & 0xFu;
                        uint32_t rot = (h >> 14) & 3u;
                        for (uint32_t l4 = 0; l4 < 4; ++l4) {
                            float fv = float(lut[idx * 4 + ((l4 + rot) & 3u)]) / 36.0f;
                            if (signs & (1u << l4)) fv = -fv;
                            qv[ch * 576 + j * 4 + l4] = fv * al;
                        }
                    }
                }
            }
            for (int b = 0; b < 9; ++b) {
                std::vector<float> tmp(256, 0.0f);
                for (int t = 0; t < 256; ++t) {
                    float acc = 0.0f;
                    for (int j = 0; j < 9; ++j) acc += eq9[j * 9 + b] * qv[j * 256 + t];
                    tmp[t] = acc;
                }
                cpu_fwht(tmp);
                for (int t = 0; t < 256; ++t)
                    ref_emb[ti * 2304 + b * 256 + t] = tmp[t] * esg[b * 256 + t];
            }
        }

        void *dtier, *drow, *dq4q, *dq4sc, *dq3q, *dq3sc, *dtp, *dtal, *dt0, *desg, *deq9, *dlut, *dtoks;
        float *dout;
        CHECK_HIP(hipMalloc(&dtier, 4)); CHECK_HIP(hipMalloc(&drow, 16));
        CHECK_HIP(hipMalloc(&dq4q, q4q.size())); CHECK_HIP(hipMalloc(&dq4sc, q4sc.size() * 2));
        CHECK_HIP(hipMalloc(&dq3q, q3q.size())); CHECK_HIP(hipMalloc(&dq3sc, q3sc.size() * 2));
        CHECK_HIP(hipMalloc(&dtp, tailp.size())); CHECK_HIP(hipMalloc(&dtal, tailal.size() * 2));
        CHECK_HIP(hipMalloc(&dt0, t0w.size() * 4)); CHECK_HIP(hipMalloc(&desg, esg.size() * 4));
        CHECK_HIP(hipMalloc(&deq9, eq9.size() * 4)); CHECK_HIP(hipMalloc(&dlut, lut.size()));
        CHECK_HIP(hipMalloc(&dtoks, toks.size() * 4)); CHECK_HIP(hipMalloc(&dout, 4 * 2304 * 4));
        CHECK_HIP(hipMemcpy(dtier, tier.data(), 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(drow, row_of.data(), 16, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dq4q, q4q.data(), q4q.size(), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dq4sc, q4sc.data(), q4sc.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dq3q, q3q.data(), q3q.size(), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dq3sc, q3sc.data(), q3sc.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dtp, tailp.data(), tailp.size(), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dtal, tailal.data(), tailal.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dt0, t0w.data(), t0w.size() * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(desg, esg.data(), esg.size() * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(deq9, eq9.data(), eq9.size() * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dlut, lut.data(), lut.size(), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dtoks, toks.data(), toks.size() * 4, hipMemcpyHostToDevice));

        CHECK_HIP(hipError_t(tki_fv51_embed(
            static_cast<uint8_t*>(dtier), static_cast<uint32_t*>(drow),
            static_cast<uint8_t*>(dq4q), dq4sc, static_cast<uint8_t*>(dq3q), dq3sc,
            static_cast<uint8_t*>(dtp), dtal, static_cast<float*>(dt0),
            static_cast<float*>(desg), static_cast<float*>(deq9), static_cast<int8_t*>(dlut),
            static_cast<int32_t*>(dtoks), dout, 4, 4, 7, nullptr)));
        CHECK_HIP(hipDeviceSynchronize());
        std::vector<float> got_emb(4 * 2304);
        CHECK_HIP(hipMemcpy(got_emb.data(), dout, got_emb.size() * 4, hipMemcpyDeviceToHost));
        float demb = max_abs_diff(ref_emb, got_emb);
        std::printf("fv51_embed(tiers 0..3):max_diff=%.3e\n", demb);
        if (demb > 1e-5f) std::exit(27);

        CHECK_HIP(hipFree(dtier)); CHECK_HIP(hipFree(drow));
        CHECK_HIP(hipFree(dq4q)); CHECK_HIP(hipFree(dq4sc));
        CHECK_HIP(hipFree(dq3q)); CHECK_HIP(hipFree(dq3sc));
        CHECK_HIP(hipFree(dtp)); CHECK_HIP(hipFree(dtal));
        CHECK_HIP(hipFree(dt0)); CHECK_HIP(hipFree(desg));
        CHECK_HIP(hipFree(deq9)); CHECK_HIP(hipFree(dlut));
        CHECK_HIP(hipFree(dtoks)); CHECK_HIP(hipFree(dout));
    }
}

static void test_tree_spec_kernels() {
    // 1. Tree ShortConv-4 (static, dynamic, _add, and fused KV) parity vs sequential paths
    // Tree (T=10):
    //   0 -> 1 -> 2 -> 3 -> 4   (main branch, depth 0..4)
    //   0 -> 5 -> 6 -> 7        (alt root branch, depth 0..3)
    //   1 -> 8 -> 9             (mid branch, depth 0..3)
    const int T = 10;
    const int parent[T] = {-1, 0, 1, 2, 3, 0, 5, 6, 1, 8};
    std::vector<int32_t> tree_lags(T * 3);
    std::vector<int32_t> tree_depth(T, 0);
    std::vector<uint32_t> tree_anc_mask(T, 0u);
    for (int t = 0; t < T; ++t) {
        int p1 = parent[t];
        int p2 = (p1 >= 0) ? parent[p1] : -2;
        int p3 = (p2 >= 0) ? parent[p2] : (p1 >= 0 ? -2 : -3);
        tree_lags[t * 3 + 0] = (p3 >= 0) ? p3 : (p2 >= 0 ? -1 : (p1 >= 0 ? -2 : -3));
        tree_lags[t * 3 + 1] = (p2 >= 0) ? p2 : (p1 >= 0 ? -1 : -2);
        tree_lags[t * 3 + 2] = (p1 >= 0) ? p1 : -1;
        tree_depth[t] = (p1 >= 0) ? (tree_depth[p1] + 1) : 0;
        uint32_t m = 1u << t;
        for (int a = p1; a >= 0; a = parent[a]) m |= (1u << a);
        tree_anc_mask[t] = m;
    }
    const std::vector<std::vector<int>> paths = {
        {0, 1, 2, 3, 4},
        {0, 5, 6, 7},
        {0, 1, 8, 9},
    };
    {
        const int C = 512, n_heads = 4;
        auto cur_k = make_vec(T * C, 601, 0.5f);
        auto cur_v = make_vec(T * C, 602, 0.5f);
        auto sw_k  = make_vec(C * 4, 603, 0.3f);
        auto sw_v  = make_vec(C * 4, 604, 0.3f);
        auto dyn_k = make_vec(T * n_heads * 4, 605, 0.25f);
        auto dyn_v = make_vec(T * n_heads * 4, 606, 0.25f);
        auto h0_k  = make_vec(3 * C, 607, 0.4f);
        auto h0_v  = make_vec(3 * C, 608, 0.4f);
        auto accum0 = make_vec(T * C, 609, 0.4f);

        float *dck, *dcv, *dswk, *dswv, *ddk, *ddv, *dhk, *dhv, *dtrk, *dtrv, *dok, *dov, *dacc;
        int32_t *dlags;
        CHECK_HIP(hipMalloc(&dck, cur_k.size() * 4));
        CHECK_HIP(hipMalloc(&dcv, cur_v.size() * 4));
        CHECK_HIP(hipMalloc(&dswk, sw_k.size() * 4));
        CHECK_HIP(hipMalloc(&dswv, sw_v.size() * 4));
        CHECK_HIP(hipMalloc(&ddk, dyn_k.size() * 4));
        CHECK_HIP(hipMalloc(&ddv, dyn_v.size() * 4));
        CHECK_HIP(hipMalloc(&dhk, h0_k.size() * 4));
        CHECK_HIP(hipMalloc(&dhv, h0_v.size() * 4));
        CHECK_HIP(hipMalloc(&dtrk, T * 3 * C * 4));
        CHECK_HIP(hipMalloc(&dtrv, T * 3 * C * 4));
        CHECK_HIP(hipMalloc(&dok, T * C * 4));
        CHECK_HIP(hipMalloc(&dov, T * C * 4));
        CHECK_HIP(hipMalloc(&dacc, T * C * 4));
        CHECK_HIP(hipMalloc(&dlags, tree_lags.size() * 4));

        CHECK_HIP(hipMemcpy(dck, cur_k.data(), cur_k.size() * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dcv, cur_v.data(), cur_v.size() * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dswk, sw_k.data(), sw_k.size() * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dswv, sw_v.data(), sw_v.size() * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(ddk, dyn_k.data(), dyn_k.size() * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(ddv, dyn_v.data(), dyn_v.size() * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dhk, h0_k.data(), h0_k.size() * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dhv, h0_v.data(), h0_v.size() * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dacc, accum0.data(), accum0.size() * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dlags, tree_lags.data(), tree_lags.size() * 4, hipMemcpyHostToDevice));

        CHECK_HIP(hipError_t(tki_sconv4_kv_tree_trace(
            dck, dswk, ddk, dhk, dtrk, dok,
            dcv, dswv, ddv, dhv, dtrv, dov,
            dlags, T, C, n_heads, nullptr)));
        CHECK_HIP(hipError_t(tki_sconv4_tree_trace_add(
            dck, dswk, nullptr, dhk, nullptr, dacc,
            dlags, T, C, 0, nullptr)));
        CHECK_HIP(hipDeviceSynchronize());

        std::vector<float> got_k(T * C), got_v(T * C), got_trk(T * 3 * C), got_trv(T * 3 * C);
        std::vector<float> got_acc(T * C), got_hk_after(3 * C);
        CHECK_HIP(hipMemcpy(got_k.data(), dok, got_k.size() * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(got_v.data(), dov, got_v.size() * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(got_trk.data(), dtrk, got_trk.size() * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(got_trv.data(), dtrv, got_trv.size() * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(got_acc.data(), dacc, got_acc.size() * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(got_hk_after.data(), dhk, got_hk_after.size() * 4, hipMemcpyDeviceToHost));
        if (max_abs_diff(h0_k, got_hk_after) > 0.0f) {
            std::fprintf(stderr, "sconv4_tree mutated input history!\n");
            std::exit(31);
        }

        // Compare every node on every branch against sequential tki_sconv4_seq_trace!
        float max_d_kv = 0.0f, max_d_tr = 0.0f, max_d_add = 0.0f;
        for (const auto& path : paths) {
            const int L = static_cast<int>(path.size());
            std::vector<float> pk(L * C), pv(L * C), pdk(L * n_heads * 4), pdv(L * n_heads * 4), pacc(L * C);
            for (int i = 0; i < L; ++i) {
                int nd = path[i];
                std::memcpy(&pk[i * C], &cur_k[nd * C], C * 4);
                std::memcpy(&pv[i * C], &cur_v[nd * C], C * 4);
                std::memcpy(&pdk[i * n_heads * 4], &dyn_k[nd * n_heads * 4], n_heads * 16);
                std::memcpy(&pdv[i * n_heads * 4], &dyn_v[nd * n_heads * 4], n_heads * 16);
                std::memcpy(&pacc[i * C], &accum0[nd * C], C * 4);
            }
            float *rck, *rcv, *rdk, *rdv, *rhk, *rhv, *rtrk, *rtrv, *rok, *rov, *racc;
            CHECK_HIP(hipMalloc(&rck, pk.size() * 4)); CHECK_HIP(hipMalloc(&rcv, pv.size() * 4));
            CHECK_HIP(hipMalloc(&rdk, pdk.size() * 4)); CHECK_HIP(hipMalloc(&rdv, pdv.size() * 4));
            CHECK_HIP(hipMalloc(&rhk, 3 * C * 4)); CHECK_HIP(hipMalloc(&rhv, 3 * C * 4));
            CHECK_HIP(hipMalloc(&rtrk, L * 3 * C * 4)); CHECK_HIP(hipMalloc(&rtrv, L * 3 * C * 4));
            CHECK_HIP(hipMalloc(&rok, L * C * 4)); CHECK_HIP(hipMalloc(&rov, L * C * 4));
            CHECK_HIP(hipMalloc(&racc, L * C * 4));
            CHECK_HIP(hipMemcpy(rck, pk.data(), pk.size() * 4, hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(rcv, pv.data(), pv.size() * 4, hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(rdk, pdk.data(), pdk.size() * 4, hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(rdv, pdv.data(), pdv.size() * 4, hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(rhk, h0_k.data(), 3 * C * 4, hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(rhv, h0_v.data(), 3 * C * 4, hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(racc, pacc.data(), pacc.size() * 4, hipMemcpyHostToDevice));
            CHECK_HIP(hipError_t(tki_sconv4_kv_seq_trace(
                rck, dswk, rdk, rhk, rtrk, rok,
                rcv, dswv, rdv, rhv, rtrv, rov,
                L, C, n_heads, nullptr)));
            CHECK_HIP(hipMemcpy(rhk, h0_k.data(), 3 * C * 4, hipMemcpyHostToDevice));
            CHECK_HIP(hipError_t(tki_sconv4_seq_trace_add(
                rck, dswk, nullptr, rhk, nullptr, racc, L, C, 0, nullptr)));
            CHECK_HIP(hipDeviceSynchronize());
            std::vector<float> ref_k(L * C), ref_v(L * C), ref_trk(L * 3 * C), ref_trv(L * 3 * C), ref_acc(L * C);
            CHECK_HIP(hipMemcpy(ref_k.data(), rok, ref_k.size() * 4, hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(ref_v.data(), rov, ref_v.size() * 4, hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(ref_trk.data(), rtrk, ref_trk.size() * 4, hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(ref_trv.data(), rtrv, ref_trv.size() * 4, hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(ref_acc.data(), racc, ref_acc.size() * 4, hipMemcpyDeviceToHost));
            for (int i = 0; i < L; ++i) {
                int nd = path[i];
                for (int c = 0; c < C; ++c) {
                    max_d_kv = std::max(max_d_kv, std::fabs(got_k[nd * C + c] - ref_k[i * C + c]));
                    max_d_kv = std::max(max_d_kv, std::fabs(got_v[nd * C + c] - ref_v[i * C + c]));
                    max_d_add = std::max(max_d_add, std::fabs(got_acc[nd * C + c] - ref_acc[i * C + c]));
                }
                for (int c = 0; c < 3 * C; ++c) {
                    max_d_tr = std::max(max_d_tr, std::fabs(got_trk[nd * 3 * C + c] - ref_trk[i * 3 * C + c]));
                    max_d_tr = std::max(max_d_tr, std::fabs(got_trv[nd * 3 * C + c] - ref_trv[i * 3 * C + c]));
                }
            }
            CHECK_HIP(hipFree(rck)); CHECK_HIP(hipFree(rcv));
            CHECK_HIP(hipFree(rdk)); CHECK_HIP(hipFree(rdv));
            CHECK_HIP(hipFree(rhk)); CHECK_HIP(hipFree(rhv));
            CHECK_HIP(hipFree(rtrk)); CHECK_HIP(hipFree(rtrv));
            CHECK_HIP(hipFree(rok)); CHECK_HIP(hipFree(rov));
            CHECK_HIP(hipFree(racc));
        }
        std::printf("sconv4_tree(T=10):     kv=%.3e  tr=%.3e  add=%.3e\n", max_d_kv, max_d_tr, max_d_add);
        if (max_d_kv > 1e-6f || max_d_tr > 1e-6f || max_d_add > 1e-6f) std::exit(31);

        CHECK_HIP(hipFree(dck)); CHECK_HIP(hipFree(dcv));
        CHECK_HIP(hipFree(dswk)); CHECK_HIP(hipFree(dswv));
        CHECK_HIP(hipFree(ddk)); CHECK_HIP(hipFree(ddv));
        CHECK_HIP(hipFree(dhk)); CHECK_HIP(hipFree(dhv));
        CHECK_HIP(hipFree(dtrk)); CHECK_HIP(hipFree(dtrv));
        CHECK_HIP(hipFree(dok)); CHECK_HIP(hipFree(dov));
        CHECK_HIP(hipFree(dacc)); CHECK_HIP(hipFree(dlags));
    }

    // 2. Tree-masked GQA-3 Split-KV Attention + KV Row Compaction on both SWA-F16 & Global-RHT_K4V4
    for (int mode = 0; mode < 2; ++mode) {
        const int is_swa = (mode == 0) ? 1 : 0;
        const int kv_fmt = (mode == 0) ? TKI_KV_F16 : TKI_KV_RHT_K4V4;
        const int n_head = 6, n_kv = 2, head_dim = 128, d_rel = 16, rel_extent = 64;
        const int swa_win = 128, kv_cap = 256;
        const int pos0 = 135; // > swa_win to exercise SWA wrap + prefix tiles + RelPos!
        const int n_split = 4;

        auto k_pref = make_vec(pos0 * n_kv * head_dim, 701 + mode, 0.5f);
        auto v_pref = make_vec(pos0 * n_kv * head_dim, 702 + mode, 0.5f);
        auto q_tree = make_vec(T * n_head * head_dim, 703 + mode, 0.5f);
        auto r_tree = make_vec(T * n_head * d_rel, 704 + mode, 0.3f);
        auto k_tree = make_vec(T * n_kv * head_dim, 705 + mode, 0.5f);
        auto v_tree = make_vec(T * n_kv * head_dim, 706 + mode, 0.5f);
        auto sinks  = make_vec(T * n_head, 707 + mode, 0.2f);
        auto gate_a = make_vec(T * n_head * head_dim, 708 + mode, 0.5f);
        auto rel_pt = make_vec(rel_extent * d_rel, 709 + mode, 0.2f);

        // Next-step probe query after compacting alt branch {0, 5, 6, 7} -> {pos0..pos0+3}
        auto q_next = make_vec(n_head * head_dim, 710 + mode, 0.5f);
        auto r_next = make_vec(n_head * d_rel, 711 + mode, 0.3f);
        auto k_next = make_vec(n_kv * head_dim, 712 + mode, 0.5f);
        auto v_next = make_vec(n_kv * head_dim, 713 + mode, 0.5f);
        auto s_next = make_vec(n_head, 714 + mode, 0.2f);
        auto g_next = make_vec(n_head * head_dim, 715 + mode, 0.5f);

        const size_t kv_bytes = (kv_fmt == TKI_KV_F16)
            ? (size_t(kv_cap) * n_kv * head_dim * 2)
            : (size_t(kv_cap) * n_kv * (head_dim / 2));
        const size_t sc_bytes = size_t(kv_cap) * n_kv * 2 * 2;

        void *dkb, *dvb, *dks = nullptr, *dvs = nullptr;
        void *dkb_ref, *dvb_ref, *dks_ref = nullptr, *dvs_ref = nullptr;
        CHECK_HIP(hipMalloc(&dkb, kv_bytes)); CHECK_HIP(hipMalloc(&dvb, kv_bytes));
        CHECK_HIP(hipMalloc(&dkb_ref, kv_bytes)); CHECK_HIP(hipMalloc(&dvb_ref, kv_bytes));
        if (!is_swa) {
            CHECK_HIP(hipMalloc(&dks, sc_bytes)); CHECK_HIP(hipMalloc(&dvs, sc_bytes));
            CHECK_HIP(hipMalloc(&dks_ref, sc_bytes)); CHECK_HIP(hipMalloc(&dvs_ref, sc_bytes));
        }

        float *dkp, *dvp, *dqt, *drt, *dkt, *dvt, *dst, *dgt, *drpt, *dscr, *dout_tree;
        int32_t *dpos, *dkvslot, *dkvpos0, *ddepth;
        uint32_t *dmask;
        CHECK_HIP(hipMalloc(&dkp, k_pref.size() * 4)); CHECK_HIP(hipMalloc(&dvp, v_pref.size() * 4));
        CHECK_HIP(hipMalloc(&dqt, q_tree.size() * 4)); CHECK_HIP(hipMalloc(&drt, r_tree.size() * 4));
        CHECK_HIP(hipMalloc(&dkt, k_tree.size() * 4)); CHECK_HIP(hipMalloc(&dvt, v_tree.size() * 4));
        CHECK_HIP(hipMalloc(&dst, sinks.size() * 4));  CHECK_HIP(hipMalloc(&dgt, gate_a.size() * 4));
        CHECK_HIP(hipMalloc(&drpt, rel_pt.size() * 4));
        CHECK_HIP(hipMalloc(&dscr, size_t(T) * n_head * n_split * (head_dim + 2) * 4));
        CHECK_HIP(hipMalloc(&dout_tree, size_t(T) * n_head * head_dim * 4));
        CHECK_HIP(hipMalloc(&dpos, T * 4)); CHECK_HIP(hipMalloc(&dkvslot, T * 4));
        CHECK_HIP(hipMalloc(&dkvpos0, 4));  CHECK_HIP(hipMalloc(&ddepth, T * 4));
        CHECK_HIP(hipMalloc(&dmask, T * 4));

        CHECK_HIP(hipMemcpy(dkp, k_pref.data(), k_pref.size() * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dvp, v_pref.data(), v_pref.size() * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dqt, q_tree.data(), q_tree.size() * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(drt, r_tree.data(), r_tree.size() * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dkt, k_tree.data(), k_tree.size() * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dvt, v_tree.data(), v_tree.size() * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dst, sinks.data(), sinks.size() * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dgt, gate_a.data(), gate_a.size() * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(drpt, rel_pt.data(), rel_pt.size() * 4, hipMemcpyHostToDevice));

        std::vector<int32_t> pos_h(T), kvslot_h(T);
        for (int t = 0; t < T; ++t) {
            pos_h[t] = pos0 + tree_depth[t];
            kvslot_h[t] = pos0 + t;
        }
        CHECK_HIP(hipMemcpy(dpos, pos_h.data(), T * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dkvslot, kvslot_h.data(), T * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dkvpos0, &pos0, 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(ddepth, tree_depth.data(), T * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dmask, tree_anc_mask.data(), T * 4, hipMemcpyHostToDevice));

        // Populate prefix KV, then store tree nodes into [pos0..pos0+T-1] and run tree verify!
        CHECK_HIP(hipError_t(tki_kv_store_seq(dkp, dvp, dkb, dvb, dks, dvs, nullptr,
                                              0, pos0, n_kv, head_dim, kv_cap, is_swa, kv_fmt, 0, nullptr)));
        CHECK_HIP(hipError_t(tki_kv_store_seq_dev(dkt, dvt, dkb, dvb, dks, dvs, nullptr,
                                                  dkvslot, T, n_kv, head_dim, kv_cap, is_swa, kv_fmt, 0, nullptr)));
        CHECK_HIP(hipError_t(tki_attn_verify_tree_split(
            dqt, drt, dst, dgt, drpt, dkb, dvb, dks, dvs, nullptr,
            dscr, dout_tree, dpos, dkvpos0, dmask, ddepth,
            T, n_head, n_kv, head_dim, d_rel, rel_extent, swa_win, kv_cap,
            is_swa, kv_fmt, 0, n_split, nullptr)));
        CHECK_HIP(hipDeviceSynchronize());

        std::vector<float> got_tree(T * n_head * head_dim);
        CHECK_HIP(hipMemcpy(got_tree.data(), dout_tree, got_tree.size() * 4, hipMemcpyDeviceToHost));

        // Compare EVERY node on ALL 3 branches against independent linear verify along that branch!
        float max_attn_diff = 0.0f;
        for (const auto& path : paths) {
            const int L = static_cast<int>(path.size());
            std::vector<float> pq(L * n_head * head_dim), pr(L * n_head * d_rel);
            std::vector<float> pk(L * n_kv * head_dim), pv(L * n_kv * head_dim);
            std::vector<float> ps(L * n_head), pg(L * n_head * head_dim);
            std::vector<int32_t> ppos(L);
            for (int i = 0; i < L; ++i) {
                int nd = path[i];
                ppos[i] = pos0 + i;
                std::memcpy(&pq[i * n_head * head_dim], &q_tree[nd * n_head * head_dim], n_head * head_dim * 4);
                std::memcpy(&pr[i * n_head * d_rel], &r_tree[nd * n_head * d_rel], n_head * d_rel * 4);
                std::memcpy(&pk[i * n_kv * head_dim], &k_tree[nd * n_kv * head_dim], n_kv * head_dim * 4);
                std::memcpy(&pv[i * n_kv * head_dim], &v_tree[nd * n_kv * head_dim], n_kv * head_dim * 4);
                std::memcpy(&ps[i * n_head], &sinks[nd * n_head], n_head * 4);
                std::memcpy(&pg[i * n_head * head_dim], &gate_a[nd * n_head * head_dim], n_head * head_dim * 4);
            }
            float *rq, *rr, *rk, *rv, *rs, *rg, *rout;
            int32_t *rpos;
            CHECK_HIP(hipMalloc(&rq, pq.size() * 4)); CHECK_HIP(hipMalloc(&rr, pr.size() * 4));
            CHECK_HIP(hipMalloc(&rk, pk.size() * 4)); CHECK_HIP(hipMalloc(&rv, pv.size() * 4));
            CHECK_HIP(hipMalloc(&rs, ps.size() * 4)); CHECK_HIP(hipMalloc(&rg, pg.size() * 4));
            CHECK_HIP(hipMalloc(&rout, pq.size() * 4)); CHECK_HIP(hipMalloc(&rpos, L * 4));
            CHECK_HIP(hipMemcpy(rq, pq.data(), pq.size() * 4, hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(rr, pr.data(), pr.size() * 4, hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(rk, pk.data(), pk.size() * 4, hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(rv, pv.data(), pv.size() * 4, hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(rs, ps.data(), ps.size() * 4, hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(rg, pg.data(), pg.size() * 4, hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(rpos, ppos.data(), L * 4, hipMemcpyHostToDevice));

            CHECK_HIP(hipError_t(tki_kv_store_seq(dkp, dvp, dkb_ref, dvb_ref, dks_ref, dvs_ref, nullptr,
                                                  0, pos0, n_kv, head_dim, kv_cap, is_swa, kv_fmt, 0, nullptr)));
            CHECK_HIP(hipError_t(tki_kv_store_seq_dev(rk, rv, dkb_ref, dvb_ref, dks_ref, dvs_ref, nullptr,
                                                      rpos, L, n_kv, head_dim, kv_cap, is_swa, kv_fmt, 0, nullptr)));
            CHECK_HIP(hipError_t(tki_attn_prefill_seq_dev_split(
                rq, rr, rs, rg, drpt, dkb_ref, dvb_ref, dks_ref, dvs_ref, nullptr,
                dscr, rout, rpos, L, n_head, n_kv, head_dim, d_rel, rel_extent,
                swa_win, kv_cap, is_swa, kv_fmt, 0, n_split, nullptr)));
            CHECK_HIP(hipDeviceSynchronize());
            std::vector<float> ref_out(L * n_head * head_dim);
            CHECK_HIP(hipMemcpy(ref_out.data(), rout, ref_out.size() * 4, hipMemcpyDeviceToHost));
            for (int i = 0; i < L; ++i) {
                int nd = path[i];
                for (int c = 0; c < n_head * head_dim; ++c) {
                    max_attn_diff = std::max(
                        max_attn_diff,
                        std::fabs(got_tree[nd * n_head * head_dim + c] - ref_out[i * n_head * head_dim + c]));
                }
            }

            // For alt branch {0, 5, 6, 7}, also test tki_kv_compact_rows (including overlapping chain 5->1,6->2,7->3)!
            if (path == std::vector<int>{0, 5, 6, 7}) {
                std::vector<int32_t> src_p = {pos0 + 5, pos0 + 6, pos0 + 7};
                std::vector<int32_t> dst_p = {pos0 + 1, pos0 + 2, pos0 + 3};
                int32_t *dsrc, *ddst, *dnextpos;
                float *dqn, *drn, *dkn, *dvn, *dsn, *dgn, *do_cmp, *do_ref;
                CHECK_HIP(hipMalloc(&dsrc, 12)); CHECK_HIP(hipMalloc(&ddst, 12));
                CHECK_HIP(hipMalloc(&dnextpos, 4));
                CHECK_HIP(hipMalloc(&dqn, q_next.size() * 4)); CHECK_HIP(hipMalloc(&drn, r_next.size() * 4));
                CHECK_HIP(hipMalloc(&dkn, k_next.size() * 4)); CHECK_HIP(hipMalloc(&dvn, v_next.size() * 4));
                CHECK_HIP(hipMalloc(&dsn, s_next.size() * 4)); CHECK_HIP(hipMalloc(&dgn, g_next.size() * 4));
                CHECK_HIP(hipMalloc(&do_cmp, q_next.size() * 4)); CHECK_HIP(hipMalloc(&do_ref, q_next.size() * 4));
                CHECK_HIP(hipMemcpy(dsrc, src_p.data(), 12, hipMemcpyHostToDevice));
                CHECK_HIP(hipMemcpy(ddst, dst_p.data(), 12, hipMemcpyHostToDevice));
                int32_t next_pos = pos0 + 4;
                CHECK_HIP(hipMemcpy(dnextpos, &next_pos, 4, hipMemcpyHostToDevice));
                CHECK_HIP(hipMemcpy(dqn, q_next.data(), q_next.size() * 4, hipMemcpyHostToDevice));
                CHECK_HIP(hipMemcpy(drn, r_next.data(), r_next.size() * 4, hipMemcpyHostToDevice));
                CHECK_HIP(hipMemcpy(dkn, k_next.data(), k_next.size() * 4, hipMemcpyHostToDevice));
                CHECK_HIP(hipMemcpy(dvn, v_next.data(), v_next.size() * 4, hipMemcpyHostToDevice));
                CHECK_HIP(hipMemcpy(dsn, s_next.data(), s_next.size() * 4, hipMemcpyHostToDevice));
                CHECK_HIP(hipMemcpy(dgn, g_next.data(), g_next.size() * 4, hipMemcpyHostToDevice));

                CHECK_HIP(hipError_t(tki_kv_compact_rows(
                    dkb, dvb, dks, dvs, nullptr, dsrc, ddst, 3,
                    n_kv, head_dim, kv_cap, is_swa, kv_fmt, 0, nullptr)));
                // Store next token into BOTH compacted tree KV and clean ref KV, then run attention!
                CHECK_HIP(hipError_t(tki_kv_store_seq_dev(
                    dkn, dvn, dkb, dvb, dks, dvs, nullptr, dnextpos, 1,
                    n_kv, head_dim, kv_cap, is_swa, kv_fmt, 0, nullptr)));
                CHECK_HIP(hipError_t(tki_kv_store_seq_dev(
                    dkn, dvn, dkb_ref, dvb_ref, dks_ref, dvs_ref, nullptr, dnextpos, 1,
                    n_kv, head_dim, kv_cap, is_swa, kv_fmt, 0, nullptr)));
                CHECK_HIP(hipError_t(tki_attn_prefill_seq_dev_split(
                    dqn, drn, dsn, dgn, drpt, dkb, dvb, dks, dvs, nullptr,
                    dscr, do_cmp, dnextpos, 1, n_head, n_kv, head_dim, d_rel, rel_extent,
                    swa_win, kv_cap, is_swa, kv_fmt, 0, n_split, nullptr)));
                CHECK_HIP(hipError_t(tki_attn_prefill_seq_dev_split(
                    dqn, drn, dsn, dgn, drpt, dkb_ref, dvb_ref, dks_ref, dvs_ref, nullptr,
                    dscr, do_ref, dnextpos, 1, n_head, n_kv, head_dim, d_rel, rel_extent,
                    swa_win, kv_cap, is_swa, kv_fmt, 0, n_split, nullptr)));
                CHECK_HIP(hipDeviceSynchronize());
                std::vector<float> hc(q_next.size()), hr(q_next.size());
                CHECK_HIP(hipMemcpy(hc.data(), do_cmp, hc.size() * 4, hipMemcpyDeviceToHost));
                CHECK_HIP(hipMemcpy(hr.data(), do_ref, hr.size() * 4, hipMemcpyDeviceToHost));
                float dcmp = max_abs_diff(hc, hr);
                std::printf("kv_compact(%s):       max_diff=%.3e\n", is_swa ? "swa_f16" : "rht_k4v4", dcmp);
                if (dcmp > 1e-6f) std::exit(32);

                CHECK_HIP(hipFree(dsrc)); CHECK_HIP(hipFree(ddst)); CHECK_HIP(hipFree(dnextpos));
                CHECK_HIP(hipFree(dqn)); CHECK_HIP(hipFree(drn));
                CHECK_HIP(hipFree(dkn)); CHECK_HIP(hipFree(dvn));
                CHECK_HIP(hipFree(dsn)); CHECK_HIP(hipFree(dgn));
                CHECK_HIP(hipFree(do_cmp)); CHECK_HIP(hipFree(do_ref));
            }

            CHECK_HIP(hipFree(rq)); CHECK_HIP(hipFree(rr));
            CHECK_HIP(hipFree(rk)); CHECK_HIP(hipFree(rv));
            CHECK_HIP(hipFree(rs)); CHECK_HIP(hipFree(rg));
            CHECK_HIP(hipFree(rout)); CHECK_HIP(hipFree(rpos));
        }
        std::printf("attn_tree(%s):        max_diff=%.3e\n", is_swa ? "swa_f16" : "rht_k4v4", max_attn_diff);
        if (max_attn_diff > 1e-5f) std::exit(33);

        CHECK_HIP(hipFree(dkb)); CHECK_HIP(hipFree(dvb));
        CHECK_HIP(hipFree(dkb_ref)); CHECK_HIP(hipFree(dvb_ref));
        if (!is_swa) {
            CHECK_HIP(hipFree(dks)); CHECK_HIP(hipFree(dvs));
            CHECK_HIP(hipFree(dks_ref)); CHECK_HIP(hipFree(dvs_ref));
        }
        CHECK_HIP(hipFree(dkp)); CHECK_HIP(hipFree(dvp));
        CHECK_HIP(hipFree(dqt)); CHECK_HIP(hipFree(drt));
        CHECK_HIP(hipFree(dkt)); CHECK_HIP(hipFree(dvt));
        CHECK_HIP(hipFree(dst)); CHECK_HIP(hipFree(dgt));
        CHECK_HIP(hipFree(drpt)); CHECK_HIP(hipFree(dscr));
        CHECK_HIP(hipFree(dout_tree)); CHECK_HIP(hipFree(dpos));
        CHECK_HIP(hipFree(dkvslot)); CHECK_HIP(hipFree(dkvpos0));
        CHECK_HIP(hipFree(ddepth)); CHECK_HIP(hipFree(dmask));
    }

    // 3. tki_feag_shortlist_top2 exactness vs CPU reference
    {
        const int nv = 32826;
        const float cap = 30.0f;
        auto logits = make_vec(nv, 801, 4.0f);
        logits[12345] = 14.5f;
        logits[27777] = 13.8f;
        std::vector<int32_t> vids(nv);
        for (int i = 0; i < nv; ++i) vids[i] = i * 5 + 3;

        // CPU reference
        int b1 = -1, b2 = -1;
        float v1 = -1e30f, v2 = -1e30f;
        for (int i = 0; i < nv; ++i) {
            float v = logits[i];
            if (v > v1) { v2 = v1; b2 = b1; v1 = v; b1 = i; }
            else if (v > v2) { v2 = v; b2 = i; }
        }
        float c1 = cap * std::tanh(v1 / cap);
        float c2 = cap * std::tanh(v2 / cap);
        double sum = 0.0;
        for (int i = 0; i < nv; ++i) {
            float cv = cap * std::tanh(logits[i] / cap);
            if (cv - c1 > -20.0f) sum += std::exp(double(cv - c1));
        }
        float ref_p1 = float(1.0 / sum);
        float ref_p2 = float(std::exp(double(c2 - c1)) / sum);

        float *dl, *dc2;
        int32_t *dv, *dt2;
        CHECK_HIP(hipMalloc(&dl, nv * 4));
        CHECK_HIP(hipMalloc(&dv, nv * 4));
        CHECK_HIP(hipMalloc(&dt2, 8));
        CHECK_HIP(hipMalloc(&dc2, 8));
        CHECK_HIP(hipMemcpy(dl, logits.data(), nv * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dv, vids.data(), nv * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipError_t(tki_feag_shortlist_top2(dl, dv, nv, cap, dt2, dc2, nullptr)));
        CHECK_HIP(hipDeviceSynchronize());
        int32_t got_t[2];
        float got_p[2];
        CHECK_HIP(hipMemcpy(got_t, dt2, 8, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(got_p, dc2, 8, hipMemcpyDeviceToHost));
        float dp = std::max(std::fabs(got_p[0] - ref_p1), std::fabs(got_p[1] - ref_p2));
        std::printf("feag_shortlist_top2:   t=(%d,%d) p=(%.5f,%.5f) dp=%.3e\n",
                    got_t[0], got_t[1], got_p[0], got_p[1], dp);
        if (got_t[0] != vids[b1] || got_t[1] != vids[b2] || dp > 1e-5f) std::exit(34);
        CHECK_HIP(hipFree(dl)); CHECK_HIP(hipFree(dv));
        CHECK_HIP(hipFree(dt2)); CHECK_HIP(hipFree(dc2));
    }
}

static void test_fv51_verify_and_bench() {
    // Parity + optional TALUS_BENCH_FV51=1 GPU-event microbenchmark across m=1..32!
    auto make_bytes = [](size_t n, uint32_t seed) {
        std::vector<uint8_t> out(n);
        uint32_t s = seed;
        for (size_t i = 0; i < n; ++i) { s = s * 1664525u + 1013904223u; out[i] = uint8_t(s >> 24); }
        return out;
    };
    auto to_half_vec = [](const std::vector<float>& v) {
        std::vector<uint16_t> h(v.size());
        for (size_t i = 0; i < v.size(); ++i) {
            __half hv = __float2half(v[i]);
            std::memcpy(&h[i], &hv, 2);
        }
        return h;
    };
    const int d = 2304, q_dim = 3072, kv_dim = 1024, rel_dim = 384;
    auto mk_nf4 = [&](int in_c, int out_c, uint32_t seed) {
        const int g = in_c / 128, rbs = out_c / 32;
        std::vector<uint8_t> pay = make_bytes(size_t(rbs) * g * 128 * 16, seed);
        std::vector<uint16_t> sc = to_half_vec(make_vec(rbs * g * 32, seed + 1, 0.25f));
        return std::make_pair(std::move(pay), std::move(sc));
    };
    auto [qp, qsc]   = mk_nf4(d, q_dim, 901);
    auto [ogp, ogsc] = mk_nf4(d, q_dim, 903);
    auto [rp, rsc]   = mk_nf4(d, rel_dim, 905);
    auto [kp, ksc]   = mk_nf4(d, kv_dim, 907);
    auto [vp, vsc]   = mk_nf4(d, kv_dim, 909);
    auto [op, osc]   = mk_nf4(q_dim, d, 911);
    auto q_ea = to_half_vec(make_vec(q_dim * 32, 913, 0.15f));
    auto o_ea = to_half_vec(make_vec(d * 32, 915, 0.15f));

    const int max_m = 32;
    auto x2304 = to_half_vec(make_vec(3 * max_m * d, 920, 0.35f));
    auto x3072 = to_half_vec(make_vec(max_m * q_dim, 921, 0.35f));
    auto et    = make_vec(max_m * 32, 922, 0.25f);

    auto alloc_cp = [](const auto& vec) {
        void* p = nullptr;
        CHECK_HIP(hipMalloc(&p, vec.size() * sizeof(vec[0])));
        CHECK_HIP(hipMemcpy(p, vec.data(), vec.size() * sizeof(vec[0]), hipMemcpyHostToDevice));
        return p;
    };
    void *dqp = alloc_cp(qp), *dqsc = alloc_cp(qsc);
    void *dogp = alloc_cp(ogp), *dogsc = alloc_cp(ogsc);
    void *drp = alloc_cp(rp), *drsc = alloc_cp(rsc);
    void *dkp = alloc_cp(kp), *dksc = alloc_cp(ksc);
    void *dvp = alloc_cp(vp), *dvsc = alloc_cp(vsc);
    void *dop = alloc_cp(op), *dosc = alloc_cp(osc);
    void *dqea = alloc_cp(q_ea), *doea = alloc_cp(o_ea);
    void *dx2 = alloc_cp(x2304), *dx3 = alloc_cp(x3072), *det = alloc_cp(et);

    float *dq, *dog, *dr, *dk, *dv, *do_out;
    float *dq_ref, *dog_ref, *dr_ref, *dk_ref, *dv_ref, *do_ref;
    CHECK_HIP(hipMalloc(&dq, max_m * q_dim * 4));     CHECK_HIP(hipMalloc(&dq_ref, max_m * q_dim * 4));
    CHECK_HIP(hipMalloc(&dog, max_m * q_dim * 4));    CHECK_HIP(hipMalloc(&dog_ref, max_m * q_dim * 4));
    CHECK_HIP(hipMalloc(&dr, max_m * rel_dim * 4));   CHECK_HIP(hipMalloc(&dr_ref, max_m * rel_dim * 4));
    CHECK_HIP(hipMalloc(&dk, max_m * kv_dim * 4));    CHECK_HIP(hipMalloc(&dk_ref, max_m * kv_dim * 4));
    CHECK_HIP(hipMalloc(&dv, max_m * kv_dim * 4));    CHECK_HIP(hipMalloc(&dv_ref, max_m * kv_dim * 4));
    CHECK_HIP(hipMalloc(&do_out, max_m * d * 4));     CHECK_HIP(hipMalloc(&do_ref, max_m * d * 4));

    // Reference via 1-row calls (exact baseline!) for all m=0..31
    for (int r = 0; r < max_m; ++r) {
        auto* xr_r = static_cast<const uint16_t*>(dx2) + size_t(r) * d;
        auto* x3_r = static_cast<const uint16_t*>(dx3) + size_t(r) * q_dim;
        auto* et_r = static_cast<const float*>(det) + size_t(r) * 32;
        CHECK_HIP(hipError_t(tki_fv51_attn_qkv_nf4(
            dqp, dqsc, dogp, dogsc, drp, drsc, dkp, dksc, dvp, dvsc,
            dqea, et_r, xr_r,
            dq_ref + size_t(r) * q_dim, dog_ref + size_t(r) * q_dim,
            dr_ref + size_t(r) * rel_dim, dk_ref + size_t(r) * kv_dim,
            dv_ref + size_t(r) * kv_dim, 1, 3, 0, 0, nullptr)));
        CHECK_HIP(hipError_t(tki_fv51_nf4_g128(
            dop, dosc, x3_r, do_ref + size_t(r) * d, doea, et_r,
            nullptr, 0, 1, q_dim, d, d, nullptr)));
    }
    CHECK_HIP(hipDeviceSynchronize());

    std::vector<float> hq_ref(max_m * q_dim), hog_ref(max_m * q_dim), hr_ref(max_m * rel_dim);
    std::vector<float> hk_ref(max_m * kv_dim), hv_ref(max_m * kv_dim), ho_ref(max_m * d);
    CHECK_HIP(hipMemcpy(hq_ref.data(), dq_ref, hq_ref.size() * 4, hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(hog_ref.data(), dog_ref, hog_ref.size() * 4, hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(hr_ref.data(), dr_ref, hr_ref.size() * 4, hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(hk_ref.data(), dk_ref, hk_ref.size() * 4, hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(hv_ref.data(), dv_ref, hv_ref.size() * 4, hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(ho_ref.data(), do_ref, ho_ref.size() * 4, hipMemcpyDeviceToHost));

    float worst_qkv = 0.0f, worst_o = 0.0f;
    for (int m : {1, 2, 3, 4, 5, 8, 12, 16, 23, 32}) {
        CHECK_HIP(hipError_t(tki_fv51_attn_qkv_nf4(
            dqp, dqsc, dogp, dogsc, drp, drsc, dkp, dksc, dvp, dvsc,
            dqea, static_cast<const float*>(det), dx2,
            dq, dog, dr, dk, dv, m, 3, 0, 0, nullptr)));
        CHECK_HIP(hipError_t(tki_fv51_nf4_g128(
            dop, dosc, dx3, do_out, doea, static_cast<const float*>(det),
            nullptr, 0, m, q_dim, d, d, nullptr)));
        CHECK_HIP(hipDeviceSynchronize());
        std::vector<float> hq(m * q_dim), hog(m * q_dim), hr(m * rel_dim), hk(m * kv_dim), hv(m * kv_dim), ho(m * d);
        CHECK_HIP(hipMemcpy(hq.data(), dq, hq.size() * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(hog.data(), dog, hog.size() * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(hr.data(), dr, hr.size() * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(hk.data(), dk, hk.size() * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(hv.data(), dv, hv.size() * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(ho.data(), do_out, ho.size() * 4, hipMemcpyDeviceToHost));
        auto slice_diff = [](const std::vector<float>& got, const std::vector<float>& ref) {
            float mx = 0.0f;
            for (size_t i = 0; i < got.size(); ++i) mx = std::max(mx, std::fabs(got[i] - ref[i]));
            return mx;
        };
        float dm = std::max({slice_diff(hq, hq_ref), slice_diff(hog, hog_ref), slice_diff(hr, hr_ref),
                             slice_diff(hk, hk_ref), slice_diff(hv, hv_ref)});
        float do_d = slice_diff(ho, ho_ref);
        worst_qkv = std::max(worst_qkv, dm);
        worst_o = std::max(worst_o, do_d);
        if (dm > 3e-2f || do_d > 3e-2f) {
            std::fprintf(stderr, "fv51_nf4_verify(m=%d) FAIL: qkv=%.3e o=%.3e\n", m, dm, do_d);
            std::exit(35);
        }
    }
    std::printf("fv51_nf4_verify(m=1..32): qkv_diff=%.3e  o_diff=%.3e\n", worst_qkv, worst_o);

    // Realistic 128-expert Trellis MoE parity across r=4..8 and cnt=1,2,3,4,5,7,8,11!
    const int n_exp = 128;
    const uint32_t r_cycle[5] = {4u, 5u, 6u, 7u, 8u};
    std::vector<uint4> meta(n_exp);
    size_t gu_tot = 0, dn_tot = 0;
    for (int e = 0; e < n_exp; ++e) {
        uint32_t r_gu = r_cycle[e % 5];
        uint32_t r_dn = r_cycle[(e + 2) % 5];
        meta[e] = make_uint4(r_gu, r_dn, static_cast<uint32_t>(gu_tot), static_cast<uint32_t>(dn_tot));
        gu_tot += size_t(72) * 4u * size_t(r_gu * 576u);
        dn_tot += size_t(72) * 2u * size_t(r_dn * 576u);
    }
    // Fill payload deterministically using fast LCG (total ~145 MB, matches real 1 layer!)
    std::vector<uint8_t> gu_pay(gu_tot), dn_pay(dn_tot);
    {
        uint32_t st = 0x12345678u;
        uint32_t* p = reinterpret_cast<uint32_t*>(gu_pay.data());
        for (size_t i = 0; i < gu_tot / 4; ++i) { st = st * 1664525u + 1013904223u; p[i] = st; }
        uint32_t* q = reinterpret_cast<uint32_t*>(dn_pay.data());
        for (size_t i = 0; i < dn_tot / 4; ++i) { st = st * 1664525u + 1013904223u; q[i] = st; }
    }
    auto gu_al = to_half_vec(make_vec(n_exp * d, 930, 0.15f));
    auto dn_al = to_half_vec(make_vec(n_exp * d, 931, 0.15f));
    auto cb    = to_half_vec(make_vec(1024 * 4, 932, 0.5f));
    auto dn_rot_h = to_half_vec(make_vec(max_m * 8 * 1152, 933, 0.3f));

    void *d_gup = alloc_cp(gu_pay), *d_dnp = alloc_cp(dn_pay);
    void *d_gual = alloc_cp(gu_al), *d_dnal = alloc_cp(dn_al);
    void *d_meta = alloc_cp(meta), *d_cb = alloc_cp(cb), *d_dnr = alloc_cp(dn_rot_h);

    // Parity test at m=16 (128 routes with skewed counts 1,2,3,4,5,7,8,11!)
    {
        const int m = 16, top_k = 8, n_routes = m * top_k;
        std::vector<int32_t> rids(n_routes);
        std::vector<float> rw(n_routes);
        // Skewed realistic distribution hitting cnt = 1, 2, 3, 4, 5, 7, 8, 11 across r=4..8!
        const int counts[] = {11, 8, 7, 5, 4, 4, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2};
        int cur = 0, exp_i = 0;
        for (int c : counts) {
            for (int k = 0; k < c && cur < n_routes; ++k) rids[cur++] = exp_i;
            exp_i += 3;
        }
        while (cur < n_routes) { rids[cur++] = exp_i; exp_i = (exp_i + 1) % n_exp; }
        for (int i = 0; i < n_routes; ++i) rw[i] = 0.05f + 0.02f * float(i % 8);
        // Shuffle across tokens so each token has 8 distinct-ish experts
        std::vector<int32_t> rids_shuf(n_routes);
        for (int i = 0; i < n_routes; ++i) rids_shuf[(i * 7) % n_routes] = rids[i];

        int32_t *d_rids, *d_off, *d_idx;
        float *d_rw, *d_ew, *d_gu_grp, *d_gu_ref, *d_dn_ref, *d_mout_grp, *d_mout_ref;
        CHECK_HIP(hipMalloc(&d_rids, n_routes * 4));
        CHECK_HIP(hipMalloc(&d_rw, n_routes * 4));
        CHECK_HIP(hipMalloc(&d_off, (n_exp + 1) * 4));
        CHECK_HIP(hipMalloc(&d_idx, n_routes * 4));
        CHECK_HIP(hipMalloc(&d_ew, n_routes * 4));
        CHECK_HIP(hipMalloc(&d_gu_grp, n_routes * d * 4));
        CHECK_HIP(hipMalloc(&d_gu_ref, n_routes * d * 4));
        CHECK_HIP(hipMalloc(&d_dn_ref, n_routes * d * 4));
        CHECK_HIP(hipMalloc(&d_mout_grp, m * d * 4));
        CHECK_HIP(hipMalloc(&d_mout_ref, m * d * 4));
        CHECK_HIP(hipMemcpy(d_rids, rids_shuf.data(), n_routes * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_rw, rw.data(), n_routes * 4, hipMemcpyHostToDevice));

        CHECK_HIP(hipError_t(tki_moe_group_tokens(d_rids, d_rw, d_off, d_idx, d_ew, m, top_k, n_exp, nullptr)));
        CHECK_HIP(hipError_t(tki_fv51_moe_gu_grouped(d_gup, d_gual, d_meta, d_off, d_idx, dx2, d_cb, d_gu_grp, n_exp, nullptr)));
        CHECK_HIP(hipError_t(tki_fv51_moe_gu_wmma(d_gup, d_gual, d_meta, d_off, d_idx, dx2, d_cb, d_gu_ref, n_exp, nullptr)));
        CHECK_HIP(hipMemset(d_mout_grp, 0, m * d * 4));
        CHECK_HIP(hipMemset(d_mout_ref, 0, m * d * 4));
        CHECK_HIP(hipError_t(tki_fv51_moe_dn_grouped(d_dnp, d_dnal, d_meta, d_off, d_idx, d_ew, d_dnr, d_cb, d_mout_grp, n_exp, nullptr)));
        CHECK_HIP(hipError_t(tki_fv51_moe_dn_wmma(d_dnp, d_dnal, d_meta, d_off, d_idx, d_ew, d_dnr, d_cb, d_mout_ref, n_exp, nullptr)));
        CHECK_HIP(hipDeviceSynchronize());

        std::vector<float> h1(n_routes * d), h2(n_routes * d);
        CHECK_HIP(hipMemcpy(h1.data(), d_gu_grp, h1.size() * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(h2.data(), d_gu_ref, h2.size() * 4, hipMemcpyDeviceToHost));
        float dgu = max_abs_diff(h1, h2);
        std::vector<float> m1(m * d), m2(m * d);
        CHECK_HIP(hipMemcpy(m1.data(), d_mout_grp, m1.size() * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(m2.data(), d_mout_ref, m2.size() * 4, hipMemcpyDeviceToHost));
        float ddn = max_abs_diff(m1, m2);
        std::printf("fv51_moe_grouped(skew16): gu_diff=%.3e  dn_diff=%.3e\n", dgu, ddn);
        if (dgu > 1e-3f || ddn > 1e-3f) std::exit(36);

        CHECK_HIP(hipFree(d_rids)); CHECK_HIP(hipFree(d_rw));
        CHECK_HIP(hipFree(d_off)); CHECK_HIP(hipFree(d_idx)); CHECK_HIP(hipFree(d_ew));
        CHECK_HIP(hipFree(d_gu_grp)); CHECK_HIP(hipFree(d_gu_ref)); CHECK_HIP(hipFree(d_dn_ref));
        CHECK_HIP(hipFree(d_mout_grp)); CHECK_HIP(hipFree(d_mout_ref));
    }

    if (std::getenv("TALUS_BENCH_FV51") != nullptr) {
        std::printf("\n=== FV51 GPU-event microbenchmark (48-visit equivalent ms) ===\n");
        std::printf("  m | qkv_nf4 |  o_proj | moe_gu  | moe_dn  | sum_48v\n");
        hipEvent_t e0, e1;
        CHECK_HIP(hipEventCreate(&e0));
        CHECK_HIP(hipEventCreate(&e1));
        int32_t *d_rids, *d_off, *d_idx;
        float *d_rw, *d_ew, *d_gu_o, *d_dn_o, *d_mout;
        CHECK_HIP(hipMalloc(&d_rids, max_m * 8 * 4));
        CHECK_HIP(hipMalloc(&d_rw, max_m * 8 * 4));
        CHECK_HIP(hipMalloc(&d_off, (n_exp + 1) * 4));
        CHECK_HIP(hipMalloc(&d_idx, max_m * 8 * 4));
        CHECK_HIP(hipMalloc(&d_ew, max_m * 8 * 4));
        CHECK_HIP(hipMalloc(&d_gu_o, max_m * 8 * d * 4));
        CHECK_HIP(hipMalloc(&d_dn_o, max_m * 8 * d * 4));
        CHECK_HIP(hipMalloc(&d_mout, max_m * d * 4));

        const int iters = 20;
        auto time48 = [&](auto fn) -> float {
            for (int i = 0; i < 4; ++i) fn();
            CHECK_HIP(hipDeviceSynchronize());
            CHECK_HIP(hipEventRecord(e0, nullptr));
            for (int i = 0; i < iters; ++i) fn();
            CHECK_HIP(hipEventRecord(e1, nullptr));
            CHECK_HIP(hipEventSynchronize(e1));
            float ms = 0.0f;
            CHECK_HIP(hipEventElapsedTime(&ms, e0, e1));
            return (ms / float(iters)) * 48.0f;
        };

        for (int m : {1, 2, 4, 6, 8, 12, 16, 32}) {
            // Realistic Zipf-like routing (~42 unique experts at m=8, ~66 at m=16, ~89 at m=32)
            std::vector<int32_t> rids(m * 8);
            std::vector<float> rw(m * 8, 0.125f);
            uint32_t rng = 0x9E3779B9u ^ uint32_t(m * 131);
            for (int t = 0; t < m; ++t) {
                bool used[128] = {};
                for (int k = 0; k < 8; ++k) {
                    int e = 0;
                    do {
                        rng = rng * 1664525u + 1013904223u;
                        float u = float((rng >> 8) & 0xFFFFu) / 65536.0f;
                        // Mild power-law skew matching real Neutrino-2 routing
                        e = std::min(127, int(128.0f * std::pow(u, 1.35f)));
                    } while (used[e]);
                    used[e] = true;
                    rids[t * 8 + k] = e;
                }
            }
            CHECK_HIP(hipMemcpy(d_rids, rids.data(), m * 8 * 4, hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(d_rw, rw.data(), m * 8 * 4, hipMemcpyHostToDevice));
            CHECK_HIP(hipError_t(tki_moe_group_tokens(d_rids, d_rw, d_off, d_idx, d_ew, m, 8, n_exp, nullptr)));
            CHECK_HIP(hipDeviceSynchronize());

            float t_qkv = time48([&]() {
                (void)tki_fv51_attn_qkv_nf4(dqp, dqsc, dogp, dogsc, drp, drsc, dkp, dksc, dvp, dvsc,
                                            dqea, static_cast<const float*>(det), dx2,
                                            dq, dog, dr, dk, dv, m, 3, 0, 0, nullptr);
            });
            float t_o = time48([&]() {
                (void)tki_fv51_nf4_g128(dop, dosc, dx3, do_out, doea, static_cast<const float*>(det),
                                        nullptr, 0, m, q_dim, d, d, nullptr);
            });
            float t_gu = time48([&]() {
                if (m == 1) {
                    (void)tki_fv51_moe_gu(d_gup, d_gual, d_meta, d_rids, dx2, d_cb, d_gu_o, 1, 8, nullptr);
                } else {
                    (void)tki_fv51_moe_gu_grouped(d_gup, d_gual, d_meta, d_off, d_idx, dx2, d_cb, d_gu_o, n_exp, nullptr);
                }
            });
            float t_dn = time48([&]() {
                if (m == 1) {
                    (void)tki_fv51_moe_dn(d_dnp, d_dnal, d_meta, d_rids, d_dnr, d_cb, d_dn_o, 8, nullptr);
                } else {
                    (void)hipMemsetAsync(d_mout, 0, m * d * 4, nullptr);
                    (void)tki_fv51_moe_dn_grouped(d_dnp, d_dnal, d_meta, d_off, d_idx, d_ew, d_dnr, d_cb, d_mout, n_exp, nullptr);
                }
            });
            std::printf(" %2d | %6.2fms | %6.2fms | %6.2fms | %6.2fms | %6.2fms\n",
                        m, t_qkv, t_o, t_gu, t_dn, t_qkv + t_o + t_gu + t_dn);
        }
        CHECK_HIP(hipEventDestroy(e0)); CHECK_HIP(hipEventDestroy(e1));
        CHECK_HIP(hipFree(d_rids)); CHECK_HIP(hipFree(d_rw));
        CHECK_HIP(hipFree(d_off)); CHECK_HIP(hipFree(d_idx)); CHECK_HIP(hipFree(d_ew));
        CHECK_HIP(hipFree(d_gu_o)); CHECK_HIP(hipFree(d_dn_o)); CHECK_HIP(hipFree(d_mout));
    }

    CHECK_HIP(hipFree(dqp)); CHECK_HIP(hipFree(dqsc)); CHECK_HIP(hipFree(dogp)); CHECK_HIP(hipFree(dogsc));
    CHECK_HIP(hipFree(drp)); CHECK_HIP(hipFree(drsc)); CHECK_HIP(hipFree(dkp)); CHECK_HIP(hipFree(dksc));
    CHECK_HIP(hipFree(dvp)); CHECK_HIP(hipFree(dvsc)); CHECK_HIP(hipFree(dop)); CHECK_HIP(hipFree(dosc));
    CHECK_HIP(hipFree(dqea)); CHECK_HIP(hipFree(doea)); CHECK_HIP(hipFree(dx2)); CHECK_HIP(hipFree(dx3)); CHECK_HIP(hipFree(det));
    CHECK_HIP(hipFree(dq)); CHECK_HIP(hipFree(dq_ref)); CHECK_HIP(hipFree(dog)); CHECK_HIP(hipFree(dog_ref));
    CHECK_HIP(hipFree(dr)); CHECK_HIP(hipFree(dr_ref)); CHECK_HIP(hipFree(dk)); CHECK_HIP(hipFree(dk_ref));
    CHECK_HIP(hipFree(dv)); CHECK_HIP(hipFree(dv_ref)); CHECK_HIP(hipFree(do_out)); CHECK_HIP(hipFree(do_ref));
    CHECK_HIP(hipFree(d_gup)); CHECK_HIP(hipFree(d_dnp)); CHECK_HIP(hipFree(d_gual)); CHECK_HIP(hipFree(d_dnal));
    CHECK_HIP(hipFree(d_meta)); CHECK_HIP(hipFree(d_cb)); CHECK_HIP(hipFree(d_dnr));
}

static void test_v11_aux_and_sparse() {
    auto alloc_cp = [](const auto& v) {
        void* p = nullptr;
        CHECK_HIP(hipMalloc(&p, v.size() * sizeof(v[0])));
        CHECK_HIP(hipMemcpy(p, v.data(), v.size() * sizeof(v[0]), hipMemcpyHostToDevice));
        return p;
    };
    auto to_bf16_vec = [](const std::vector<float>& f) {
        std::vector<uint16_t> out(f.size());
        for (size_t i = 0; i < f.size(); ++i) {
            uint32_t u;
            std::memcpy(&u, &f[i], 4);
            out[i] = static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
        }
        return out;
    };
    auto bf16_to_f = [](uint16_t b) {
        uint32_t u = static_cast<uint32_t>(b) << 16;
        float f;
        std::memcpy(&f, &u, 4);
        return f;
    };
    auto to_half_vec = [](const std::vector<float>& f) {
        std::vector<__half> out(f.size());
        for (size_t i = 0; i < f.size(); ++i) out[i] = __float2half(f[i]);
        return out;
    };

    // 1. Loop controller BF16 rank=64 coalesced + 8-row-tiled parity (M = 1, 2, 7, 8, 12, 17)
    {
        const int D = 2304, rank = 64, max_m = 17;
        const float eps = 1e-6f;
        auto cur0 = make_vec(max_m * D, 1101, 0.4f);
        auto cur1 = make_vec(max_m * D, 1102, 0.4f);
        auto cur2 = make_vec(max_m * D, 1103, 0.4f);
        auto msg = make_vec(max_m * 4 * D, 1104, 0.4f);
        std::vector<std::vector<uint16_t>> wd(3), wg(3), wf(3);
        for (int ch = 0; ch < 3; ++ch) {
            wd[ch] = to_bf16_vec(make_vec(rank * 2 * D, 1110 + ch * 3, 0.05f));
            wg[ch] = to_bf16_vec(make_vec(D * rank, 1111 + ch * 3, 0.15f));
            wf[ch] = to_bf16_vec(make_vec(D * rank, 1112 + ch * 3, 0.15f));
        }
        float *dc0 = static_cast<float*>(alloc_cp(cur0));
        float *dc1 = static_cast<float*>(alloc_cp(cur1));
        float *dc2 = static_cast<float*>(alloc_cp(cur2));
        float *dmsg = static_cast<float*>(alloc_cp(msg));
        void *dwd[3], *dwg[3], *dwf[3];
        for (int ch = 0; ch < 3; ++ch) {
            dwd[ch] = alloc_cp(wd[ch]);
            dwg[ch] = alloc_cp(wg[ch]);
            dwf[ch] = alloc_cp(wf[ch]);
        }
        float *dinv, *dgate, *do0, *do1, *do2;
        CHECK_HIP(hipMalloc(&dinv, 6 * max_m * 4));
        CHECK_HIP(hipMalloc(&dgate, 3 * max_m * rank * 4));
        CHECK_HIP(hipMalloc(&do0, max_m * D * 4));
        CHECK_HIP(hipMalloc(&do1, max_m * D * 4));
        CHECK_HIP(hipMalloc(&do2, max_m * D * 4));

        // CPU reference for all max_m rows
        std::vector<std::vector<float>> ref(3, std::vector<float>(max_m * D));
        const std::vector<float>* curs[3] = {&cur0, &cur1, &cur2};
        for (int ch = 0; ch < 3; ++ch) {
            for (int m = 0; m < max_m; ++m) {
                double ssc = 0.0, ssm = 0.0;
                for (int i = 0; i < D; ++i) {
                    float c = (*curs[ch])[m * D + i];
                    float mv = msg[(m * 4 + ch) * D + i];
                    ssc += double(c) * c;
                    ssm += double(mv) * mv;
                }
                float inv_c = 1.0f / std::sqrt(float(ssc / D) + eps);
                float inv_m = 1.0f / std::sqrt(float(ssm / D) + eps);
                std::vector<float> gvec(rank, 0.0f);
                for (int r = 0; r < rank; ++r) {
                    double dc = 0.0, dm = 0.0;
                    for (int i = 0; i < D; ++i) {
                        dc += double(bf16_to_f(wd[ch][r * 2 * D + i])) * (*curs[ch])[m * D + i];
                        dm += double(bf16_to_f(wd[ch][r * 2 * D + D + i])) * msg[(m * 4 + ch) * D + i];
                    }
                    gvec[r] = float(dc * inv_c + dm * inv_m);
                }
                for (int i = 0; i < D; ++i) {
                    double ga = 0.0, fa = 0.0;
                    for (int r = 0; r < rank; ++r) {
                        ga += double(bf16_to_f(wg[ch][i * rank + r])) * gvec[r];
                        fa += double(bf16_to_f(wf[ch][i * rank + r])) * gvec[r];
                    }
                    float c = (*curs[ch])[m * D + i];
                    float mv = msg[(m * 4 + ch) * D + i];
                    ref[ch][m * D + i] = (1.0f - std::tanh(float(fa))) * c + std::tanh(float(ga)) * mv;
                }
            }
        }

        float worst1 = 0.0f, worst3 = 0.0f;
        for (int m : {1, 2, 7, 8, 12, 17}) {
            CHECK_HIP(hipError_t(tki_loop_ctrl_step(
                dc0, dmsg, 4, 0, dwd[0], dwg[0], dwf[0], 1, dinv, dgate, do0, m, D, rank, eps, nullptr)));
            CHECK_HIP(hipDeviceSynchronize());
            std::vector<float> got0(m * D);
            CHECK_HIP(hipMemcpy(got0.data(), do0, m * D * 4, hipMemcpyDeviceToHost));
            for (int i = 0; i < m * D; ++i) worst1 = std::max(worst1, std::fabs(got0[i] - ref[0][i]));

            tki_fptr3_t cp = {{dc0, dc1, dc2}};
            tki_ptr3_t wp_d = {{dwd[0], dwd[1], dwd[2]}};
            tki_ptr3_t wp_g = {{dwg[0], dwg[1], dwg[2]}};
            tki_ptr3_t wp_f = {{dwf[0], dwf[1], dwf[2]}};
            tki_mut_fptr3_t op = {{do0, do1, do2}};
            CHECK_HIP(hipError_t(tki_loop_ctrl_step3(
                cp, dmsg, wp_d, wp_g, wp_f, 1, dinv, dgate, op, m, D, rank, eps, nullptr)));
            CHECK_HIP(hipDeviceSynchronize());
            float* dos[3] = {do0, do1, do2};
            for (int ch = 0; ch < 3; ++ch) {
                CHECK_HIP(hipMemcpy(got0.data(), dos[ch], m * D * 4, hipMemcpyDeviceToHost));
                for (int i = 0; i < m * D; ++i) worst3 = std::max(worst3, std::fabs(got0[i] - ref[ch][i]));
            }
        }
        std::printf("loop_ctrl_bf16_r64(1..17): step1=%.3e  step3=%.3e\n", worst1, worst3);
        if (worst1 > 5e-4f || worst3 > 5e-4f) std::exit(37);

        CHECK_HIP(hipFree(dc0)); CHECK_HIP(hipFree(dc1)); CHECK_HIP(hipFree(dc2)); CHECK_HIP(hipFree(dmsg));
        for (int ch = 0; ch < 3; ++ch) {
            CHECK_HIP(hipFree(dwd[ch])); CHECK_HIP(hipFree(dwg[ch])); CHECK_HIP(hipFree(dwf[ch]));
        }
        CHECK_HIP(hipFree(dinv)); CHECK_HIP(hipFree(dgate));
        CHECK_HIP(hipFree(do0)); CHECK_HIP(hipFree(do1)); CHECK_HIP(hipFree(do2));
    }

    // 2. Wave32-parallel k_route_sigmoid_bias_topk with exact tie-breaking
    {
        const int T = 8, n_exp = 128, top_k = 8;
        auto logits = make_vec(T * n_exp, 1130, 2.0f);
        auto bias = make_vec(n_exp, 1131, 0.25f);
        // Inject exact score ties in row 0 to verify smaller-index tie-breaking!
        logits[3] = logits[35] = logits[67] = logits[99] = 4.0f;
        bias[3] = bias[35] = bias[67] = bias[99] = 0.5f;
        float *dl = static_cast<float*>(alloc_cp(logits));
        float *db = static_cast<float*>(alloc_cp(bias));
        int32_t *dids; float *dw;
        CHECK_HIP(hipMalloc(&dids, T * top_k * 4));
        CHECK_HIP(hipMalloc(&dw, T * top_k * 4));
        CHECK_HIP(hipError_t(tki_route_sigmoid_bias_topk(dl, db, dids, dw, T, n_exp, top_k, 1.5f, nullptr)));
        CHECK_HIP(hipDeviceSynchronize());
        std::vector<int32_t> gids(T * top_k);
        std::vector<float> gw(T * top_k);
        CHECK_HIP(hipMemcpy(gids.data(), dids, T * top_k * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(gw.data(), dw, T * top_k * 4, hipMemcpyDeviceToHost));
        float wdiff = 0.0f;
        for (int t = 0; t < T; ++t) {
            std::vector<float> ps(n_exp), sc(n_exp);
            for (int e = 0; e < n_exp; ++e) {
                ps[e] = 1.0f / (1.0f + std::exp(-logits[t * n_exp + e]));
                sc[e] = ps[e] + bias[e];
            }
            std::vector<int32_t> rids(top_k);
            std::vector<float> rps(top_k);
            float wsum = 0.0f;
            for (int k = 0; k < top_k; ++k) {
                int be = -1; float bs = -1e38f;
                for (int e = 0; e < n_exp; ++e) {
                    if (sc[e] > bs) { bs = sc[e]; be = e; }
                }
                rids[k] = be; rps[k] = ps[be]; wsum += ps[be]; sc[be] = -1e38f;
            }
            for (int k = 0; k < top_k; ++k) {
                if (gids[t * top_k + k] != rids[k]) {
                    std::fprintf(stderr, "route_topk tie/id mismatch t=%d k=%d got=%d ref=%d\n",
                                 t, k, gids[t * top_k + k], rids[k]);
                    std::exit(38);
                }
                wdiff = std::max(wdiff, std::fabs(gw[t * top_k + k] - rps[k] * (1.5f / (wsum + 1e-20f))));
            }
        }
        std::printf("route_topk_wave32(128e):   id_exact=1  w_diff=%.3e\n", wdiff);
        if (wdiff > 1e-5f) std::exit(38);
        CHECK_HIP(hipFree(dl)); CHECK_HIP(hipFree(db)); CHECK_HIP(hipFree(dids)); CHECK_HIP(hipFree(dw));
    }

    // 3. 8-row-batched R51+router, R51+QKV+eora+sink, R51_3072+eora parity vs 1-row ground truth
    {
        const int max_m = 20;
        auto x0 = make_vec(max_m * 2304, 1140, 0.5f);
        auto x1 = make_vec(max_m * 2304, 1141, 0.5f);
        auto x2 = make_vec(max_m * 2304, 1142, 0.5f);
        auto x3 = make_vec(max_m * 3072, 1143, 0.5f);
        auto sg2 = make_vec(2304, 1144, 1.0f);
        auto q9 = make_vec(81, 1145, 0.3f);
        auto sg3 = make_vec(3072, 1146, 1.0f);
        auto q3 = make_vec(9, 1147, 0.3f);
        auto rw = to_half_vec(make_vec(128 * 2304, 1148, 0.1f));
        auto eb2 = to_half_vec(make_vec(32 * 2304, 1149, 0.1f));
        auto eb3 = to_half_vec(make_vec(32 * 3072, 1150, 0.1f));
        auto skw = to_bf16_vec(make_vec(24 * 2304, 1151, 0.1f));

        float *dx0 = static_cast<float*>(alloc_cp(x0));
        float *dx1 = static_cast<float*>(alloc_cp(x1));
        float *dx2 = static_cast<float*>(alloc_cp(x2));
        float *dx3 = static_cast<float*>(alloc_cp(x3));
        float *dsg2 = static_cast<float*>(alloc_cp(sg2));
        float *dq9 = static_cast<float*>(alloc_cp(q9));
        float *dsg3 = static_cast<float*>(alloc_cp(sg3));
        float *dq3 = static_cast<float*>(alloc_cp(q3));
        void *drw = alloc_cp(rw), *deb2 = alloc_cp(eb2), *deb3 = alloc_cp(eb3);
        uint16_t *dskw = static_cast<uint16_t*>(alloc_cp(skw));

        void *dxr_ref, *dxr_bat;
        float *drl_ref, *drl_bat, *det_ref, *det_bat, *dsk_ref, *dsk_bat;
        CHECK_HIP(hipMalloc(&dxr_ref, 3 * max_m * 3072 * 2));
        CHECK_HIP(hipMalloc(&dxr_bat, 3 * max_m * 3072 * 2));
        CHECK_HIP(hipMalloc(&drl_ref, max_m * 128 * 4));
        CHECK_HIP(hipMalloc(&drl_bat, max_m * 128 * 4));
        CHECK_HIP(hipMalloc(&det_ref, max_m * 32 * 4));
        CHECK_HIP(hipMalloc(&det_bat, max_m * 32 * 4));
        CHECK_HIP(hipMalloc(&dsk_ref, max_m * 24 * 4));
        CHECK_HIP(hipMalloc(&dsk_bat, max_m * 24 * 4));

        // 1-row ground truth for all max_m rows
        for (int r = 0; r < max_m; ++r) {
            CHECK_HIP(hipError_t(tki_fv51_moe_r51_router(
                dx0 + r * 2304, dsg2, dq9, static_cast<__half*>(dxr_ref) + r * 2304,
                drw, drl_ref + r * 128, 1, nullptr)));
        }
        CHECK_HIP(hipDeviceSynchronize());
        std::vector<float> rl_ref(max_m * 128), rl_bat(max_m * 128);
        std::vector<__half> xr_ref(max_m * 2304), xr_bat(max_m * 2304);
        CHECK_HIP(hipMemcpy(rl_ref.data(), drl_ref, rl_ref.size() * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(xr_ref.data(), dxr_ref, xr_ref.size() * 2, hipMemcpyDeviceToHost));

        float d_router = 0.0f, d_qkv = 0.0f, d_3072 = 0.0f;
        for (int m : {2, 7, 8, 12, 13}) {
            CHECK_HIP(hipError_t(tki_fv51_moe_r51_router(dx0, dsg2, dq9, dxr_bat, drw, drl_bat, m, nullptr)));
            CHECK_HIP(hipDeviceSynchronize());
            CHECK_HIP(hipMemcpy(rl_bat.data(), drl_bat, m * 128 * 4, hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(xr_bat.data(), dxr_bat, m * 2304 * 2, hipMemcpyDeviceToHost));
            for (int i = 0; i < m * 128; ++i) d_router = std::max(d_router, std::fabs(rl_bat[i] - rl_ref[i]));
            for (int i = 0; i < m * 2304; ++i)
                d_router = std::max(d_router, std::fabs(__half2float(xr_bat[i]) - __half2float(xr_ref[i])));
        }

        // QKV R51 + eora_b + sink_proj
        std::vector<float> et_ref(max_m * 32), et_bat(max_m * 32), sk_ref(max_m * 24), sk_bat(max_m * 24);
        for (int r = 0; r < max_m; ++r) {
            CHECK_HIP(hipError_t(tki_fv51_r51_qkv_2304(
                dx0 + r * 2304, dx1 + r * 2304, dx2 + r * 2304, dsg2, dq9, dxr_ref,
                deb2, det_ref + r * 32, dskw, dsk_ref + r * 24, 1, 3, nullptr)));
        }
        CHECK_HIP(hipDeviceSynchronize());
        CHECK_HIP(hipMemcpy(et_ref.data(), det_ref, et_ref.size() * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(sk_ref.data(), dsk_ref, sk_ref.size() * 4, hipMemcpyDeviceToHost));
        for (int m : {2, 7, 8, 12, 13}) {
            CHECK_HIP(hipError_t(tki_fv51_r51_qkv_2304(
                dx0, dx1, dx2, dsg2, dq9, dxr_bat, deb2, det_bat, dskw, dsk_bat, m, 3, nullptr)));
            CHECK_HIP(hipDeviceSynchronize());
            CHECK_HIP(hipMemcpy(et_bat.data(), det_bat, m * 32 * 4, hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(sk_bat.data(), dsk_bat, m * 24 * 4, hipMemcpyDeviceToHost));
            for (int i = 0; i < m * 32; ++i) d_qkv = std::max(d_qkv, std::fabs(et_bat[i] - et_ref[i]));
            for (int i = 0; i < m * 24; ++i) d_qkv = std::max(d_qkv, std::fabs(sk_bat[i] - sk_ref[i]));
        }

        // R51-3072 + eora_b
        for (int r = 0; r < max_m; ++r) {
            CHECK_HIP(hipError_t(tki_fv51_r51_3072(
                dx3 + r * 3072, dsg3, dq3, dxr_ref, deb3, det_ref + r * 32, 1, nullptr)));
        }
        CHECK_HIP(hipDeviceSynchronize());
        CHECK_HIP(hipMemcpy(et_ref.data(), det_ref, et_ref.size() * 4, hipMemcpyDeviceToHost));
        for (int m : {2, 7, 8, 12, 17, 20}) {
            CHECK_HIP(hipError_t(tki_fv51_r51_3072(dx3, dsg3, dq3, dxr_bat, deb3, det_bat, m, nullptr)));
            CHECK_HIP(hipDeviceSynchronize());
            CHECK_HIP(hipMemcpy(et_bat.data(), det_bat, m * 32 * 4, hipMemcpyDeviceToHost));
            for (int i = 0; i < m * 32; ++i) d_3072 = std::max(d_3072, std::fabs(et_bat[i] - et_ref[i]));
        }
        std::printf("fv51_r51_8r(2..20):        router=%.3e  qkv=%.3e  r3072=%.3e\n", d_router, d_qkv, d_3072);
        if (d_router > 1e-4f || d_qkv > 1e-4f || d_3072 > 1e-4f) std::exit(39);

        CHECK_HIP(hipFree(dx0)); CHECK_HIP(hipFree(dx1)); CHECK_HIP(hipFree(dx2)); CHECK_HIP(hipFree(dx3));
        CHECK_HIP(hipFree(dsg2)); CHECK_HIP(hipFree(dq9)); CHECK_HIP(hipFree(dsg3)); CHECK_HIP(hipFree(dq3));
        CHECK_HIP(hipFree(drw)); CHECK_HIP(hipFree(deb2)); CHECK_HIP(hipFree(deb3)); CHECK_HIP(hipFree(dskw));
        CHECK_HIP(hipFree(dxr_ref)); CHECK_HIP(hipFree(dxr_bat));
        CHECK_HIP(hipFree(drl_ref)); CHECK_HIP(hipFree(drl_bat));
        CHECK_HIP(hipFree(det_ref)); CHECK_HIP(hipFree(det_bat));
        CHECK_HIP(hipFree(dsk_ref)); CHECK_HIP(hipFree(dsk_bat));
    }

    // 4. GPU k_feag_shortlist_sparse (sharp count <= 128 + flat overflow count == -1)
    {
        const int n_vocab = 32826;
        std::vector<int32_t> vids(n_vocab);
        for (int i = 0; i < n_vocab; ++i) vids[i] = i * 3 + 7;
        std::vector<float> sharp(n_vocab, -15.0f);
        sharp[1234] = 10.0f;
        sharp[5678] = 9.0f;
        sharp[9999] = 7.5f;
        sharp[20001] = 5.0f;
        std::vector<float> flat(n_vocab, 0.0f);
        for (int i = 0; i < 300; ++i) flat[i * 17] = 5.0f - 0.005f * i;

        int32_t *dvids = static_cast<int32_t*>(alloc_cp(vids));
        float *dsharp = static_cast<float*>(alloc_cp(sharp));
        float *dflat = static_cast<float*>(alloc_cp(flat));
        tki_feag_sparse_out_t *dout;
        CHECK_HIP(hipMalloc(&dout, sizeof(tki_feag_sparse_out_t)));

        CHECK_HIP(hipError_t(tki_feag_shortlist_sparse(dsharp, dvids, n_vocab, 0.0f, 1.0f, -8.0f, dout, nullptr)));
        CHECK_HIP(hipDeviceSynchronize());
        tki_feag_sparse_out_t hsharp{};
        CHECK_HIP(hipMemcpy(&hsharp, dout, sizeof(hsharp), hipMemcpyDeviceToHost));
        double sum_ref = 0.0;
        for (float v : sharp) if (v - 10.0f > -20.0f) sum_ref += std::exp(double(v - 10.0f));
        float max_p_ref = float(1.0 / sum_ref);
        if (hsharp.count != 4 || std::fabs(hsharp.max_p - max_p_ref) > 1e-5f || hsharp.ids[0] != vids[1234]) {
            std::fprintf(stderr, "feag_shortlist_sparse sharp FAIL: cnt=%d max_p=%.6f ref=%.6f id0=%d\n",
                         hsharp.count, hsharp.max_p, max_p_ref, hsharp.ids[0]);
            std::exit(40);
        }

        CHECK_HIP(hipError_t(tki_feag_shortlist_sparse(dflat, dvids, n_vocab, 0.0f, 1.0f, -8.0f, dout, nullptr)));
        CHECK_HIP(hipDeviceSynchronize());
        tki_feag_sparse_out_t hflat{};
        CHECK_HIP(hipMemcpy(&hflat, dout, sizeof(hflat), hipMemcpyDeviceToHost));
        if (hflat.count != -1 || hflat.max_p <= 0.0f || hflat.max_p > 0.05f) {
            std::fprintf(stderr, "feag_shortlist_sparse flat FAIL: cnt=%d max_p=%.6f\n", hflat.count, hflat.max_p);
            std::exit(40);
        }
        std::printf("feag_shortlist_sparse:     sharp_cnt=%d max_p_diff=%.3e flat_overflow=%d\n",
                    hsharp.count, std::fabs(hsharp.max_p - max_p_ref), hflat.count);
        CHECK_HIP(hipFree(dvids)); CHECK_HIP(hipFree(dsharp)); CHECK_HIP(hipFree(dflat)); CHECK_HIP(hipFree(dout));
    }

    // 5. Fused WMMA NF5-g64 Attention K/V parity (m = 1, 4, 8, 9, 12, 16, 25, 32)
    {
        const int max_m = 32, d = 2304, kv_dim = 1024, groups = d / 64;
        std::vector<uint8_t> kpay((kv_dim / 32) * groups * 1280), vpay((kv_dim / 32) * groups * 1280);
        uint32_t st = 0x9E3779B9u;
        for (size_t i = 0; i < kpay.size(); ++i) { st = st * 1664525u + 1013904223u; kpay[i] = static_cast<uint8_t>(st >> 24); }
        for (size_t i = 0; i < vpay.size(); ++i) { st = st * 1664525u + 1013904223u; vpay[i] = static_cast<uint8_t>(st >> 24); }
        auto ksc = to_half_vec(make_vec((kv_dim / 32) * groups * 32, 1180, 0.2f));
        auto vsc = to_half_vec(make_vec((kv_dim / 32) * groups * 32, 1181, 0.2f));
        auto x3 = to_half_vec(make_vec(3 * max_m * d, 1182, 0.35f));

        void *dkp = alloc_cp(kpay), *dvp = alloc_cp(vpay), *dksc = alloc_cp(ksc), *dvsc = alloc_cp(vsc), *dx3 = alloc_cp(x3);
        float *dk, *dv, *dk_ref, *dv_ref;
        CHECK_HIP(hipMalloc(&dk, max_m * kv_dim * 4));
        CHECK_HIP(hipMalloc(&dv, max_m * kv_dim * 4));
        CHECK_HIP(hipMalloc(&dk_ref, max_m * kv_dim * 4));
        CHECK_HIP(hipMalloc(&dv_ref, max_m * kv_dim * 4));

        float worst_kv5 = 0.0f;
        for (int m : {1, 4, 8, 9, 12, 16, 25, 32}) {
            CHECK_HIP(hipError_t(tki_fv51_attn_kv_nf5(dkp, dksc, dvp, dvsc, dx3, dk, dv, m, 1, 1, 1, 2, nullptr)));
            CHECK_HIP(hipError_t(tki_fv51_nf5_g64(
                dkp, dksc, static_cast<const __half*>(dx3) + size_t(m) * d, dk_ref, m, d, kv_dim, kv_dim, nullptr)));
            CHECK_HIP(hipError_t(tki_fv51_nf5_g64(
                dvp, dvsc, static_cast<const __half*>(dx3) + size_t(2 * m) * d, dv_ref, m, d, kv_dim, kv_dim, nullptr)));
            CHECK_HIP(hipDeviceSynchronize());
            std::vector<float> hk(m * kv_dim), hkr(m * kv_dim), hv(m * kv_dim), hvr(m * kv_dim);
            CHECK_HIP(hipMemcpy(hk.data(), dk, m * kv_dim * 4, hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(hkr.data(), dk_ref, m * kv_dim * 4, hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(hv.data(), dv, m * kv_dim * 4, hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(hvr.data(), dv_ref, m * kv_dim * 4, hipMemcpyDeviceToHost));
            for (int i = 0; i < m * kv_dim; ++i) {
                worst_kv5 = std::max(worst_kv5, std::fabs(hk[i] - hkr[i]));
                worst_kv5 = std::max(worst_kv5, std::fabs(hv[i] - hvr[i]));
            }
        }
        std::printf("fv51_attn_kv_nf5_wmma(1..32): max_diff=%.3e\n", worst_kv5);
        if (worst_kv5 > 2e-2f) std::exit(41);
        CHECK_HIP(hipFree(dkp)); CHECK_HIP(hipFree(dvp)); CHECK_HIP(hipFree(dksc)); CHECK_HIP(hipFree(dvsc));
        CHECK_HIP(hipFree(dx3)); CHECK_HIP(hipFree(dk)); CHECK_HIP(hipFree(dv));
        CHECK_HIP(hipFree(dk_ref)); CHECK_HIP(hipFree(dv_ref));
    }
}

static void test_fv51_moe_dp4a() {
    constexpr int n_experts = 16;
    constexpr int top_k = 8;
    constexpr int d = 2304;
    constexpr int inter = 1152;

    // Build exact exp_lut_i8[1024, 4] and matching exp_cb128k[1024, 4] = lut_i8 / 32.0f
    std::vector<int8_t> lut_i8(1024 * 4);
    std::vector<__half> cb128k(1024 * 4);
    uint32_t rng = 0x12345678u;
    for (int i = 0; i < 1024 * 4; ++i) {
        rng = rng * 1664525u + 1013904223u;
        int v = static_cast<int>((rng >> 24) % 251u) - 125; // [-125..125]
        lut_i8[i] = static_cast<int8_t>(v);
        cb128k[i] = __float2half(static_cast<float>(v) * (1.0f / 32.0f));
    }

    // Build payloads across all bitrates r = 4, 5, 6, 7, 8
    std::vector<uint4> meta(n_experts);
    size_t gu_off = 0, dn_off = 0;
    for (int e = 0; e < n_experts; ++e) {
        uint32_t r_gu = 4u + static_cast<uint32_t>(e % 5);
        uint32_t r_dn = 4u + static_cast<uint32_t>((e + 2) % 5);
        meta[e] = make_uint4(r_gu, r_dn, static_cast<uint32_t>(gu_off), static_cast<uint32_t>(dn_off));
        gu_off += size_t(72) * 4u * r_gu * 576u;
        dn_off += size_t(72) * 2u * r_dn * 576u;
    }
    std::vector<uint8_t> gu_pay(gu_off), dn_pay(dn_off);
    for (size_t i = 0; i < gu_pay.size(); ++i) { rng = rng * 1664525u + 1013904223u; gu_pay[i] = uint8_t(rng >> 24); }
    for (size_t i = 0; i < dn_pay.size(); ++i) { rng = rng * 1664525u + 1013904223u; dn_pay[i] = uint8_t(rng >> 24); }
    auto to_half_vec = [](const std::vector<float>& f) {
        std::vector<__half> h(f.size());
        for (size_t i = 0; i < f.size(); ++i) h[i] = __float2half(f[i]);
        return h;
    };
    auto gu_al = to_half_vec(make_vec(n_experts * d, 1301, 0.25f));
    auto dn_al = to_half_vec(make_vec(n_experts * d, 1302, 0.25f));

    auto alloc_cp = [](const auto& v) -> void* {
        void* p = nullptr;
        CHECK_HIP(hipMalloc(&p, v.size() * sizeof(v[0])));
        CHECK_HIP(hipMemcpy(p, v.data(), v.size() * sizeof(v[0]), hipMemcpyHostToDevice));
        return p;
    };
    void *d_gu_pay = alloc_cp(gu_pay), *d_dn_pay = alloc_cp(dn_pay);
    void *d_gu_al = alloc_cp(gu_al), *d_dn_al = alloc_cp(dn_al);
    void *d_meta = alloc_cp(meta), *d_cb = alloc_cp(cb128k), *d_lut = alloc_cp(lut_i8);

    auto cos_rel = [](const std::vector<float>& ref, const std::vector<float>& got) {
        double dot = 0.0, nr = 0.0, ng = 0.0, diff2 = 0.0;
        for (size_t i = 0; i < ref.size(); ++i) {
            double r = ref[i], g = got[i];
            dot += r * g; nr += r * r; ng += g * g; diff2 += (r - g) * (r - g);
        }
        return std::pair<double, double>(dot / (std::sqrt(nr * ng) + 1e-30), std::sqrt(diff2 / (nr + 1e-30)));
    };

    // 1. Exact integer-quantizable x WITH deliberate zeros -> verifies zero carry bug!
    {
        std::vector<__half> x_gu(d), x_dn(top_k * inter);
        for (int i = 0; i < d; ++i) {
            int iv = (i % 5 == 0) ? 0 : (((i * 37 + 13) % 255) - 127);
            x_gu[i] = __float2half(static_cast<float>(iv) / 127.0f);
        }
        for (int i = 0; i < top_k * inter; ++i) {
            int iv = (i % 4 == 0) ? 0 : (((i * 29 + 7) % 255) - 127);
            x_dn[i] = __float2half(static_cast<float>(iv) / 127.0f);
        }
        // Guarantee max abs == 1.0 in every 64-element group so x * 127 is exact integers!
        for (int g = 0; g < d / 64; ++g) x_gu[g * 64 + 1] = __float2half(1.0f);
        for (int g = 0; g < (top_k * inter) / 64; ++g) x_dn[g * 64 + 1] = __float2half(1.0f);

        std::vector<int32_t> rids = {0, 1, 2, 3, 4, 5, 6, 7};
        void *dx_gu = alloc_cp(x_gu), *dx_dn = alloc_cp(x_dn), *drids = alloc_cp(rids);
        uint32_t *dxi8;
        float *dsc, *dref, *dgot;
        CHECK_HIP(hipMalloc(&dxi8, top_k * 576 * 4));
        CHECK_HIP(hipMalloc(&dsc, top_k * 36 * 4));
        CHECK_HIP(hipMalloc(&dref, top_k * d * 4));
        CHECK_HIP(hipMalloc(&dgot, top_k * d * 4));

        for (int per_g64 : {0, 1}) {
            CHECK_HIP(hipError_t(tki_fv51_moe_gu(d_gu_pay, d_gu_al, d_meta, static_cast<int32_t*>(drids), dx_gu, d_cb, dref, 1, top_k, nullptr)));
            CHECK_HIP(hipError_t(tki_fv51_quant_x_i8(dx_gu, dxi8, dsc, 1, 4, per_g64, nullptr)));
            CHECK_HIP(hipError_t(tki_fv51_moe_gu_dp4a(d_gu_pay, d_gu_al, d_meta, static_cast<int32_t*>(drids), dxi8, dsc, d_lut, dgot, 1, top_k, per_g64, nullptr)));
            CHECK_HIP(hipDeviceSynchronize());
            std::vector<float> href(top_k * d), hgot(top_k * d);
            CHECK_HIP(hipMemcpy(href.data(), dref, top_k * d * 4, hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(hgot.data(), dgot, top_k * d * 4, hipMemcpyDeviceToHost));
            float max_d = 0.0f;
            for (size_t i = 0; i < href.size(); ++i) max_d = std::max(max_d, std::fabs(href[i] - hgot[i]));

            CHECK_HIP(hipError_t(tki_fv51_moe_dn(d_dn_pay, d_dn_al, d_meta, static_cast<int32_t*>(drids), dx_dn, d_cb, dref, top_k, nullptr)));
            CHECK_HIP(hipError_t(tki_fv51_quant_x_i8(dx_dn, dxi8, dsc, top_k, 2, per_g64, nullptr)));
            CHECK_HIP(hipError_t(tki_fv51_moe_dn_dp4a(d_dn_pay, d_dn_al, d_meta, static_cast<int32_t*>(drids), dxi8, dsc, d_lut, dgot, top_k, per_g64, nullptr)));
            CHECK_HIP(hipDeviceSynchronize());
            CHECK_HIP(hipMemcpy(href.data(), dref, top_k * d * 4, hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(hgot.data(), dgot, top_k * d * 4, hipMemcpyDeviceToHost));
            float max_dn = 0.0f;
            for (size_t i = 0; i < href.size(); ++i) max_dn = std::max(max_dn, std::fabs(href[i] - hgot[i]));

            std::printf("fv51_moe_dp4a exact-grid (per_g64=%d): gu_max=%.3e dn_max=%.3e\n", per_g64, max_d, max_dn);
            if (max_d > 5e-2f || max_dn > 5e-2f) std::exit(42);
        }
        CHECK_HIP(hipFree(dx_gu)); CHECK_HIP(hipFree(dx_dn)); CHECK_HIP(hipFree(drids));
        CHECK_HIP(hipFree(dxi8)); CHECK_HIP(hipFree(dsc));
        CHECK_HIP(hipFree(dref)); CHECK_HIP(hipFree(dgot));
    }

    // 2. Realistic continuous activations on m=1 and grouped m=12 (r=4..8)
    {
        constexpr int M = 12;
        auto x_gu = to_half_vec(make_vec(M * d, 1310, 0.5f));
        auto x_dn = to_half_vec(make_vec(M * top_k * inter, 1311, 0.5f));
        std::vector<int32_t> offsets(n_experts + 1, 0), tok_idx(M * top_k);
        std::vector<float> wts(M * top_k);
        std::vector<int> per_e[n_experts];
        for (int t = 0; t < M; ++t)
            for (int k = 0; k < top_k; ++k)
                per_e[(t * 3 + k) % n_experts].push_back(t);
        int cur = 0;
        for (int e = 0; e < n_experts; ++e) {
            offsets[e] = cur;
            for (int t : per_e[e]) { tok_idx[cur] = t; wts[cur] = 0.125f; ++cur; }
        }
        offsets[n_experts] = cur;

        void *dx_gu = alloc_cp(x_gu), *dx_dn = alloc_cp(x_dn);
        void *doff = alloc_cp(offsets), *didx = alloc_cp(tok_idx), *dwts = alloc_cp(wts);
        uint32_t *dxi8;
        float *dsc, *dref, *dgot;
        CHECK_HIP(hipMalloc(&dxi8, M * top_k * 576 * 4));
        CHECK_HIP(hipMalloc(&dsc, M * top_k * 36 * 4));
        CHECK_HIP(hipMalloc(&dref, M * top_k * d * 4));
        CHECK_HIP(hipMalloc(&dgot, M * top_k * d * 4));

        for (int per_g64 : {0, 1}) {
            CHECK_HIP(hipError_t(tki_fv51_moe_gu_grouped(d_gu_pay, d_gu_al, d_meta, static_cast<int32_t*>(doff), static_cast<int32_t*>(didx), dx_gu, d_cb, dref, n_experts, nullptr)));
            CHECK_HIP(hipError_t(tki_fv51_quant_x_i8(dx_gu, dxi8, dsc, M, 4, per_g64, nullptr)));
            CHECK_HIP(hipError_t(tki_fv51_moe_gu_grouped_dp4a(d_gu_pay, d_gu_al, d_meta, static_cast<int32_t*>(doff), static_cast<int32_t*>(didx), dxi8, dsc, d_lut, dgot, n_experts, per_g64, nullptr)));
            CHECK_HIP(hipDeviceSynchronize());
            std::vector<float> href(M * top_k * d), hgot(M * top_k * d);
            CHECK_HIP(hipMemcpy(href.data(), dref, M * top_k * d * 4, hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(hgot.data(), dgot, M * top_k * d * 4, hipMemcpyDeviceToHost));
            auto [c_gu, r_gu] = cos_rel(href, hgot);

            CHECK_HIP(hipMemset(dref, 0, M * d * 4));
            CHECK_HIP(hipMemset(dgot, 0, M * d * 4));
            CHECK_HIP(hipError_t(tki_fv51_moe_dn_grouped(d_dn_pay, d_dn_al, d_meta, static_cast<int32_t*>(doff), static_cast<int32_t*>(didx), static_cast<float*>(dwts), dx_dn, d_cb, dref, n_experts, nullptr)));
            CHECK_HIP(hipError_t(tki_fv51_quant_x_i8(dx_dn, dxi8, dsc, M * top_k, 2, per_g64, nullptr)));
            CHECK_HIP(hipError_t(tki_fv51_moe_dn_grouped_dp4a(d_dn_pay, d_dn_al, d_meta, static_cast<int32_t*>(doff), static_cast<int32_t*>(didx), static_cast<float*>(dwts), dxi8, dsc, d_lut, dgot, n_experts, per_g64, nullptr)));
            CHECK_HIP(hipDeviceSynchronize());
            std::vector<float> href2(M * d), hgot2(M * d);
            CHECK_HIP(hipMemcpy(href2.data(), dref, M * d * 4, hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(hgot2.data(), dgot, M * d * 4, hipMemcpyDeviceToHost));
            auto [c_dn, r_dn] = cos_rel(href2, hgot2);

            std::printf("fv51_moe_grouped_dp4a(M=%d, g64=%d): gu cos=%.6f rel=%.4f | dn cos=%.6f rel=%.4f\n",
                        M, per_g64, c_gu, r_gu, c_dn, r_dn);
            if (c_gu < 0.9999 || c_dn < 0.9999) std::exit(43);
        }

        // Microbenchmark when TALUS_BENCH_FV51 is set
        if (std::getenv("TALUS_BENCH_FV51")) {
            std::vector<int32_t> rids = {0, 1, 2, 3, 4, 5, 6, 7};
            void* drids = alloc_cp(rids);
            hipEvent_t e0, e1;
            CHECK_HIP(hipEventCreate(&e0)); CHECK_HIP(hipEventCreate(&e1));
            auto bench = [&](auto fn, int iters = 100) {
                for (int i = 0; i < 10; ++i) fn();
                CHECK_HIP(hipDeviceSynchronize());
                CHECK_HIP(hipEventRecord(e0, nullptr));
                for (int i = 0; i < iters; ++i) fn();
                CHECK_HIP(hipEventRecord(e1, nullptr));
                CHECK_HIP(hipEventSynchronize(e1));
                float ms = 0.0f;
                CHECK_HIP(hipEventElapsedTime(&ms, e0, e1));
                return (ms * 1000.0f) / iters;
            };
            float us_gu_fp16 = bench([&]{ tki_fv51_moe_gu(d_gu_pay, d_gu_al, d_meta, static_cast<int32_t*>(drids), dx_gu, d_cb, dref, 1, top_k, nullptr); });
            float us_dn_fp16 = bench([&]{ tki_fv51_moe_dn(d_dn_pay, d_dn_al, d_meta, static_cast<int32_t*>(drids), dx_dn, d_cb, dref, top_k, nullptr); });
            float us_gu_g576 = bench([&]{
                tki_fv51_quant_x_i8(dx_gu, dxi8, dsc, 1, 4, 0, nullptr);
                tki_fv51_moe_gu_dp4a(d_gu_pay, d_gu_al, d_meta, static_cast<int32_t*>(drids), dxi8, dsc, d_lut, dgot, 1, top_k, 0, nullptr);
            });
            float us_dn_g576 = bench([&]{
                tki_fv51_quant_x_i8(dx_dn, dxi8, dsc, top_k, 2, 0, nullptr);
                tki_fv51_moe_dn_dp4a(d_dn_pay, d_dn_al, d_meta, static_cast<int32_t*>(drids), dxi8, dsc, d_lut, dgot, top_k, 0, nullptr);
            });
            float us_gu_g64 = bench([&]{
                tki_fv51_quant_x_i8(dx_gu, dxi8, dsc, 1, 4, 1, nullptr);
                tki_fv51_moe_gu_dp4a(d_gu_pay, d_gu_al, d_meta, static_cast<int32_t*>(drids), dxi8, dsc, d_lut, dgot, 1, top_k, 1, nullptr);
            });
            float us_dn_g64 = bench([&]{
                tki_fv51_quant_x_i8(dx_dn, dxi8, dsc, top_k, 2, 1, nullptr);
                tki_fv51_moe_dn_dp4a(d_dn_pay, d_dn_al, d_meta, static_cast<int32_t*>(drids), dxi8, dsc, d_lut, dgot, top_k, 1, nullptr);
            });
            float us_g12_fp16 = bench([&]{
                tki_fv51_moe_gu_grouped(d_gu_pay, d_gu_al, d_meta, static_cast<int32_t*>(doff), static_cast<int32_t*>(didx), dx_gu, d_cb, dref, n_experts, nullptr);
                tki_fv51_moe_dn_grouped(d_dn_pay, d_dn_al, d_meta, static_cast<int32_t*>(doff), static_cast<int32_t*>(didx), static_cast<float*>(dwts), dx_dn, d_cb, dref, n_experts, nullptr);
            }, 50);
            float us_g12_g576 = bench([&]{
                tki_fv51_quant_x_i8(dx_gu, dxi8, dsc, M, 4, 0, nullptr);
                tki_fv51_moe_gu_grouped_dp4a(d_gu_pay, d_gu_al, d_meta, static_cast<int32_t*>(doff), static_cast<int32_t*>(didx), dxi8, dsc, d_lut, dgot, n_experts, 0, nullptr);
                tki_fv51_quant_x_i8(dx_dn, dxi8, dsc, M * top_k, 2, 0, nullptr);
                tki_fv51_moe_dn_grouped_dp4a(d_dn_pay, d_dn_al, d_meta, static_cast<int32_t*>(doff), static_cast<int32_t*>(didx), static_cast<float*>(dwts), dxi8, dsc, d_lut, dgot, n_experts, 0, nullptr);
            }, 50);
            float us_g12_g64 = bench([&]{
                tki_fv51_quant_x_i8(dx_gu, dxi8, dsc, M, 4, 1, nullptr);
                tki_fv51_moe_gu_grouped_dp4a(d_gu_pay, d_gu_al, d_meta, static_cast<int32_t*>(doff), static_cast<int32_t*>(didx), dxi8, dsc, d_lut, dgot, n_experts, 1, nullptr);
                tki_fv51_quant_x_i8(dx_dn, dxi8, dsc, M * top_k, 2, 1, nullptr);
                tki_fv51_moe_dn_grouped_dp4a(d_dn_pay, d_dn_al, d_meta, static_cast<int32_t*>(doff), static_cast<int32_t*>(didx), static_cast<float*>(dwts), dxi8, dsc, d_lut, dgot, n_experts, 1, nullptr);
            }, 50);
            std::printf("BENCH m=1  gu+dn: fp16=%.1f+%.1f=%.1fus (x48=%.2fms) | dp4a_g576=%.1f+%.1f=%.1fus (x48=%.2fms) | dp4a_g64=%.1f+%.1f=%.1fus (x48=%.2fms)\n",
                        us_gu_fp16, us_dn_fp16, us_gu_fp16 + us_dn_fp16, (us_gu_fp16 + us_dn_fp16) * 0.048f,
                        us_gu_g576, us_dn_g576, us_gu_g576 + us_dn_g576, (us_gu_g576 + us_dn_g576) * 0.048f,
                        us_gu_g64, us_dn_g64, us_gu_g64 + us_dn_g64, (us_gu_g64 + us_dn_g64) * 0.048f);
            std::printf("BENCH m=12 gu+dn: fp16=%.1fus (x48=%.2fms) | dp4a_g576=%.1fus (x48=%.2fms) | dp4a_g64=%.1fus (x48=%.2fms)\n",
                        us_g12_fp16, us_g12_fp16 * 0.048f,
                        us_g12_g576, us_g12_g576 * 0.048f,
                        us_g12_g64, us_g12_g64 * 0.048f);
            CHECK_HIP(hipEventDestroy(e0)); CHECK_HIP(hipEventDestroy(e1));
            CHECK_HIP(hipFree(drids));
        }

        CHECK_HIP(hipFree(dx_gu)); CHECK_HIP(hipFree(dx_dn));
        CHECK_HIP(hipFree(doff)); CHECK_HIP(hipFree(didx)); CHECK_HIP(hipFree(dwts));
        CHECK_HIP(hipFree(dxi8)); CHECK_HIP(hipFree(dsc));
        CHECK_HIP(hipFree(dref)); CHECK_HIP(hipFree(dgot));
    }

    CHECK_HIP(hipFree(d_gu_pay)); CHECK_HIP(hipFree(d_dn_pay));
    CHECK_HIP(hipFree(d_gu_al)); CHECK_HIP(hipFree(d_dn_al));
    CHECK_HIP(hipFree(d_meta)); CHECK_HIP(hipFree(d_cb)); CHECK_HIP(hipFree(d_lut));
}

int main() {
    if (tki_abi_version() != TKI_ABI_VERSION) {
        std::fprintf(stderr, "ABI mismatch\n");
        return 1;
    }
    test_attn_res_and_loop_ctrl();
    test_shortconv_and_attn();
    test_route_situ_nvfp4();
    test_fv51_kernels();
    test_tree_spec_kernels();
    test_fv51_verify_and_bench();
    test_v11_aux_and_sparse();
    test_fv51_moe_dp4a();
    std::printf("inkling2_kernels_test: ALL PASS\n");
    return 0;
}
