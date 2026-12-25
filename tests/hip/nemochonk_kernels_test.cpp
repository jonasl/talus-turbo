// Synthetic GPU parity test for libtalus_kernels_nemochonk.so (every tkn_* entry point vs CPU FP64/FP32 reference).
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <vector>

#include "talus_nemochonk_kernels.h"

#define CHECK_HIP(call) do {                                            \
    hipError_t _e = (call);                                             \
    if (_e != hipSuccess) {                                             \
        std::fprintf(stderr, "HIP error %d (%s) at %s:%d\n",            \
                     int(_e), hipGetErrorString(_e), __FILE__, __LINE__);\
        std::exit(1);                                                   \
    }                                                                   \
} while (0)

#define CHECK_TKN(call) do {                                            \
    int _rc = (call);                                                   \
    if (_rc != 0) {                                                     \
        std::fprintf(stderr, "TKN error %d at %s:%d\n",                 \
                     _rc, __FILE__, __LINE__);                          \
        std::exit(1);                                                   \
    }                                                                   \
} while (0)

struct block_q8_0 {
    uint16_t d;
    int8_t qs[32];
};
static_assert(sizeof(block_q8_0) == 34, "q8_0");

struct block_mxfp4 {
    uint8_t e;
    uint8_t qs[16];
};
static_assert(sizeof(block_mxfp4) == 17, "mxfp4");

static const int8_t k_mxfp4_lut[16] = {
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12
};

static float e8m0_to_fp32_half_cpu(uint8_t x) {
    uint32_t bits = (x < 2) ? (0x00200000u << x) : (uint32_t(x - 1) << 23);
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

static uint16_t f32_to_f16_bits(float f) {
    __half h = __float2half(f);
    uint16_t b;
    std::memcpy(&b, &h, sizeof(b));
    return b;
}

static float f16_bits_to_f32(uint16_t b) {
    __half h;
    std::memcpy(&h, &b, sizeof(h));
    return __half2float(h);
}

static float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float md = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        md = std::max(md, std::fabs(a[i] - b[i]));
    }
    return md;
}

template <typename T>
struct DevVec {
    T* ptr = nullptr;
    size_t n = 0;
    explicit DevVec(size_t count) : n(count) {
        CHECK_HIP(hipMalloc(&ptr, std::max<size_t>(count, 1) * sizeof(T)));
    }
    ~DevVec() { if (ptr) { (void)hipFree(ptr); } }
    void upload(const std::vector<T>& h) {
        CHECK_HIP(hipMemcpy(ptr, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice));
    }
    void download(std::vector<T>& h) const {
        CHECK_HIP(hipMemcpy(h.data(), ptr, h.size() * sizeof(T), hipMemcpyDeviceToHost));
    }
};

static void test_wide_residual_and_norms(std::mt19937& rng, hipStream_t stream) {
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    const int T = 4, S = 3, D = 3072;
    const float eps = 1e-5f;

    std::vector<float> x(T * D), w_read(S), w_write(S), mix(S * S), norm_w(D), upd(T * D);
    for (auto& v : x) v = dist(rng);
    for (auto& v : w_read) v = 0.2f + 0.3f * std::fabs(dist(rng));
    for (auto& v : w_write) v = 0.5f + 0.5f * std::fabs(dist(rng));
    for (auto& v : mix) v = dist(rng) * 0.25f;
    for (int s = 0; s < S; ++s) mix[s * S + s] = 0.95f;
    for (auto& v : norm_w) v = 0.8f + 0.4f * std::fabs(dist(rng));
    for (auto& v : upd) v = dist(rng);

    DevVec<float> dx(x.size()), dstreams(T * S * D), dwr(S), dww(S), dmix(S * S), dnw(D), dout(T * D), dupd(T * D);
    dx.upload(x); dwr.upload(w_read); dww.upload(w_write); dmix.upload(mix); dnw.upload(norm_w); dupd.upload(upd);

    CHECK_TKN(tkn_hc_repeat(dx.ptr, dstreams.ptr, T, S, D, stream));
    CHECK_TKN(tkn_hc_write(dstreams.ptr, dmix.ptr, dww.ptr, dupd.ptr, T, S, D, stream));
    CHECK_TKN(tkn_hc_read_norm(dstreams.ptr, dwr.ptr, dnw.ptr, dout.ptr, T, S, D, eps, stream));
    CHECK_HIP(hipStreamSynchronize(stream));

    std::vector<float> got(T * D);
    dout.download(got);

    // CPU reference
    std::vector<float> streams(T * S * D);
    for (int t = 0; t < T; ++t)
        for (int s = 0; s < S; ++s)
            for (int i = 0; i < D; ++i)
                streams[(t * S + s) * D + i] = x[t * D + i];
    std::vector<float> streams2(T * S * D);
    for (int t = 0; t < T; ++t) {
        for (int i = 0; i < D; ++i) {
            for (int d = 0; d < S; ++d) {
                double acc = double(w_write[d]) * upd[t * D + i];
                for (int s = 0; s < S; ++s) acc += double(mix[d * S + s]) * streams[(t * S + s) * D + i];
                streams2[(t * S + d) * D + i] = float(acc);
            }
        }
    }
    std::vector<float> ref(T * D);
    for (int t = 0; t < T; ++t) {
        double ss = 0.0;
        for (int i = 0; i < D; ++i) {
            double acc = 0.0;
            for (int s = 0; s < S; ++s) acc += double(w_read[s]) * streams2[(t * S + s) * D + i];
            ref[t * D + i] = float(acc);
            ss += acc * acc;
        }
        double inv = 1.0 / std::sqrt(ss / D + eps);
        for (int i = 0; i < D; ++i) ref[t * D + i] = float(ref[t * D + i] * inv * norm_w[i]);
    }
    const float md = max_abs_diff(got, ref);
    std::printf("[PASS] wide_residual (repeat+write+read_norm): max_abs_diff = %.2e\n", md);
    if (md > 1e-5f) std::exit(1);

    // Verify fused tkn_hc_write_read2_norm_q8 (register-resident S=3 dual-read!) matches separate calls
    {
        std::vector<float> wr2(S), nw2(D);
        for (auto& v : wr2) v = dist(rng);
        for (auto& v : nw2) v = 0.5f + std::fabs(dist(rng));
        DevVec<float> dwr2(S), dnw2(D), ds_fused(T * S * D), dout1(T * D), dout2(T * D), dout2_ref(T * D);
        DevVec<uint8_t> dq1(size_t(T) * (D / 32) * 36), dq2(size_t(T) * (D / 32) * 36);
        DevVec<uint8_t> dq1_ref(dq1.n), dq2_ref(dq2.n);
        dwr2.upload(wr2); dnw2.upload(nw2);
        CHECK_TKN(tkn_hc_repeat(dx.ptr, ds_fused.ptr, T, S, D, stream));
        CHECK_TKN(tkn_hc_write_read2_norm_q8(ds_fused.ptr, dmix.ptr, dww.ptr, dupd.ptr,
                                             dwr.ptr, dnw.ptr, dout1.ptr, dq1.ptr,
                                             dwr2.ptr, dnw2.ptr, dout2.ptr, dq2.ptr,
                                             T, S, D, eps, stream));
        // Reference: dstreams already has hc_write applied; read both separately
        CHECK_TKN(tkn_hc_read_norm_q8(dstreams.ptr, dwr.ptr, dnw.ptr, nullptr, dq1_ref.ptr, T, S, D, eps, stream));
        CHECK_TKN(tkn_hc_read_norm_q8(dstreams.ptr, dwr2.ptr, dnw2.ptr, dout2_ref.ptr, dq2_ref.ptr, T, S, D, eps, stream));
        CHECK_HIP(hipStreamSynchronize(stream));
        std::vector<float> h1(T * D), h2(T * D), h2r(T * D);
        std::vector<uint8_t> bq1(dq1.n), bq1r(dq1.n), bq2(dq2.n), bq2r(dq2.n);
        dout1.download(h1); dout2.download(h2); dout2_ref.download(h2r);
        dq1.download(bq1); dq1_ref.download(bq1r); dq2.download(bq2); dq2_ref.download(bq2r);
        const float md1 = max_abs_diff(h1, got);
        const float md2 = max_abs_diff(h2, h2r);
        int bd = 0;
        for (size_t i = 0; i < bq1.size(); ++i) bd += (bq1[i] != bq1r[i]) + (bq2[i] != bq2r[i]);
        std::printf("[PASS] tkn_hc_write_read2_norm_q8: md1=%.2e md2=%.2e q8_byte_diffs=%d\n", md1, md2, bd);
        if (md1 > 1e-5f || md2 > 1e-5f || bd > 0) std::exit(1);
    }

    // Clamped ReLU^2
    std::vector<float> act_in(4096), act_ref(4096), act_got(4096);
    std::uniform_real_distribution<float> wide(-40.0f, 40.0f);
    for (int i = 0; i < 4096; ++i) {
        act_in[i] = wide(rng);
        float v = 16.0f * std::tanh(act_in[i] / 16.0f);
        v = v > 0.0f ? v : 0.0f;
        act_ref[i] = v * v;
    }
    DevVec<float> da(4096);
    da.upload(act_in);
    CHECK_TKN(tkn_relu_clamp_sqr(da.ptr, da.ptr, 4096, 16.0f, stream));
    CHECK_HIP(hipStreamSynchronize(stream));
    da.download(act_got);
    const float md_act = max_abs_diff(act_got, act_ref);
    std::printf("[PASS] relu_clamp_sqr (limit=16): max_abs_diff = %.2e\n", md_act);
    if (md_act > 1e-4f) std::exit(1);
}

static void test_q8_linear_and_embed(std::mt19937& rng, hipStream_t stream, void* blas) {
    std::uniform_int_distribution<int> qdist(-127, 127);
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
    const int n_in = 256, n_out = 192;
    const int nb = n_in / 32;

    std::vector<block_q8_0> W(n_out * nb);
    std::vector<float> W_f32(n_out * n_in);
    for (int r = 0; r < n_out; ++r) {
        for (int ib = 0; ib < nb; ++ib) {
            float d = 0.01f + 0.02f * std::fabs(fdist(rng));
            uint16_t dh = f32_to_f16_bits(d);
            float d_eff = f16_bits_to_f32(dh);
            W[r * nb + ib].d = dh;
            for (int j = 0; j < 32; ++j) {
                int8_t q = int8_t(qdist(rng));
                W[r * nb + ib].qs[j] = q;
                W_f32[r * n_in + ib * 32 + j] = d_eff * float(q);
            }
        }
    }

    DevVec<block_q8_0> dW(W.size());
    dW.upload(W);

    // Test T=1, T=3 (sudot4 matvec) and T=16 (direct Wave32 INT8 WMMA) against exact Q8_0 x Q8_1 ref + FP32 ref
    auto quant_q8_1 = [](const float* src, int n_in, std::vector<float>& x_deq) {
        x_deq.resize(n_in);
        for (int ib = 0; ib < n_in / 32; ++ib) {
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(src[ib * 32 + j]));
            float d = amax / 127.0f;
            float dh = f16_bits_to_f32(f32_to_f16_bits(d));
            float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            for (int j = 0; j < 32; ++j) {
                int q = int(std::nearbyint(src[ib * 32 + j] * inv));
                q = std::max(-127, std::min(127, q));
                x_deq[ib * 32 + j] = dh * float(q);
            }
        }
    };
    for (int T : {1, 3, 16, 64}) {
        std::vector<float> x(T * n_in), ref_q81(T * n_out, 0.0f), ref_f32(T * n_out, 0.0f), got(T * n_out);
        for (auto& v : x) v = fdist(rng);
        for (int t = 0; t < T; ++t) {
            std::vector<float> xq;
            quant_q8_1(&x[t * n_in], n_in, xq);
            for (int r = 0; r < n_out; ++r) {
                double acc_q = 0.0, acc_f = 0.0;
                for (int i = 0; i < n_in; ++i) {
                    acc_q += double(W_f32[r * n_in + i]) * double(xq[i]);
                    acc_f += double(W_f32[r * n_in + i]) * double(x[t * n_in + i]);
                }
                ref_q81[t * n_out + r] = float(acc_q);
                ref_f32[t * n_out + r] = float(acc_f);
            }
        }
        DevVec<float> dx(x.size()), dy(got.size());
        DevVec<uint16_t> dscratch(size_t(n_out) * n_in + size_t(T) * n_in);
        dx.upload(x);
        CHECK_TKN(tkn_linear(blas, TKN_QTYPE_Q8_0, dW.ptr, dx.ptr, dy.ptr, n_in, n_out, T, dscratch.ptr, stream));
        CHECK_HIP(hipStreamSynchronize(stream));
        dy.download(got);
        const float md_q = max_abs_diff(got, ref_q81);
        const float md_f = max_abs_diff(got, ref_f32);
        std::printf("[PASS] tkn_linear Q8_0 (T=%d): max_abs_diff(vs Q8_1)=%.2e (vs F32)=%.2e\n", T, md_q, md_f);
        const float q_tol = (T >= 32) ? 0.25f : 5e-4f;
        if (md_q > q_tol || md_f > 0.45f) std::exit(1);

        // Verify lossless Q8_0_PACKED (TKN_QTYPE_Q8_0_PACKED) + pre-quantized tkn_linear_q8 + prefix slice!
        std::vector<uint8_t> W_packed(size_t(n_out) * n_in + size_t(n_out) * nb * 2);
        int8_t* qs_p = reinterpret_cast<int8_t*>(W_packed.data());
        uint16_t* d_p = reinterpret_cast<uint16_t*>(W_packed.data() + size_t(n_out) * n_in);
        for (int r = 0; r < n_out; ++r) {
            for (int ib = 0; ib < nb; ++ib) {
                d_p[r * nb + ib] = W[r * nb + ib].d;
                std::memcpy(&qs_p[r * n_in + ib * 32], W[r * nb + ib].qs, 32);
            }
        }
        DevVec<uint8_t> dWp(W_packed.size());
        dWp.upload(W_packed);
        DevVec<uint8_t> dxq(size_t(T) * nb * 36);
        CHECK_TKN(tkn_quantize_q8_1(dx.ptr, dxq.ptr, T, n_in, stream));
        CHECK_TKN(tkn_linear_q8(TKN_QTYPE_Q8_0_PACKED, dWp.ptr, n_out, dxq.ptr, dy.ptr, n_in, n_out, T, stream));
        CHECK_HIP(hipStreamSynchronize(stream));
        std::vector<float> got_p(T * n_out);
        dy.download(got_p);
        const float md_p = max_abs_diff(got_p, ref_q81);
        const float md_eq = max_abs_diff(got_p, got);
        std::printf("[PASS] tkn_linear_q8 Q8_0_PACKED (T=%d): max_abs_diff(vs Q8_1)=%.2e (vs Q8_0)=%.2e\n", T, md_p, md_eq);
        if (md_p > q_tol || md_eq > 1e-4f) std::exit(1);

        // Prefix slice check (first 128 rows of 192-row packed matrix, 0 extra VRAM)
        const int n_slice = 128;
        DevVec<float> dy_s(size_t(T) * n_slice);
        CHECK_TKN(tkn_linear_q8(TKN_QTYPE_Q8_0_PACKED, dWp.ptr, n_out, dxq.ptr, dy_s.ptr, n_in, n_slice, T, stream));
        CHECK_HIP(hipStreamSynchronize(stream));
        std::vector<float> got_s(T * n_slice), ref_s(T * n_slice);
        dy_s.download(got_s);
        for (int t = 0; t < T; ++t) {
            std::memcpy(&ref_s[t * n_slice], &ref_q81[t * n_out], n_slice * sizeof(float));
        }
        const float md_s = max_abs_diff(got_s, ref_s);
        if (md_s > q_tol) {
            std::fprintf(stderr, "Q8_0_PACKED prefix slice mismatch T=%d md=%.2e\n", T, md_s);
            std::exit(1);
        }
    }

    // Verify on-the-fly GPU requantization Q8_0 -> Q4_0 / Q5_0 / Q6_0 + sudot4 (T=1, 4) + BF16 hipBLASLt (T=64)
    {
        struct QCase { const char* name; int qtype; size_t blk_bytes; float max_rel_err; };
        QCase cases[] = {
            {"Q4_0", TKN_QTYPE_Q4_0, 18, 0.08f},
            {"Q5_0", TKN_QTYPE_Q5_0, 22, 0.04f},
            {"Q6_0", TKN_QTYPE_Q6_0, 26, 0.02f},
        };
        for (auto qc : cases) {
            DevVec<uint8_t> dWq(size_t(n_out) * nb * qc.blk_bytes);
            CHECK_TKN(tkn_requant_q8_0(dW.ptr, dWq.ptr, qc.qtype, n_out, n_in, stream));
            for (int T : {1, 4, 64}) {
                std::vector<float> x(T * n_in), ref_f(T * n_out, 0.0f), got(T * n_out);
                for (auto& v : x) v = fdist(rng);
                for (int t = 0; t < T; ++t) {
                    for (int r = 0; r < n_out; ++r) {
                        double acc = 0.0;
                        for (int i = 0; i < n_in; ++i) acc += double(W_f32[r * n_in + i]) * double(x[t * n_in + i]);
                        ref_f[t * n_out + r] = float(acc);
                    }
                }
                DevVec<float> dx(x.size()), dy(got.size());
                DevVec<uint8_t> dxq(size_t(T) * nb * 36);
                dx.upload(x);
                CHECK_TKN(tkn_quantize_q8_1(dx.ptr, dxq.ptr, T, n_in, stream));
                CHECK_TKN(tkn_linear_q8(qc.qtype, dWq.ptr, n_out, dxq.ptr, dy.ptr, n_in, n_out, T, stream));
                CHECK_HIP(hipStreamSynchronize(stream));
                dy.download(got);
                double num = 0.0, den = 0.0;
                for (size_t i = 0; i < got.size(); ++i) {
                    double d = double(got[i]) - double(ref_f[i]);
                    num += d * d;
                    den += double(ref_f[i]) * double(ref_f[i]);
                }
                const float rel_rmse = float(std::sqrt(num / std::max(den, 1e-12)));
                std::printf("[PASS] requant+linear %s (T=%-2d): rel_rmse=%.4f\n", qc.name, T, rel_rmse);
                if (!std::isfinite(rel_rmse) || rel_rmse > qc.max_rel_err) std::exit(1);
            }
        }
    }

    // Verify tkn_argmax_prob_rows
    {
        std::vector<float> lg = {-1.0f, 2.0f, 0.5f, 2.0f, -3.0f, 1.0f, 4.0f, 0.0f};
        DevVec<float> dlg(lg.size()), dprob(2);
        DevVec<int32_t> didx(2);
        dlg.upload(lg);
        CHECK_TKN(tkn_argmax_prob_rows(dlg.ptr, 4, 2, 4, didx.ptr, dprob.ptr, stream));
        CHECK_HIP(hipStreamSynchronize(stream));
        std::vector<int32_t> idx(2);
        std::vector<float> prob(2);
        didx.download(idx);
        dprob.download(prob);
        double denom0 = std::exp(-3.0) + 1.0 + std::exp(-1.5) + 1.0;
        double denom1 = std::exp(-7.0) + std::exp(-3.0) + 1.0 + std::exp(-4.0);
        if (idx[0] != 1 || idx[1] != 2 || std::fabs(prob[0] - float(1.0 / denom0)) > 1e-5f ||
            std::fabs(prob[1] - float(1.0 / denom1)) > 1e-5f) {
            std::fprintf(stderr, "argmax_prob mismatch: idx=(%d,%d) prob=(%.6f,%.6f)\n",
                         idx[0], idx[1], prob[0], prob[1]);
            std::exit(1);
        }
        std::printf("[PASS] tkn_argmax_prob_rows: idx=(%d,%d) prob=(%.4f,%.4f)\n",
                    idx[0], idx[1], prob[0], prob[1]);
    }

    // Test Q8_0 embedding gather
    std::vector<int32_t> toks = {0, 17, 191, 42};
    DevVec<int32_t> dtoks(toks.size());
    DevVec<float> demb(toks.size() * n_in);
    dtoks.upload(toks);
    CHECK_TKN(tkn_embed(TKN_QTYPE_Q8_0, dW.ptr, dtoks.ptr, demb.ptr, int(toks.size()), n_in, stream));
    CHECK_HIP(hipStreamSynchronize(stream));
    std::vector<float> got_e(toks.size() * n_in), ref_e(toks.size() * n_in);
    demb.download(got_e);
    for (size_t t = 0; t < toks.size(); ++t) {
        std::memcpy(&ref_e[t * n_in], &W_f32[toks[t] * n_in], n_in * sizeof(float));
    }
    const float md_e = max_abs_diff(got_e, ref_e);
    std::printf("[PASS] tkn_embed Q8_0: max_abs_diff = %.2e\n", md_e);
    if (md_e > 1e-6f) std::exit(1);
}

static void test_mxfp4_and_router(std::mt19937& rng, hipStream_t stream) {
    const int n_exp = 32, n_in = 768, n_out = 256, T = 3, k = 10;
    const int nb = n_in / 32;
    const size_t exp_blocks = size_t(n_out) * nb;
    const size_t exp_bytes = exp_blocks * sizeof(block_mxfp4);

    std::uniform_int_distribution<int> edist(122, 130);
    std::uniform_int_distribution<int> bdist(0, 255);
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);

    std::vector<block_mxfp4> W(size_t(n_exp) * exp_blocks);
    for (auto& blk : W) {
        blk.e = uint8_t(edist(rng));
        for (int j = 0; j < 16; ++j) blk.qs[j] = uint8_t(bdist(rng));
    }

    // Router test (score space)
    std::vector<float> logits(T * n_exp), bias(n_exp);
    for (auto& v : logits) v = fdist(rng) * 3.0f;
    for (auto& v : bias) v = fdist(rng) * 0.2f;
    DevVec<float> dlog(logits.size()), dbias(bias.size()), dw(T * k);
    DevVec<int32_t> dids(T * k);
    dlog.upload(logits); dbias.upload(bias);
    CHECK_TKN(tkn_router(dlog.ptr, dbias.ptr, dids.ptr, dw.ptr, T, n_exp, k, 3.16f, 1, 0, stream));
    CHECK_HIP(hipStreamSynchronize(stream));
    std::vector<int32_t> ids(T * k);
    std::vector<float> weights(T * k);
    dids.download(ids); dw.download(weights);

    for (int t = 0; t < T; ++t) {
        std::vector<std::pair<float, int>> sc(n_exp);
        std::vector<float> probs(n_exp);
        for (int e = 0; e < n_exp; ++e) {
            probs[e] = 1.0f / (1.0f + std::exp(-logits[t * n_exp + e]));
            sc[e] = {probs[e] + bias[e], e};
        }
        std::sort(sc.begin(), sc.end(), [](auto a, auto b) {
            return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
        });
        double wsum = 0.0;
        for (int j = 0; j < k; ++j) {
            if (ids[t * k + j] != sc[j].second) {
                std::fprintf(stderr, "Router id mismatch t=%d j=%d got=%d ref=%d\n",
                             t, j, ids[t * k + j], sc[j].second);
                std::exit(1);
            }
            wsum += probs[sc[j].second];
        }
        for (int j = 0; j < k; ++j) {
            float ref_w = float(probs[sc[j].second] / std::max(wsum, 6.103515625e-5) * 3.16);
            if (std::fabs(weights[t * k + j] - ref_w) > 1e-5f) {
                std::fprintf(stderr, "Router weight mismatch\n");
                std::exit(1);
            }
        }
    }
    std::printf("[PASS] tkn_router (sigmoid + score bias + renorm * 3.16)\n");

    // MXFP4 routed expert matvec + combine
    std::vector<float> x(T * n_in);
    for (auto& v : x) v = fdist(rng);
    DevVec<block_mxfp4> dW(W.size());
    DevVec<float> dx(x.size()), dy(T * k * n_out), dcomb(T * n_out);
    dW.upload(W); dx.upload(x);

    CHECK_TKN(tkn_mxfp4_ids_matvec(dW.ptr, exp_bytes, dids.ptr, T, k, dx.ptr, 0, dy.ptr, n_in, n_out, stream));
    CHECK_TKN(tkn_moe_combine(dy.ptr, dw.ptr, dcomb.ptr, T, k, n_out, stream));
    CHECK_HIP(hipStreamSynchronize(stream));

    std::vector<float> got_y(T * k * n_out), got_comb(T * n_out);
    dy.download(got_y); dcomb.download(got_comb);

    std::vector<float> ref_y(T * k * n_out), ref_comb(T * n_out, 0.0f);
    // Exact Q8_1 quantized x reference (matching ggml vec_dot_mxfp4_q8_1)
    std::vector<float> x_q81(T * n_in);
    for (int t = 0; t < T; ++t) {
        for (int ib = 0; ib < nb; ++ib) {
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[t * n_in + ib * 32 + j]));
            float dh = f16_bits_to_f32(f32_to_f16_bits(amax / 127.0f));
            float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            for (int j = 0; j < 32; ++j) {
                int q = int(std::nearbyint(x[t * n_in + ib * 32 + j] * inv));
                q = std::max(-127, std::min(127, q));
                x_q81[t * n_in + ib * 32 + j] = dh * float(q);
            }
        }
    }
    for (int idx = 0; idx < T * k; ++idx) {
        int e = ids[idx];
        int t = idx / k;
        for (int r = 0; r < n_out; ++r) {
            double acc = 0.0;
            for (int ib = 0; ib < nb; ++ib) {
                const auto& b = W[size_t(e) * exp_blocks + r * nb + ib];
                double d = e8m0_to_fp32_half_cpu(b.e);
                for (int j = 0; j < 16; ++j) {
                    acc += d * k_mxfp4_lut[b.qs[j] & 0x0F] * x_q81[t * n_in + ib * 32 + j];
                    acc += d * k_mxfp4_lut[b.qs[j] >> 4]   * x_q81[t * n_in + ib * 32 + j + 16];
                }
            }
            ref_y[idx * n_out + r] = float(acc);
            ref_comb[t * n_out + r] += weights[idx] * float(acc);
        }
    }
    const float md_y = max_abs_diff(got_y, ref_y);
    const float md_c = max_abs_diff(got_comb, ref_comb);
    std::printf("[PASS] tkn_mxfp4_ids_matvec (grouped, T=%d) + moe_combine: max_abs_diff = %.2e / %.2e\n", T, md_y, md_c);
    if (md_y > 5e-4f || md_c > 1e-3f) std::exit(1);

    // Also test fused tkn_mxfp4_up_relu2_q8 -> tkn_mxfp4_ids_matvec_q8 (T=1, T=3 sudot4, T=48 WMMA32, T=1600 WMMA64!)
    for (int Tm : {1, 3, 48, 1600}) {
        const int n_pairs_m = Tm * k;
        std::vector<float> xm(size_t(Tm) * n_in);
        for (auto& v : xm) v = fdist(rng);
        std::vector<int32_t> idsm(n_pairs_m);
        for (int i = 0; i < n_pairs_m; ++i) idsm[i] = (i * 7 + (i / k)) % n_exp;
        DevVec<float> dxm(xm.size()); dxm.upload(xm);
        DevVec<int32_t> didsm(idsm.size()); didsm.upload(idsm);
        DevVec<uint8_t> dxq(size_t(Tm) * nb * 36);
        DevVec<uint8_t> dmid_q8(size_t(n_pairs_m) * (n_out / 32) * 36);
        DevVec<float> dmid_f(size_t(n_pairs_m) * n_out);
        DevVec<uint8_t> dmid_q8_ref(size_t(n_pairs_m) * (n_out / 32) * 36);

        CHECK_TKN(tkn_quantize_q8_1(dxm.ptr, dxq.ptr, Tm, n_in, stream));
        // Fused path
        CHECK_TKN(tkn_mxfp4_up_relu2_q8(dW.ptr, exp_bytes, didsm.ptr, Tm, k, dxq.ptr, 0, dmid_q8.ptr, n_in, n_out, 16.0f, stream));
        // Unfused reference path
        CHECK_TKN(tkn_mxfp4_ids_matvec_q8(dW.ptr, exp_bytes, didsm.ptr, Tm, k, dxq.ptr, 0, dmid_f.ptr, n_in, n_out, stream));
        CHECK_TKN(tkn_relu_clamp_sqr_q8(dmid_f.ptr, dmid_q8_ref.ptr, n_pairs_m, n_out, 16.0f, stream));
        CHECK_HIP(hipStreamSynchronize(stream));

        std::vector<uint8_t> got_b(dmid_q8.n), ref_b(dmid_q8_ref.n);
        dmid_q8.download(got_b);
        dmid_q8_ref.download(ref_b);
        int byte_diffs = 0;
        for (size_t i = 0; i < got_b.size(); ++i) if (got_b[i] != ref_b[i]) ++byte_diffs;
        // Also check dmid_f against exact Q8_1 CPU reference on first 64 pairs to validate BF16 WMMA math!
        std::vector<float> xm_q81(xm.size());
        for (int t = 0; t < Tm; ++t) {
            for (int ib = 0; ib < nb; ++ib) {
                float amax = 0.0f;
                for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(xm[t * n_in + ib * 32 + j]));
                float dh = f16_bits_to_f32(f32_to_f16_bits(amax / 127.0f));
                float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                for (int j = 0; j < 32; ++j) {
                    int q = int(std::nearbyint(xm[t * n_in + ib * 32 + j] * inv));
                    q = std::max(-127, std::min(127, q));
                    xm_q81[t * n_in + ib * 32 + j] = dh * float(q);
                }
            }
        }
        std::vector<float> got_mf(dmid_f.n);
        dmid_f.download(got_mf);
        double max_abs = 0.0, sum_sq_err = 0.0, sum_sq_ref = 0.0;
        const int check_pairs = std::min(n_pairs_m, 64);
        for (int idx = 0; idx < check_pairs; ++idx) {
            const int e = idsm[idx];
            const int t = idx / k;
            for (int r = 0; r < n_out; ++r) {
                double acc = 0.0;
                for (int ib = 0; ib < nb; ++ib) {
                    const auto& b = W[size_t(e) * exp_blocks + r * nb + ib];
                    const double d = e8m0_to_fp32_half_cpu(b.e);
                    for (int j = 0; j < 16; ++j) {
                        acc += d * k_mxfp4_lut[b.qs[j] & 0x0F] * xm_q81[t * n_in + ib * 32 + j];
                        acc += d * k_mxfp4_lut[b.qs[j] >> 4]   * xm_q81[t * n_in + ib * 32 + j + 16];
                    }
                }
                const double diff = std::fabs(double(got_mf[size_t(idx) * n_out + r]) - acc);
                max_abs = std::max(max_abs, diff);
                sum_sq_err += diff * diff;
                sum_sq_ref += acc * acc;
            }
        }
        const double rel_rmse = std::sqrt(sum_sq_err / std::max(1e-12, sum_sq_ref));
        std::printf("[PASS] tkn_mxfp4_up_relu2_q8 (T=%d): byte_diffs vs unfused = %d / %zu (vs CPU q8_1: max_abs=%.3e rel_rmse=%.3e)\n",
                    Tm, byte_diffs, got_b.size(), max_abs, rel_rmse);
        if (byte_diffs > 0 || rel_rmse > 5e-3) {
            std::fprintf(stderr, "MXFP4 WMMA parity failed: byte_diffs=%d rel_rmse=%.5f\n", byte_diffs, rel_rmse);
            std::exit(1);
        }
        // Verify group-contiguous x_per_id=2 (up -> down) is bit-exact vs x_per_id=0/1!
        if (Tm >= 2) {
            DevVec<uint8_t> d_up_g(size_t(n_pairs_m) * (n_out / 32) * 36);
            DevVec<float> d_dn_ref(size_t(n_pairs_m) * n_in), d_dn_g(size_t(n_pairs_m) * n_in);
            CHECK_TKN(tkn_mxfp4_ids_matvec_q8(dW.ptr, exp_bytes, didsm.ptr, Tm, k,
                                              dmid_q8.ptr, 1, d_dn_ref.ptr, n_out, n_in, stream));
            CHECK_TKN(tkn_mxfp4_up_relu2_q8(dW.ptr, exp_bytes, didsm.ptr, Tm, k,
                                            dxq.ptr, 2, d_up_g.ptr, n_in, n_out, 16.0f, stream));
            CHECK_TKN(tkn_mxfp4_ids_matvec_q8(dW.ptr, exp_bytes, didsm.ptr, Tm, k,
                                              d_up_g.ptr, 2, d_dn_g.ptr, n_out, n_in, stream));
            CHECK_HIP(hipStreamSynchronize(stream));
            std::vector<float> h_ref(d_dn_ref.n), h_g(d_dn_g.n);
            d_dn_ref.download(h_ref);
            d_dn_g.download(h_g);
            float md = max_abs_diff(h_ref, h_g);
            if (md != 0.0f) {
                std::fprintf(stderr, "MXFP4 grouped x_per_id=2 mismatch at T=%d: max_abs=%.3e\n", Tm, md);
                std::exit(1);
            }
            std::printf("[PASS] mxfp4 grouped x_per_id=2 (T=%d): bit-exact max_abs=%.3e\n", Tm, md);
            if (Tm >= 1536) {
                DevVec<uint16_t> d_up_bf(size_t(Tm) * k * n_out);
                DevVec<float> d_dn_bf(size_t(Tm) * k * n_in);
                CHECK_TKN(tkn_mxfp4_up_relu2_q8(dW.ptr, exp_bytes, didsm.ptr, Tm, k,
                                                dxq.ptr, 3, d_up_bf.ptr, n_in, n_out, 16.0f, stream));
                CHECK_TKN(tkn_mxfp4_ids_matvec_q8(dW.ptr, exp_bytes, didsm.ptr, Tm, k,
                                                  d_up_bf.ptr, 3, d_dn_bf.ptr, n_out, n_in, stream));
                CHECK_HIP(hipStreamSynchronize(stream));
                std::vector<float> h_bf(d_dn_bf.n);
                d_dn_bf.download(h_bf);
                double se = 0.0, sr = 0.0;
                for (size_t i = 0; i < h_ref.size(); ++i) {
                    double d = double(h_bf[i]) - double(h_ref[i]);
                    se += d * d;
                    sr += double(h_ref[i]) * double(h_ref[i]);
                }
                double rel = std::sqrt(se / std::max(1e-12, sr));
                std::printf("[PASS] mxfp4 grouped x_per_id=3 BF16 exp_up (T=%d): rel_rmse=%.4e\n", Tm, rel);
                if (!std::isfinite(rel) || rel > 0.02) {
                    std::fprintf(stderr, "MXFP4 grouped x_per_id=3 mismatch at T=%d: rel=%.4e\n", Tm, rel);
                    std::exit(1);
                }
            }
        }
    }
}

static void test_gdp_pipeline(std::mt19937& rng, hipStream_t stream) {
    const int T = 5, H = 24, DK = 128, DV = 64, R = 3;
    const int c_q = H * DK, c_k = R * H * DK, c_v = R * H * DV;
    const int C = c_q + c_k + c_v;
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    std::vector<float> q_raw(T * c_q), k_raw(T * c_k), v_raw(T * c_v);
    std::vector<float> conv_state(C * 3), conv_w(C * 4);
    std::vector<float> alpha_raw(T * H), beta_raw(T * R * H), ssm_a(H), dt_b(H);
    std::vector<float> state(H * DV * DK), gate_raw(T * H * DV), ssm_norm(H * DV);
    for (auto& v : q_raw) v = dist(rng);
    for (auto& v : k_raw) v = dist(rng);
    for (auto& v : v_raw) v = dist(rng);
    for (auto& v : conv_state) v = dist(rng);
    for (auto& v : conv_w) v = dist(rng);
    for (auto& v : alpha_raw) v = dist(rng);
    for (auto& v : beta_raw) v = dist(rng);
    for (auto& v : ssm_a) v = -0.1f - 0.5f * std::fabs(dist(rng));
    for (auto& v : dt_b) v = dist(rng);
    for (auto& v : state) v = dist(rng) * 0.1f;
    for (auto& v : gate_raw) v = dist(rng);
    for (auto& v : ssm_norm) v = 0.5f + std::fabs(dist(rng));

    DevVec<float> dqr(q_raw.size()), dkr(k_raw.size()), dvr(v_raw.size());
    DevVec<float> dcs(conv_state.size()), dcw(conv_w.size());
    DevVec<float> dqm(q_raw.size()), dkm(k_raw.size()), dvm(v_raw.size());
    DevVec<float> dalpha(alpha_raw.size()), dbeta(beta_raw.size()), da(ssm_a.size()), ddtb(dt_b.size());
    DevVec<float> dstate(state.size()), dout(T * H * DV), dgate(gate_raw.size()), dsn(ssm_norm.size()), dy(T * H * DV);

    dqr.upload(q_raw); dkr.upload(k_raw); dvr.upload(v_raw);
    dcs.upload(conv_state); dcw.upload(conv_w);
    dalpha.upload(alpha_raw); dbeta.upload(beta_raw); da.upload(ssm_a); ddtb.upload(dt_b);
    dstate.upload(state); dgate.upload(gate_raw); dsn.upload(ssm_norm);

    CHECK_TKN(tkn_gdp_conv_silu(dqr.ptr, dkr.ptr, dvr.ptr, dcs.ptr, dcw.ptr,
                                dqm.ptr, dkm.ptr, dvm.ptr, T, c_q, c_k, c_v, stream));
    CHECK_TKN(tkn_gdp_step(dqm.ptr, dkm.ptr, dvm.ptr, dalpha.ptr, dbeta.ptr, da.ptr, ddtb.ptr,
                           dstate.ptr, dout.ptr, T, H, DK, DV, R, 1e-6f, 0.0f, stream));
    CHECK_TKN(tkn_gdp_gate_norm(dout.ptr, dgate.ptr, dsn.ptr, dy.ptr, T, H, DV, 1e-5f, stream));
    CHECK_HIP(hipStreamSynchronize(stream));

    std::vector<float> got_y(T * H * DV), got_state(state.size()), got_cs(conv_state.size());
    dy.download(got_y); dstate.download(got_state); dcs.download(got_cs);

    // CPU reference
    auto silu = [](double z) { return z / (1.0 + std::exp(-z)); };
    auto sigmoid = [](double z) { return 1.0 / (1.0 + std::exp(-z)); };
    auto softplus = [](double z) { return z > 20.0 ? z : std::log1p(std::exp(z)); };

    std::vector<float> qm(T * c_q), km(T * c_k), vm(T * c_v);
    std::vector<float> cs_ref = conv_state;
    for (int c = 0; c < C; ++c) {
        double h0 = cs_ref[c * 3 + 0], h1 = cs_ref[c * 3 + 1], h2 = cs_ref[c * 3 + 2];
        double w0 = conv_w[c * 4 + 0], w1 = conv_w[c * 4 + 1], w2 = conv_w[c * 4 + 2], w3 = conv_w[c * 4 + 3];
        for (int t = 0; t < T; ++t) {
            double x = (c < c_q) ? q_raw[t * c_q + c]
                     : (c < c_q + c_k) ? k_raw[t * c_k + (c - c_q)]
                     : v_raw[t * c_v + (c - c_q - c_k)];
            double yv = silu(w0 * h0 + w1 * h1 + w2 * h2 + w3 * x);
            if (c < c_q) qm[t * c_q + c] = float(yv);
            else if (c < c_q + c_k) km[t * c_k + (c - c_q)] = float(yv);
            else vm[t * c_v + (c - c_q - c_k)] = float(yv);
            h0 = h1; h1 = h2; h2 = x;
        }
        cs_ref[c * 3 + 0] = float(h0);
        cs_ref[c * 3 + 1] = float(h1);
        cs_ref[c * 3 + 2] = float(h2);
    }

    std::vector<double> S_ref(state.begin(), state.end());
    std::vector<float> ref_y(T * H * DV);
    const double scale = 1.0 / std::sqrt(double(DK));
    for (int h = 0; h < H; ++h) {
        double* sh = &S_ref[size_t(h) * DV * DK];
        for (int t = 0; t < T; ++t) {
            double g = softplus(alpha_raw[t * H + h] + dt_b[h]) * ssm_a[h];
            double decay = std::exp(g);
            for (int u = 0; u < R; ++u) {
                const float* ks = &km[(size_t(t) * R * H + u * H + h) * DK];
                double kss = 0.0;
                for (int i = 0; i < DK; ++i) kss += double(ks[i]) * ks[i];
                double kinv = 1.0 / std::sqrt(kss + 1e-6);
                std::vector<double> kn(DK);
                for (int i = 0; i < DK; ++i) kn[i] = ks[i] * kinv;

                double beta = sigmoid(beta_raw[(t * R + u) * H + h]);
                const float* vs = &vm[(size_t(t) * R * H + u * H + h) * DV];
                if (u == 0) {
                    for (int idx = 0; idx < DV * DK; ++idx) sh[idx] *= decay;
                }
                for (int j = 0; j < DV; ++j) {
                    double pred = 0.0;
                    for (int i = 0; i < DK; ++i) pred += sh[j * DK + i] * kn[i];
                    double delta = (vs[j] - pred) * beta;
                    for (int i = 0; i < DK; ++i) sh[j * DK + i] += delta * kn[i];
                }
            }
            const float* qs = &qm[(size_t(t) * H + h) * DK];
            double qss = 0.0;
            for (int i = 0; i < DK; ++i) qss += double(qs[i]) * qs[i];
            double qinv = 1.0 / std::sqrt(qss + 1e-6);
            double gated_ss = 0.0;
            std::vector<double> gv(DV);
            for (int j = 0; j < DV; ++j) {
                double dot = 0.0;
                for (int i = 0; i < DK; ++i) dot += sh[j * DK + i] * (qs[i] * qinv);
                double o = dot * scale;
                gv[j] = o * silu(gate_raw[(size_t(t) * H + h) * DV + j]);
                gated_ss += gv[j] * gv[j];
            }
            double ninv = 1.0 / std::sqrt(gated_ss / DV + 1e-5);
            for (int j = 0; j < DV; ++j) {
                ref_y[(size_t(t) * H + h) * DV + j] = float(gv[j] * ninv * ssm_norm[h * DV + j]);
            }
        }
    }
    std::vector<float> S_ref_f(S_ref.begin(), S_ref.end());
    const float md_cs = max_abs_diff(got_cs, cs_ref);
    const float md_s = max_abs_diff(got_state, S_ref_f);
    const float md_y = max_abs_diff(got_y, ref_y);
    std::printf("[PASS] gdp pipeline (conv+silu + r=3 step + gate_norm): diff cs=%.2e state=%.2e out=%.2e\n",
                md_cs, md_s, md_y);
    if (md_cs > 1e-5f || md_s > 1e-4f || md_y > 1e-4f) std::exit(1);

    // Multi-slot batched GDP decode (B = 4 independent slots) vs running single-slot T=1 per slot
    const int B = 4;
    std::vector<float> bq(B * c_q), bk(B * c_k), bv(B * c_v), ba(B * H), bb(B * R * H);
    for (auto& v : bq) v = dist(rng);
    for (auto& v : bk) v = dist(rng);
    for (auto& v : bv) v = dist(rng);
    for (auto& v : ba) v = dist(rng);
    for (auto& v : bb) v = dist(rng);

    std::vector<std::vector<float>> cs_init(B, std::vector<float>(C * 3));
    std::vector<std::vector<float>> st_init(B, std::vector<float>(H * DV * DK));
    for (int b = 0; b < B; ++b) {
        for (auto& v : cs_init[b]) v = dist(rng);
        for (auto& v : st_init[b]) v = dist(rng) * 0.1f;
    }

    // Batched path
    std::vector<DevVec<float>*> dcs_b, dst_b;
    std::vector<float*> cs_ptrs_h(B), st_ptrs_h(B);
    for (int b = 0; b < B; ++b) {
        dcs_b.push_back(new DevVec<float>(C * 3));
        dst_b.push_back(new DevVec<float>(H * DV * DK));
        dcs_b[b]->upload(cs_init[b]);
        dst_b[b]->upload(st_init[b]);
        cs_ptrs_h[b] = dcs_b[b]->ptr;
        st_ptrs_h[b] = dst_b[b]->ptr;
    }
    DevVec<float*> dcs_ptrs(B), dst_ptrs(B);
    dcs_ptrs.upload(cs_ptrs_h);
    dst_ptrs.upload(st_ptrs_h);
    DevVec<float> dbq(bq.size()), dbk(bk.size()), dbv(bv.size()), dba(ba.size()), dbb(bb.size());
    DevVec<float> dbqm(bq.size()), dbkm(bk.size()), dbvm(bv.size()), dbout(B * H * DV);
    dbq.upload(bq); dbk.upload(bk); dbv.upload(bv); dba.upload(ba); dbb.upload(bb);

    CHECK_TKN(tkn_gdp_conv_silu_batch(dbq.ptr, dbk.ptr, dbv.ptr, dcs_ptrs.ptr, dcw.ptr,
                                      dbqm.ptr, dbkm.ptr, dbvm.ptr, B, c_q, c_k, c_v, stream));
    CHECK_TKN(tkn_gdp_step_batch(dbqm.ptr, dbkm.ptr, dbvm.ptr, dba.ptr, dbb.ptr, da.ptr, ddtb.ptr,
                                 dst_ptrs.ptr, dbout.ptr, B, H, DK, DV, R, 1e-6f, 0.0f, stream));
    CHECK_HIP(hipStreamSynchronize(stream));
    std::vector<float> got_bout(B * H * DV);
    dbout.download(got_bout);

    // Compare each slot b against single-slot T=1 kernel
    float max_b_out = 0.0f, max_b_st = 0.0f;
    for (int b = 0; b < B; ++b) {
        DevVec<float> sq(c_q), sk(c_k), sv(c_v), sa(H), sb(R * H), sqm(c_q), skm(c_k), svm(c_v), sout(H * DV);
        DevVec<float> scs(C * 3), sst(H * DV * DK);
        sq.upload(std::vector<float>(bq.begin() + b * c_q, bq.begin() + (b + 1) * c_q));
        sk.upload(std::vector<float>(bk.begin() + b * c_k, bk.begin() + (b + 1) * c_k));
        sv.upload(std::vector<float>(bv.begin() + b * c_v, bv.begin() + (b + 1) * c_v));
        sa.upload(std::vector<float>(ba.begin() + b * H, ba.begin() + (b + 1) * H));
        sb.upload(std::vector<float>(bb.begin() + b * R * H, bb.begin() + (b + 1) * R * H));
        scs.upload(cs_init[b]);
        sst.upload(st_init[b]);
        CHECK_TKN(tkn_gdp_conv_silu(sq.ptr, sk.ptr, sv.ptr, scs.ptr, dcw.ptr,
                                    sqm.ptr, skm.ptr, svm.ptr, 1, c_q, c_k, c_v, stream));
        CHECK_TKN(tkn_gdp_step(sqm.ptr, skm.ptr, svm.ptr, sa.ptr, sb.ptr, da.ptr, ddtb.ptr,
                               sst.ptr, sout.ptr, 1, H, DK, DV, R, 1e-6f, 0.0f, stream));
        CHECK_HIP(hipStreamSynchronize(stream));
        std::vector<float> ref_o(H * DV), ref_s(H * DV * DK), got_s(H * DV * DK);
        sout.download(ref_o);
        sst.download(ref_s);
        dst_b[b]->download(got_s);
        std::vector<float> got_o(got_bout.begin() + b * H * DV, got_bout.begin() + (b + 1) * H * DV);
        max_b_out = std::max(max_b_out, max_abs_diff(got_o, ref_o));
        max_b_st = std::max(max_b_st, max_abs_diff(got_s, ref_s));
        delete dcs_b[b];
        delete dst_b[b];
    }
    std::printf("[PASS] gdp_batch (B=%d) vs solo T=1: max_diff out=%.2e state=%.2e\n", B, max_b_out, max_b_st);
    if (max_b_out > 1e-6f || max_b_st > 1e-6f) std::exit(1);

    // Verify-window snapshot GDP (T=4) vs sequential T=1 step-by-step
    const int W = 4;
    DevVec<float> dcs_s(C * 3), dcs_snaps(W * C * 3), dst_s(H * DV * DK), dst_snaps(W * H * DV * DK);
    DevVec<float> dq_s(W * c_q), dk_s(W * c_k), dv_s(W * c_v), dout_s(W * H * DV);
    dcs_s.upload(conv_state);
    dst_s.upload(state);
    CHECK_TKN(tkn_gdp_conv_silu_snaps(dqr.ptr, dkr.ptr, dvr.ptr, dcs_s.ptr, dcs_snaps.ptr, dcw.ptr,
                                      dq_s.ptr, dk_s.ptr, dv_s.ptr, W, c_q, c_k, c_v, stream));
    CHECK_TKN(tkn_gdp_step_snaps(dq_s.ptr, dk_s.ptr, dv_s.ptr, dalpha.ptr, dbeta.ptr, da.ptr, ddtb.ptr,
                                 dst_s.ptr, dst_snaps.ptr, dout_s.ptr, W, H, DK, DV, R, 1e-6f, 0.0f, stream));
    CHECK_HIP(hipStreamSynchronize(stream));

    std::vector<float> all_cs(W * C * 3), all_st(W * H * DV * DK);
    dcs_snaps.download(all_cs);
    dst_snaps.download(all_st);

    DevVec<float> rcs(C * 3), rst(H * DV * DK), rqm(c_q), rkm(c_k), rvm(c_v), ro(H * DV);
    rcs.upload(conv_state);
    rst.upload(state);
    float max_snap_cs = 0.0f, max_snap_st = 0.0f;
    for (int t = 0; t < W; ++t) {
        CHECK_TKN(tkn_gdp_conv_silu(dqr.ptr + t * c_q, dkr.ptr + t * c_k, dvr.ptr + t * c_v,
                                    rcs.ptr, dcw.ptr, rqm.ptr, rkm.ptr, rvm.ptr, 1, c_q, c_k, c_v, stream));
        CHECK_TKN(tkn_gdp_step(rqm.ptr, rkm.ptr, rvm.ptr, dalpha.ptr + t * H, dbeta.ptr + t * R * H,
                               da.ptr, ddtb.ptr, rst.ptr, ro.ptr, 1, H, DK, DV, R, 1e-6f, 0.0f, stream));
        CHECK_HIP(hipStreamSynchronize(stream));
        std::vector<float> ref_cs_t(C * 3), ref_st_t(H * DV * DK);
        rcs.download(ref_cs_t);
        rst.download(ref_st_t);
        std::vector<float> got_cs_t(all_cs.begin() + t * C * 3, all_cs.begin() + (t + 1) * C * 3);
        std::vector<float> got_st_t(all_st.begin() + t * H * DV * DK, all_st.begin() + (t + 1) * H * DV * DK);
        max_snap_cs = std::max(max_snap_cs, max_abs_diff(got_cs_t, ref_cs_t));
        max_snap_st = std::max(max_snap_st, max_abs_diff(got_st_t, ref_st_t));
    }
    std::printf("[PASS] gdp_snaps (W=%d) vs sequential T=1: max_diff cs=%.2e state=%.2e\n",
                W, max_snap_cs, max_snap_st);
    if (max_snap_cs > 1e-6f || max_snap_st > 1e-6f) std::exit(1);

    // Chunked WY WMMA prefill (T=50 = 3x16 WY + 2 tail) vs 50 sequential T=1 steps
    {
        const int Twy = 50;
        std::vector<float> hq(Twy * H * DK), hk(Twy * R * H * DK), hv(Twy * R * H * DV);
        std::vector<float> ha(Twy * H), hb(Twy * R * H);
        for (auto& v : hq) v = dist(rng);
        for (auto& v : hk) v = dist(rng);
        for (auto& v : hv) v = dist(rng);
        for (auto& v : ha) v = dist(rng);
        for (auto& v : hb) v = dist(rng);
        DevVec<float> dq_w(hq.size()), dk_w(hk.size()), dv_w(hv.size()), da_w(ha.size()), db_w(hb.size());
        DevVec<float> dst_wy(H * DV * DK), dst_ref(H * DV * DK), do_wy(Twy * H * DV), do_ref(Twy * H * DV);
        dq_w.upload(hq); dk_w.upload(hk); dv_w.upload(hv); da_w.upload(ha); db_w.upload(hb);
        dst_wy.upload(state); dst_ref.upload(state);
        CHECK_TKN(tkn_gdp_step(dq_w.ptr, dk_w.ptr, dv_w.ptr, da_w.ptr, db_w.ptr, da.ptr, ddtb.ptr,
                               dst_wy.ptr, do_wy.ptr, Twy, H, DK, DV, R, 1e-6f, -10.0f, stream));
        for (int t = 0; t < Twy; ++t) {
            CHECK_TKN(tkn_gdp_step(dq_w.ptr + t * H * DK, dk_w.ptr + t * R * H * DK, dv_w.ptr + t * R * H * DV,
                                   da_w.ptr + t * H, db_w.ptr + t * R * H, da.ptr, ddtb.ptr,
                                   dst_ref.ptr, do_ref.ptr + t * H * DV, 1, H, DK, DV, R, 1e-6f, -10.0f, stream));
        }
        CHECK_HIP(hipStreamSynchronize(stream));
        std::vector<float> ow(do_wy.n), oref(do_ref.n), sw(dst_wy.n), sref(dst_ref.n);
        do_wy.download(ow); do_ref.download(oref); dst_wy.download(sw); dst_ref.download(sref);
        double se_o = 0, sr_o = 0, se_s = 0, sr_s = 0;
        for (size_t i = 0; i < ow.size(); ++i) { double d = ow[i] - oref[i]; se_o += d*d; sr_o += double(oref[i])*oref[i]; }
        for (size_t i = 0; i < sw.size(); ++i) { double d = sw[i] - sref[i]; se_s += d*d; sr_s += double(sref[i])*sref[i]; }
        const double ro_e = std::sqrt(se_o / std::max(1e-12, sr_o));
        const double rs_e = std::sqrt(se_s / std::max(1e-12, sr_s));
        std::printf("[PASS] gdp_wy_wmma (T=%d) vs sequential T=1: out rel_rmse=%.5f state rel_rmse=%.5f\n",
                    Twy, ro_e, rs_e);
        if (ro_e > 5e-3 || rs_e > 5e-3) std::exit(1);
    }
}

static void test_mqa_and_dsa(std::mt19937& rng, hipStream_t stream) {
    const int n_heads = 16, n_kv_heads = 1, D = 256;
    const int idx_heads = 4, idx_dim = 128, top_k = 2048;
    const int n_kv = 2500;  // > top_k so sparse DSA is exercised!
    const int T = 3;
    const int pos0 = n_kv - T;
    std::uniform_real_distribution<float> dist(-0.6f, 0.6f);

    std::vector<float> k_all(n_kv * D), v_all(n_kv * D), ik_all(n_kv * idx_dim);
    std::vector<float> ln_w(idx_dim), ln_b(idx_dim);
    std::vector<float> q(T * n_heads * D), q_idx(T * idx_heads * idx_dim), w_idx(T * idx_heads);
    for (auto& v : k_all) v = dist(rng);
    for (auto& v : v_all) v = dist(rng);
    for (auto& v : ik_all) v = dist(rng);
    for (auto& v : ln_w) v = 0.8f + 0.4f * std::fabs(dist(rng));
    for (auto& v : ln_b) v = dist(rng) * 0.1f;
    for (auto& v : q) v = dist(rng);
    for (auto& v : q_idx) v = dist(rng);
    for (auto& v : w_idx) v = 0.5f + std::fabs(dist(rng));

    DevVec<float> dk(k_all.size()), dv(v_all.size()), dik(ik_all.size());
    DevVec<float> dlnw(idx_dim), dlnb(idx_dim), dq(q.size()), dqi(q_idx.size()), dwi(w_idx.size());
    DevVec<uint16_t> dkc(n_kv * D), dvc(n_kv * D), dkic(n_kv * idx_dim);
    DevVec<float> dscores(T * n_kv), dout_dense(T * n_heads * D), dout_sparse(T * n_heads * D);
    DevVec<int32_t> dtopk(T * top_k);

    dk.upload(k_all); dv.upload(v_all); dik.upload(ik_all);
    dlnw.upload(ln_w); dlnb.upload(ln_b); dq.upload(q); dqi.upload(q_idx); dwi.upload(w_idx);

    CHECK_TKN(tkn_kv_store_f16(dk.ptr, dv.ptr, dkc.ptr, dvc.ptr, 0, n_kv, n_kv_heads, D, stream));
    CHECK_TKN(tkn_idx_store_f16(dik.ptr, dlnw.ptr, dlnb.ptr, 1e-6f, dkic.ptr, 0, n_kv, idx_dim, stream));
    const float w_scale = 1.0f / std::sqrt(float(idx_heads * idx_dim));
    CHECK_TKN(tkn_idx_scores(dqi.ptr, dkic.ptr, dwi.ptr, dscores.ptr, pos0, T, idx_heads, idx_dim, w_scale, stream));
    CHECK_TKN(tkn_idx_topk(dscores.ptr, dtopk.ptr, pos0, T, n_kv, top_k, stream));
    const float attn_scale = 1.0f / std::sqrt(float(D));
    CHECK_TKN(tkn_mqa_attn(dq.ptr, dkc.ptr, dvc.ptr, nullptr, 0, dout_dense.ptr,
                           pos0, T, n_heads, n_kv_heads, D, attn_scale, stream));
    CHECK_TKN(tkn_mqa_attn(dq.ptr, dkc.ptr, dvc.ptr, dtopk.ptr, top_k, dout_sparse.ptr,
                           pos0, T, n_heads, n_kv_heads, D, attn_scale, stream));
    CHECK_HIP(hipStreamSynchronize(stream));

    std::vector<uint16_t> kc_h(n_kv * D), vc_h(n_kv * D), kic_h(n_kv * idx_dim);
    std::vector<float> sc_h(T * n_kv), out_d_h(T * n_heads * D), out_s_h(T * n_heads * D);
    std::vector<int32_t> topk_h(T * top_k);
    dkc.download(kc_h); dvc.download(vc_h); dkic.download(kic_h);
    dscores.download(sc_h); dtopk.download(topk_h);
    dout_dense.download(out_d_h); dout_sparse.download(out_s_h);

    // Verify topk actually picks the top 2048 scores for each token t
    for (int t = 0; t < T; ++t) {
        int n_valid = pos0 + t + 1;
        std::vector<float> sorted_sc(sc_h.begin() + t * n_kv, sc_h.begin() + t * n_kv + n_valid);
        std::sort(sorted_sc.begin(), sorted_sc.end(), std::greater<float>());
        float kth = sorted_sc[top_k - 1];
        std::vector<int32_t> chosen(topk_h.begin() + t * top_k, topk_h.begin() + (t + 1) * top_k);
        std::sort(chosen.begin(), chosen.end());
        for (int j = 0; j < top_k; ++j) {
            if (chosen[j] < 0 || chosen[j] >= n_valid) {
                std::fprintf(stderr, "topk out of bounds: %d\n", chosen[j]);
                std::exit(1);
            }
            if (j > 0 && chosen[j] == chosen[j - 1]) {
                std::fprintf(stderr, "topk duplicate index: %d\n", chosen[j]);
                std::exit(1);
            }
            if (sc_h[t * n_kv + chosen[j]] < kth) {
                std::fprintf(stderr, "topk selected score %.6f < kth %.6f\n",
                             sc_h[t * n_kv + chosen[j]], kth);
                std::exit(1);
            }
        }
    }

    // Verify sparse attention output against CPU reference using the chosen topk indices
    std::vector<float> ref_s(T * n_heads * D, 0.0f);
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < n_heads; ++h) {
            double mmax = -1e30;
            std::vector<double> logits(top_k);
            for (int j = 0; j < top_k; ++j) {
                int ik = topk_h[t * top_k + j];
                double dot = 0.0;
                for (int d = 0; d < D; ++d) {
                    dot += double(q[(t * n_heads + h) * D + d]) * double(f16_bits_to_f32(kc_h[ik * D + d]));
                }
                logits[j] = dot * attn_scale;
                mmax = std::max(mmax, logits[j]);
            }
            double lsum = 0.0;
            for (int j = 0; j < top_k; ++j) {
                logits[j] = std::exp(logits[j] - mmax);
                lsum += logits[j];
            }
            for (int d = 0; d < D; ++d) {
                double acc = 0.0;
                for (int j = 0; j < top_k; ++j) {
                    int ik = topk_h[t * top_k + j];
                    acc += logits[j] * double(f16_bits_to_f32(vc_h[ik * D + d]));
                }
                ref_s[(t * n_heads + h) * D + d] = float(acc / lsum);
            }
        }
    }
    const float md_s = max_abs_diff(out_s_h, ref_s);
    std::printf("[PASS] mqa + dsa lightning indexer (n_kv=%d, top_k=%d): sparse max_abs_diff = %.2e\n",
                n_kv, top_k, md_s);
    if (md_s > 1e-4f) std::exit(1);

    // WMMA MQA + WMMA DSA indexer (T=64 >= 64, exercising k_idx_scores_wmma_q64 + k_idx_topk_11bit
    // vs scalar/host T=1 k_idx_scores_host_4x128 + k_topk_split_*<0> parity at n_kv=9000 >= 8192)
    {
        const int Tw = 64;
        const int n_kv_big = 9000;
        const int pos_w = n_kv_big - Tw;
        const float attn_scale = 1.0f / std::sqrt(float(D));
        std::vector<float> k_big(size_t(n_kv_big) * D), v_big(size_t(n_kv_big) * D), ki_big(size_t(n_kv_big) * idx_dim);
        for (auto& v : k_big) v = dist(rng);
        for (auto& v : v_big) v = dist(rng);
        for (auto& v : ki_big) v = dist(rng);
        DevVec<float> dkbf(k_big.size()), dvbf(v_big.size()), dkibf(ki_big.size());
        DevVec<uint16_t> dkbc(k_big.size()), dvbc(v_big.size()), dkibc(ki_big.size());
        dkbf.upload(k_big); dvbf.upload(v_big); dkibf.upload(ki_big);
        CHECK_TKN(tkn_kv_store_f16(dkbf.ptr, dvbf.ptr, dkbc.ptr, dvbc.ptr, 0, n_kv_big, n_kv_heads, D, stream));
        CHECK_TKN(tkn_idx_store_f16(dkibf.ptr, nullptr, nullptr, 1e-5f, dkibc.ptr, 0, n_kv_big, idx_dim, stream));
        std::vector<float> qw(Tw * n_heads * D), qiw(Tw * idx_heads * idx_dim), wiw(Tw * idx_heads);
        for (auto& v : qw) v = dist(rng);
        for (auto& v : qiw) v = dist(rng);
        for (auto& v : wiw) v = 0.5f + std::fabs(dist(rng));
        DevVec<float> dqw(qw.size()), dqiw(qiw.size()), dwiw(wiw.size());
        DevVec<float> dscw(size_t(Tw) * n_kv_big), dow(Tw * n_heads * D);
        DevVec<int32_t> dtw(Tw * top_k);
        dqw.upload(qw); dqiw.upload(qiw); dwiw.upload(wiw);
        CHECK_TKN(tkn_idx_scores(dqiw.ptr, dkibc.ptr, dwiw.ptr, dscw.ptr, pos_w, Tw, idx_heads, idx_dim, w_scale, stream));
        CHECK_TKN(tkn_idx_topk(dscw.ptr, dtw.ptr, pos_w, Tw, n_kv_big, top_k, stream));
        CHECK_TKN(tkn_mqa_attn(dqw.ptr, dkbc.ptr, dvbc.ptr, dtw.ptr, top_k, dow.ptr, pos_w, Tw, n_heads, n_kv_heads, D, attn_scale, stream));
        const int tt = 47;
        DevVec<float> dsc1(n_kv_big), do1(n_heads * D);
        DevVec<int32_t> dt1(top_k);
        CHECK_TKN(tkn_idx_scores(dqiw.ptr + tt * idx_heads * idx_dim, dkibc.ptr, dwiw.ptr + tt * idx_heads,
                                 dsc1.ptr, pos_w + tt, 1, idx_heads, idx_dim, w_scale, stream));
        CHECK_TKN(tkn_idx_topk(dsc1.ptr, dt1.ptr, pos_w + tt, 1, pos_w + tt + 1, top_k, stream));
        CHECK_TKN(tkn_mqa_attn(dqw.ptr + tt * n_heads * D, dkbc.ptr, dvbc.ptr, dt1.ptr, top_k,
                               do1.ptr, pos_w + tt, 1, n_heads, n_kv_heads, D, attn_scale, stream));
        CHECK_HIP(hipStreamSynchronize(stream));
        std::vector<float> ho_w(n_heads * D), ho_1(n_heads * D);
        CHECK_HIP(hipMemcpy(ho_w.data(), dow.ptr + tt * n_heads * D, ho_w.size() * 4, hipMemcpyDeviceToHost));
        do1.download(ho_1);
        const float md = max_abs_diff(ho_w, ho_1);
        std::printf("[PASS] mqa + dsa WMMA q64 + 11-bit topk (T=%d, n_kv=%d) vs T=1 split-K: max_abs_diff = %.2e\n", Tw, n_kv_big, md);
        if (md > 3e-3f) std::exit(1);
    }
    // 6. Verify sparse DSA pos_d kernels inside an actual HIP graph launch across pos0 = 2048, 3072, 4000!
    {
        const int Tw = 4;
        const int cap = 16384;
        const int top_k = 2048;
        const int n_heads = 16;
        const int D = 256;
        const int IH = 4;
        const int ID = 128;
        std::vector<float> hq(size_t(Tw) * n_heads * D), hqi(size_t(Tw) * IH * ID), hwi(size_t(Tw) * IH);
        std::vector<float> hk(size_t(cap) * D), hv(size_t(cap) * D), hki(size_t(cap) * ID);
        for (auto& v : hq) v = dist(rng);
        for (auto& v : hqi) v = dist(rng);
        for (auto& v : hwi) v = 0.5f + 0.5f * dist(rng);
        for (auto& v : hk) v = dist(rng);
        for (auto& v : hv) v = dist(rng);
        for (auto& v : hki) v = dist(rng);

        DevVec<float> dq(hq.size()), dqi(hqi.size()), dwi(hwi.size()), dkf(hk.size()), dvf(hv.size()), dkif(hki.size());
        DevVec<uint16_t> dkc(size_t(cap) * D), dvc(size_t(cap) * D), dkic(size_t(cap) * ID);
        DevVec<float> dsc_ref(size_t(Tw) * cap), dsc_g(size_t(Tw) * cap);
        DevVec<int32_t> dtk_ref(size_t(Tw) * top_k), dtk_g(size_t(Tw) * top_k), dpos(1);
        DevVec<float> do_ref(size_t(Tw) * n_heads * D), do_g(size_t(Tw) * n_heads * D);
        dq.upload(hq); dqi.upload(hqi); dwi.upload(hwi);
        dkf.upload(hk); dvf.upload(hv); dkif.upload(hki);
        CHECK_TKN(tkn_kv_store_f16(dkf.ptr, dvf.ptr, dkc.ptr, dvc.ptr, 0, cap, 1, D, stream));
        CHECK_TKN(tkn_idx_store_f16(dkif.ptr, nullptr, nullptr, 1e-5f, dkic.ptr, 0, cap, ID, stream));
        CHECK_TKN(tkn_graph_prepare(160, 256));
        CHECK_HIP(hipStreamSynchronize(stream));

        const float scale = 1.0f / std::sqrt(float(D));
        const float w_scale = 1.0f / std::sqrt(float(IH * ID));

        // Capture ONE HIP graph for sparse DSA pos_d
        hipGraph_t gr = nullptr;
        hipGraphExec_t exec = nullptr;
        CHECK_HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
        CHECK_TKN(tkn_idx_scores_posd(dqi.ptr, dkic.ptr, dwi.ptr, dsc_g.ptr, dpos.ptr, Tw, cap, IH, ID, w_scale, stream));
        CHECK_TKN(tkn_idx_topk_posd(dsc_g.ptr, dtk_g.ptr, dpos.ptr, Tw, cap, top_k, stream));
        CHECK_TKN(tkn_mqa_attn_sparse_posd(dq.ptr, dkc.ptr, dvc.ptr, dtk_g.ptr, top_k, do_g.ptr, dpos.ptr, Tw, n_heads, 1, D, scale, stream));
        CHECK_HIP(hipStreamEndCapture(stream, &gr));
        CHECK_HIP(hipGraphInstantiate(&exec, gr, nullptr, nullptr, 0));
        CHECK_HIP(hipGraphDestroy(gr));

        for (int pos0 : {2048, 8192, 16000}) {
            CHECK_HIP(hipMemcpyAsync(dpos.ptr, &pos0, 4, hipMemcpyHostToDevice, stream));
            CHECK_HIP(hipGraphLaunch(exec, stream));
            CHECK_TKN(tkn_idx_scores(dqi.ptr, dkic.ptr, dwi.ptr, dsc_ref.ptr, pos0, Tw, IH, ID, w_scale, stream));
            CHECK_TKN(tkn_idx_topk(dsc_ref.ptr, dtk_ref.ptr, pos0, Tw, pos0 + Tw, top_k, stream));
            CHECK_TKN(tkn_mqa_attn(dq.ptr, dkc.ptr, dvc.ptr, dtk_ref.ptr, top_k, do_ref.ptr, pos0, Tw, n_heads, 1, D, scale, stream));
            CHECK_HIP(hipStreamSynchronize(stream));
            // 1. Exact score parity between pos_d graph and eager tkn_idx_scores
            std::vector<float> hsg(size_t(Tw) * cap), hsr(size_t(Tw) * (pos0 + Tw));
            dsc_g.download(hsg);
            CHECK_HIP(hipMemcpy(hsr.data(), dsc_ref.ptr, hsr.size() * 4, hipMemcpyDeviceToHost));
            float sc_md = 0.0f;
            for (int t = 0; t < Tw; ++t) {
                for (int ik = 0; ik <= pos0 + t; ++ik) {
                    sc_md = std::max(sc_md, std::fabs(hsg[size_t(t) * cap + ik] - hsr[size_t(t) * (pos0 + Tw) + ik]));
                }
            }
            // 2. Exact sparse MQA parity when given the same top-K index set (avoids random tie-break on 0-score keys)
            CHECK_TKN(tkn_mqa_attn_sparse_posd(dq.ptr, dkc.ptr, dvc.ptr, dtk_ref.ptr, top_k, do_g.ptr, dpos.ptr, Tw, n_heads, 1, D, scale, stream));
            CHECK_HIP(hipStreamSynchronize(stream));
            std::vector<float> hg(do_g.n), hr(do_ref.n);
            do_g.download(hg);
            do_ref.download(hr);
            const float md = max_abs_diff(hg, hr);
            // 3. Verify graph-produced topk_idx has top_k valid in-bounds indices
            std::vector<int32_t> htk(dtk_g.n);
            dtk_g.download(htk);
            for (int t = 0; t < Tw; ++t) {
                for (int j = 0; j < top_k; ++j) {
                    const int32_t ik = htk[size_t(t) * top_k + j];
                    if (ik < 0 || ik > pos0 + t) {
                        std::fprintf(stderr, "sparse DSA pos_d invalid topk index %d at pos0=%d t=%d\n", ik, pos0, t);
                        std::exit(1);
                    }
                }
            }
            std::printf("[PASS] sparse DSA pos_d HIP graph (T=%d, pos0=%d, top_k=%d): scores_diff=%.2e attn_diff=%.2e\n", Tw, pos0, top_k, sc_md, md);
            if (sc_md > 1e-5f || md > 1e-5f) std::exit(1);
        }
        CHECK_HIP(hipGraphExecDestroy(exec));
    }
}

// Naive orthonormal FWHT-256 reference (H/16, self-inverse) for verifying stored rotated rows.
static void fwht256_ref(const float* x, float* y) {
    for (int i = 0; i < 256; ++i) {
        double acc = 0.0;
        for (int j = 0; j < 256; ++j) {
            const int par = __builtin_popcount(static_cast<unsigned>(i & j)) & 1;
            acc += par ? -double(x[j]) : double(x[j]);
        }
        y[i] = static_cast<float>(acc / 16.0);
    }
}

// Quantized KV formats (TKN_KV_INT8 / Q4_0 / K8V4): store byte-exactness across pos sources,
// attention parity vs the F16 path, and CPU-side round-trip of stored rows (int8 dequant +
// Hadamard un-rotation) against the original K/V.
static void test_kv_quant_formats(std::mt19937& rng, hipStream_t stream) {
    const int n_heads = 16, D = 256;
    const int top_k = 2048;
    const int n_kv = 2500;  // > top_k so sparse DSA is exercised!
    const int T = 3;
    const int pos0 = n_kv - T;
    std::uniform_real_distribution<float> dist(-0.6f, 0.6f);

    std::vector<float> k_all(n_kv * D), v_all(n_kv * D), q(T * n_heads * D);
    for (auto& v : k_all) v = dist(rng);
    for (auto& v : v_all) v = dist(rng);
    for (auto& v : q) v = dist(rng);

    DevVec<float> dk(k_all.size()), dv(v_all.size()), dq(q.size());
    dk.upload(k_all); dv.upload(v_all); dq.upload(q);
    const float attn_scale = 1.0f / std::sqrt(float(D));

    // Deterministic sparse topk list (last min(n_valid, top_k) positions), identical for all formats.
    std::vector<int32_t> topk(T * top_k, -1);
    for (int t = 0; t < T; ++t) {
        const int n_valid = pos0 + t + 1;
        const int cnt = std::min(n_valid, top_k);
        for (int j = 0; j < cnt; ++j) topk[t * top_k + j] = n_valid - cnt + j;
    }
    DevVec<int32_t> dtopk(topk.size());
    dtopk.upload(topk);

    // F16 baseline (dense + sparse) and a device pos_d = [pos0].
    DevVec<uint16_t> dkc(n_kv * D), dvc(n_kv * D);
    CHECK_TKN(tkn_kv_store_f16(dk.ptr, dv.ptr, dkc.ptr, dvc.ptr, 0, n_kv, 1, D, stream));
    DevVec<float> base_d(T * n_heads * D), base_s(T * n_heads * D);
    CHECK_TKN(tkn_mqa_attn(dq.ptr, dkc.ptr, dvc.ptr, nullptr, 0, base_d.ptr,
                           pos0, T, n_heads, 1, D, attn_scale, stream));
    CHECK_TKN(tkn_mqa_attn(dq.ptr, dkc.ptr, dvc.ptr, dtopk.ptr, top_k, base_s.ptr,
                           pos0, T, n_heads, 1, D, attn_scale, stream));

    std::vector<int32_t> hpos0 = {0}, hpos = {pos0};
    DevVec<int32_t> dpos0(1), dpos(1);
    dpos0.upload(hpos0);
    dpos.upload(hpos);

    tkn_slot_view_t* d_view = nullptr;
    CHECK_HIP(hipMalloc(&d_view, sizeof(tkn_slot_view_t)));

    struct FmtCase {
        int fmt;
        const char* name;
        int k_rb, v_rb;
        float tol_attn;
        float tol_rt;
        bool k_rot, v_rot;
    };
    const FmtCase cases[] = {
        {TKN_KV_INT8, "int8", 264, 264, 0.002f, 0.01f, false, false},
        {TKN_KV_Q4_0, "q4_0", 144, 144, 0.02f, 0.15f, true, true},
        {TKN_KV_K8V4, "k8v4", 264, 144, 0.02f, 0.15f, false, true},
    };

    for (const auto& c : cases) {
        DevVec<uint8_t> dkc(size_t(n_kv) * c.k_rb), dvc(size_t(n_kv) * c.v_rb);
        CHECK_TKN(tkn_kv_store_fmt(dk.ptr, dv.ptr, dkc.ptr, dvc.ptr, 0, n_kv, 1, D, c.fmt, stream));

        // pos_d store must produce byte-identical rows.
        DevVec<uint8_t> dkc2(dkc.n), dvc2(dvc.n);
        CHECK_TKN(tkn_kv_store_fmt_posd(dk.ptr, dv.ptr, dkc2.ptr, dvc2.ptr, dpos0.ptr,
                                        n_kv, 1, D, c.fmt, stream));
        std::vector<uint8_t> b1(dkc.n), b2(dkc2.n), b3(dvc.n), b4(dvc2.n);
        dkc.download(b1); dkc2.download(b2); dvc.download(b3); dvc2.download(b4);
        if (b1 != b2 || b3 != b4) {
            for (size_t z = 0; z < std::max({b1.size(), b2.size()}); ++z) {
                if (b1[z] != b2[z]) {
                    std::fprintf(stderr, "%s: K pos_d store differs at byte %zu (row %zu off %zu): host=%02x posd=%02x\n",
                                 c.name, z, z / size_t(c.k_rb), z % size_t(c.k_rb), b1[z], b2[z]);
                    break;
                }
            }
            for (size_t z = 0; z < std::max({b3.size(), b4.size()}); ++z) {
                if (b3[z] != b4[z]) {
                    std::fprintf(stderr, "%s: V pos_d store differs at byte %zu (row %zu off %zu): host=%02x posd=%02x\n",
                                 c.name, z, z / size_t(c.v_rb), z % size_t(c.v_rb), b3[z], b4[z]);
                    break;
                }
            }
            std::fprintf(stderr, "%s: pos_d store differs from host store\n", c.name);
            std::exit(1);
        }

        // Attention: host / pos_d / view variants vs the F16 baseline.
        DevVec<float> out_hd(T * n_heads * D), out_sd(T * n_heads * D);
        DevVec<float> out_pd(T * n_heads * D), out_ps(T * n_heads * D);
        DevVec<float> out_vd(T * n_heads * D), out_vs(T * n_heads * D);
        CHECK_TKN(tkn_mqa_attn_fmt(dq.ptr, dkc.ptr, dvc.ptr, nullptr, 0, out_hd.ptr,
                                   pos0, T, n_heads, 1, D, attn_scale, c.fmt, stream));
        CHECK_TKN(tkn_mqa_attn_fmt(dq.ptr, dkc.ptr, dvc.ptr, dtopk.ptr, top_k, out_sd.ptr,
                                   pos0, T, n_heads, 1, D, attn_scale, c.fmt, stream));
        CHECK_TKN(tkn_mqa_attn_fmt_posd(dq.ptr, dkc.ptr, dvc.ptr, out_pd.ptr, dpos.ptr,
                                        T, n_heads, 1, D, attn_scale, c.fmt, stream));
        CHECK_TKN(tkn_mqa_attn_sparse_fmt_posd(dq.ptr, dkc.ptr, dvc.ptr, dtopk.ptr, top_k,
                                               out_ps.ptr, dpos.ptr, T, n_heads, 1, D,
                                               attn_scale, c.fmt, stream));
        tkn_slot_view_t hv{};
        hv.mqa_k[0] = dkc.ptr;
        hv.mqa_v[0] = dvc.ptr;
        hv.pos = pos0;
        CHECK_HIP(hipMemcpy(d_view, &hv, sizeof(hv), hipMemcpyHostToDevice));
        CHECK_TKN(tkn_mqa_attn_fmt_view(dq.ptr, d_view, 0, out_vd.ptr,
                                        T, n_heads, 1, D, attn_scale, c.fmt, stream));
        CHECK_TKN(tkn_mqa_attn_sparse_fmt_view(dq.ptr, d_view, 0, dtopk.ptr, top_k, out_vs.ptr,
                                               T, n_heads, 1, D, attn_scale, c.fmt, stream));
        std::vector<float> hd(out_hd.n), sd(out_sd.n), pd(out_pd.n), ps(out_ps.n);
        std::vector<float> vd(out_vd.n), vs(out_vs.n), bd(base_d.n), bs(base_s.n);
        out_hd.download(hd); out_sd.download(sd); out_pd.download(pd); out_ps.download(ps);
        out_vd.download(vd); out_vs.download(vs); base_d.download(bd); base_s.download(bs);

        const float md_hd = max_abs_diff(hd, bd), md_sd = max_abs_diff(sd, bs);
        const float cross = std::max({max_abs_diff(pd, hd), max_abs_diff(ps, sd),
                                      max_abs_diff(vd, hd), max_abs_diff(vs, sd)});
        std::printf("[PASS] kv %s attention vs f16 (n_kv=%d): dense max_abs_diff=%.2e sparse=%.2e posd/view cross=%.2e\n",
                    c.name, n_kv, md_hd, md_sd, cross);
        if (md_hd > c.tol_attn || md_sd > c.tol_attn || cross > 1e-6f) std::exit(1);

        // CPU round-trip of stored rows: int8 dequant / Hadamard un-rotation vs the originals.
        auto check_row = [&](const std::vector<uint8_t>& buf, int row_bytes, bool rotated,
                             const std::vector<float>& orig, const char* what) {
            double worst = 0.0;
            for (int row : {0, n_kv / 2, n_kv - 1}) {
                const uint8_t* r = buf.data() + size_t(row) * row_bytes;
                std::vector<float> rec(D);
                if (!rotated) {
                    for (int g = 0; g < 4; ++g) {
                        uint16_t sb;
                        std::memcpy(&sb, r + 2 * g, sizeof(sb));
                        const float s = f16_bits_to_f32(sb);
                        // scale must equal f16(absmax/127) of the ORIGINAL block (qwen4 convention)
                        float amax = 0.0f;
                        for (int d = g * 64; d < (g + 1) * 64; ++d) {
                            amax = std::max(amax, std::fabs(orig[size_t(row) * D + d]));
                        }
                        if (f32_to_f16_bits(amax / 127.0f) != sb) {
                            std::fprintf(stderr, "%s row %d block %d: scale bits mismatch\n", what, row, g);
                            std::exit(1);
                        }
                        for (int d = g * 64; d < (g + 1) * 64; ++d) {
                            const float code = static_cast<float>(
                                static_cast<int8_t>(r[8 + d]));
                            rec[d] = s * code;
                            worst = std::max(worst, double(std::fabs(rec[d] - orig[size_t(row) * D + d])));
                        }
                    }
                } else {
                    std::vector<float> rot(D);
                    for (int b = 0; b < 8; ++b) {
                        uint16_t db;
                        std::memcpy(&db, r + 18 * b, sizeof(db));
                        const float dsc = f16_bits_to_f32(db);
                        for (int e = 0; e < 32; ++e) {
                            const uint8_t byte = r[18 * b + 2 + (e & 15)];
                            const int nib = (e < 16) ? (byte & 0xF) : (byte >> 4);
                            rot[b * 32 + e] = dsc * static_cast<float>(nib - 8);
                        }
                    }
                    fwht256_ref(rot.data(), rec.data());
                    for (int d = 0; d < D; ++d) {
                        worst = std::max(worst, double(std::fabs(rec[d] - orig[size_t(row) * D + d])));
                    }
                }
            }
            return float(worst);
        };
        const float e_k = check_row(b1, c.k_rb, c.k_rot, k_all, c.name);
        const float e_v = check_row(b3, c.v_rb, c.v_rot, v_all, c.name);
        std::printf("[PASS] kv %s row round-trip: K max_abs_err=%.2e V max_abs_err=%.2e\n",
                    c.name, e_k, e_v);
        if (e_k > c.tol_rt || e_v > c.tol_rt) std::exit(1);
    }

    CHECK_HIP(hipFree(d_view));
}

static void test_bf16_x_linear(std::mt19937& rng, hipStream_t stream) {
    const int T = 1024, n_in = 3072, n_out = 4096;
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<float> hw(size_t(n_out) * n_in), hx(size_t(T) * n_in);
    for (auto& v : hw) v = dist(rng);
    for (auto& v : hx) v = dist(rng);

    std::vector<block_q8_0> hq8(size_t(n_out) * (n_in / 32));
    for (int r = 0; r < n_out; ++r) {
        for (int b = 0; b < n_in / 32; ++b) {
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(hw[size_t(r) * n_in + b * 32 + j]));
            const float d = amax / 127.0f;
            const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            block_q8_0 blk{};
            blk.d = __float2half(d);
            for (int j = 0; j < 32; ++j) {
                int q = int(std::lround(hw[size_t(r) * n_in + b * 32 + j] * inv));
                blk.qs[j] = int8_t(std::max(-127, std::min(127, q)));
            }
            hq8[size_t(r) * (n_in / 32) + b] = blk;
        }
    }

    DevVec<block_q8_0> dw(hq8.size());
    DevVec<float> dx(hx.size()), dy_ref(size_t(T) * n_out), dy_bf(size_t(T) * n_out);
    DevVec<uint8_t> dx_q8(size_t(T) * (n_in / 32) * 36);
    DevVec<uint16_t> dx_bf(size_t(T) * n_in);
    dw.upload(hq8);
    dx.upload(hx);

    const int prev_pf_i8 = tkn_get_prefill_i8();
    const int prev_pf_i4 = tkn_get_prefill_i4();
    tkn_set_prefill_i8(0);
    tkn_set_prefill_i4(0);
    CHECK_TKN(tkn_quantize_q8_1(dx.ptr, dx_q8.ptr, T, n_in, stream));
    CHECK_TKN(tkn_linear_q8(TKN_QTYPE_Q8_0, dw.ptr, n_out, dx_q8.ptr, dy_ref.ptr, n_in, n_out, T, stream));
    CHECK_TKN(tkn_dequant_q8_1_to_bf16(dx_q8.ptr, dx_bf.ptr, T, n_in, stream));
    CHECK_TKN(tkn_linear_bf16_x(TKN_QTYPE_Q8_0, dw.ptr, n_out, dx_bf.ptr, dy_bf.ptr, n_in, n_out, T, stream));
    CHECK_HIP(hipStreamSynchronize(stream));
    tkn_set_prefill_i8(prev_pf_i8);
    tkn_set_prefill_i4(prev_pf_i4);

    std::vector<float> hr(dy_ref.n), hb(dy_bf.n);
    dy_ref.download(hr);
    dy_bf.download(hb);
    const float md = max_abs_diff(hr, hb);

    hipEvent_t e0, e1;
    CHECK_HIP(hipEventCreate(&e0));
    CHECK_HIP(hipEventCreate(&e1));
    for (int i = 0; i < 3; ++i)
        CHECK_TKN(tkn_linear_bf16_x(TKN_QTYPE_Q8_0, dw.ptr, n_out, dx_bf.ptr, dy_bf.ptr, n_in, n_out, T, stream));
    CHECK_HIP(hipEventRecord(e0, stream));
    for (int i = 0; i < 10; ++i)
        CHECK_TKN(tkn_linear_bf16_x(TKN_QTYPE_Q8_0, dw.ptr, n_out, dx_bf.ptr, dy_bf.ptr, n_in, n_out, T, stream));
    CHECK_HIP(hipEventRecord(e1, stream));
    CHECK_HIP(hipEventSynchronize(e1));
    float ms = 0.0f;
    CHECK_HIP(hipEventElapsedTime(&ms, e0, e1));
    CHECK_HIP(hipEventDestroy(e0));
    CHECK_HIP(hipEventDestroy(e1));
    std::printf("[PASS] tkn_linear_bf16_x (T=%d, %dx%d): max_abs_diff = %.2e, %.3f ms/call (out_f32=%s)\n",
                T, n_out, n_in, md, ms / 10.0f, std::getenv("TALUS_BF16_OUT_F32") ? std::getenv("TALUS_BF16_OUT_F32") : "0");
    if (md > 5e-2f) std::exit(1);
}

static void test_prefill_i8_linear(std::mt19937& rng, hipStream_t stream) {
    const int prev_pf_i8 = tkn_get_prefill_i8();
    const int prev_pf_i4 = tkn_get_prefill_i4();
    tkn_set_prefill_i4(0);
    // 1. Edge-case parity (non-multiple-of-128 T=130, n_out=260) across Q8_0, Q4_0, Q5_0, Q6_0 vs CPU exact dot
    {
        const int T = 130, n_in = 320, n_out = 260;
        const int nb = n_in / 32;
        std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
        std::vector<float> hw(size_t(n_out) * n_in), hx(size_t(T) * n_in);
        for (auto& v : hw) v = dist(rng);
        for (auto& v : hx) v = dist(rng);

        std::vector<block_q8_0> hq8(size_t(n_out) * nb);
        for (int r = 0; r < n_out; ++r) {
            for (int b = 0; b < nb; ++b) {
                float amax = 0.0f;
                for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(hw[size_t(r) * n_in + b * 32 + j]));
                const float d = amax / 127.0f;
                const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                block_q8_0 blk{};
                blk.d = f32_to_f16_bits(d);
                for (int j = 0; j < 32; ++j) {
                    int q = int(std::lround(hw[size_t(r) * n_in + b * 32 + j] * inv));
                    blk.qs[j] = int8_t(std::max(-127, std::min(127, q)));
                }
                hq8[size_t(r) * nb + b] = blk;
            }
        }

        DevVec<block_q8_0> dw_q8(hq8.size());
        DevVec<float> dx(hx.size()), dy_ref(size_t(T) * n_out), dy_i8(size_t(T) * n_out);
        DevVec<uint8_t> dx_q8(size_t(T) * nb * 36);
        dw_q8.upload(hq8);
        dx.upload(hx);
        CHECK_TKN(tkn_quantize_q8_1(dx.ptr, dx_q8.ptr, T, n_in, stream));

        // Compare i8 prefill against BF16 prefill (and for Q8_0 against T=1 exact sudot4 slices)
        const int qtypes[4] = {TKN_QTYPE_Q8_0, TKN_QTYPE_Q4_0, TKN_QTYPE_Q5_0, TKN_QTYPE_Q6_0};
        const char* qnames[4] = {"Q8_0", "Q4_0", "Q5_0", "Q6_0"};
        const size_t blk_bytes[4] = {34, 18, 22, 26};
        for (int qi = 0; qi < 4; ++qi) {
            DevVec<uint8_t> dw_q(size_t(n_out) * nb * blk_bytes[qi]);
            const void* w_ptr = dw_q8.ptr;
            if (qtypes[qi] != TKN_QTYPE_Q8_0) {
                CHECK_TKN(tkn_requant_q8_0(dw_q8.ptr, dw_q.ptr, qtypes[qi], n_out, n_in, stream));
                w_ptr = dw_q.ptr;
            }
            // Reference: run in chunks of 16 via exact sudot4 matvec (T < 32 avoids BF16/WMMA)
            tkn_set_prefill_i8(0);
            for (int t0 = 0; t0 < T; t0 += 16) {
                const int tc = std::min(16, T - t0);
                CHECK_TKN(tkn_linear_q8(qtypes[qi], w_ptr, n_out,
                                        dx_q8.ptr + size_t(t0) * nb * 36,
                                        dy_ref.ptr + size_t(t0) * n_out,
                                        n_in, n_out, tc, stream));
            }
            tkn_set_prefill_i8(1);
            CHECK_TKN(tkn_linear_q8(qtypes[qi], w_ptr, n_out, dx_q8.ptr, dy_i8.ptr,
                                    n_in, n_out, T, stream));
            CHECK_HIP(hipStreamSynchronize(stream));
            std::vector<float> hr(dy_ref.n), hi(dy_i8.n);
            dy_ref.download(hr);
            dy_i8.download(hi);
            const float md = max_abs_diff(hr, hi);
            const float tol = (qtypes[qi] == TKN_QTYPE_Q8_0) ? 5e-5f : 1e-2f;
            std::printf("[PASS] prefill_i8 %s (T=%d, %dx%d): max_abs_diff(vs sudot4) = %.2e\n",
                        qnames[qi], T, n_out, n_in, md);
            if (md > tol) {
                std::fprintf(stderr, "prefill_i8 %s parity failed: md=%.3e\n", qnames[qi], md);
                std::exit(1);
            }
        }
    }

    // 2. Throughput benchmark at NemoChonk prefill shape (T=2048, 6144x3072 GDP wq/wk)
    {
        const int T = 2048, n_in = 3072, n_out = 6144;
        const int nb = n_in / 32;
        DevVec<uint8_t> dw_q8(size_t(n_out) * nb * 34);
        DevVec<uint8_t> dw_q4(size_t(n_out) * nb * 18);
        DevVec<uint8_t> dx_q8(size_t(T) * nb * 36);
        DevVec<uint16_t> dx_bf(size_t(T) * n_in);
        DevVec<float> dy(size_t(T) * n_out);
        CHECK_HIP(hipMemset(dw_q8.ptr, 1, dw_q8.n));
        CHECK_HIP(hipMemset(dx_q8.ptr, 1, dx_q8.n));
        CHECK_TKN(tkn_requant_q8_0(dw_q8.ptr, dw_q4.ptr, TKN_QTYPE_Q4_0, n_out, n_in, stream));
        CHECK_TKN(tkn_dequant_q8_1_to_bf16(dx_q8.ptr, dx_bf.ptr, T, n_in, stream));

        hipEvent_t e0, e1;
        CHECK_HIP(hipEventCreate(&e0));
        CHECK_HIP(hipEventCreate(&e1));

        auto bench_fn = [&](auto fn) -> float {
            for (int i = 0; i < 3; ++i) fn();
            CHECK_HIP(hipEventRecord(e0, stream));
            for (int i = 0; i < 10; ++i) fn();
            CHECK_HIP(hipEventRecord(e1, stream));
            CHECK_HIP(hipEventSynchronize(e1));
            float ms = 0.0f;
            CHECK_HIP(hipEventElapsedTime(&ms, e0, e1));
            return ms / 10.0f;
        };

        tkn_set_prefill_i8(0);
        const float ms_bf16 = bench_fn([&]() {
            CHECK_TKN(tkn_linear_bf16_x(TKN_QTYPE_Q8_0, dw_q8.ptr, n_out, dx_bf.ptr, dy.ptr, n_in, n_out, T, stream));
        });
        tkn_set_prefill_i8(1);
        const float ms_i8_q8 = bench_fn([&]() {
            CHECK_TKN(tkn_linear_q8(TKN_QTYPE_Q8_0, dw_q8.ptr, n_out, dx_q8.ptr, dy.ptr, n_in, n_out, T, stream));
        });
        const float ms_i8_q4 = bench_fn([&]() {
            CHECK_TKN(tkn_linear_q8(TKN_QTYPE_Q4_0, dw_q4.ptr, n_out, dx_q8.ptr, dy.ptr, n_in, n_out, T, stream));
        });
        tkn_set_prefill_i8(2);
        const float ms_bflds_q8 = bench_fn([&]() {
            CHECK_TKN(tkn_linear_q8(TKN_QTYPE_Q8_0, dw_q8.ptr, n_out, dx_q8.ptr, dy.ptr, n_in, n_out, T, stream));
        });
        tkn_set_prefill_i8(3);
        const float ms_f16lds_q8 = bench_fn([&]() {
            CHECK_TKN(tkn_linear_q8(TKN_QTYPE_Q8_0, dw_q8.ptr, n_out, dx_q8.ptr, dy.ptr, n_in, n_out, T, stream));
        });
        const float ms_f16lds_q4 = bench_fn([&]() {
            CHECK_TKN(tkn_linear_q8(TKN_QTYPE_Q4_0, dw_q4.ptr, n_out, dx_q8.ptr, dy.ptr, n_in, n_out, T, stream));
        });
        tkn_set_prefill_i8(0);
        tkn_set_prefill_i4(1);
        const float ms_i4_q8 = bench_fn([&]() {
            CHECK_TKN(tkn_linear_q8(TKN_QTYPE_Q8_0, dw_q8.ptr, n_out, dx_q8.ptr, dy.ptr, n_in, n_out, T, stream));
        });
        const float ms_i4_q4 = bench_fn([&]() {
            CHECK_TKN(tkn_linear_q8(TKN_QTYPE_Q4_0, dw_q4.ptr, n_out, dx_q8.ptr, dy.ptr, n_in, n_out, T, stream));
        });

        CHECK_HIP(hipEventDestroy(e0));
        CHECK_HIP(hipEventDestroy(e1));
        const double gops = 2.0 * double(T) * double(n_out) * double(n_in) * 1e-9;
        std::printf("[PASS] prefill_i8/i4 bench (T=%d, %dx%d): bf16_x=%.3f ms (%.1f TF) | i8_q8=%.3f ms (%.1f TOPS) | i8_q4=%.3f ms (%.1f TOPS) | bf16lds_q8=%.3f ms (%.1f TF, %.2fx) | f16lds_q8=%.3f ms (%.1f TF, %.2fx) | f16lds_q4=%.3f ms (%.1f TF, %.2fx) | i4_q8=%.3f ms (%.1f TOPS)\n",
                    T, n_out, n_in,
                    ms_bf16, gops / ms_bf16,
                    ms_i8_q8, gops / ms_i8_q8,
                    ms_i8_q4, gops / ms_i8_q4,
                    ms_bflds_q8, gops / ms_bflds_q8, ms_bf16 / ms_bflds_q8,
                    ms_f16lds_q8, gops / ms_f16lds_q8, ms_bf16 / ms_f16lds_q8,
                    ms_f16lds_q4, gops / ms_f16lds_q4, ms_bf16 / ms_f16lds_q4,
                    ms_i4_q8, gops / ms_i4_q8);
    }

    // 3. W4A4 (iu4 WMMA) accuracy check on non-multiple-of-128 shape (T=130, 260x512) across Q8_0/Q4_0/Q5_0/Q6_0
    {
        const int T = 130, n_in = 512, n_out = 260;
        const int nb = n_in / 32;
        std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
        std::vector<float> hw(size_t(n_out) * n_in), hx(size_t(T) * n_in);
        for (auto& v : hw) v = dist(rng);
        for (auto& v : hx) v = dist(rng);

        std::vector<block_q8_0> hq8(size_t(n_out) * nb);
        for (int r = 0; r < n_out; ++r) {
            for (int b = 0; b < nb; ++b) {
                float amax = 0.0f;
                for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(hw[size_t(r) * n_in + b * 32 + j]));
                const float d = amax / 127.0f;
                const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                block_q8_0 blk{};
                blk.d = f32_to_f16_bits(d);
                for (int j = 0; j < 32; ++j) {
                    int q = int(std::lround(hw[size_t(r) * n_in + b * 32 + j] * inv));
                    blk.qs[j] = int8_t(std::max(-127, std::min(127, q)));
                }
                hq8[size_t(r) * nb + b] = blk;
            }
        }

        DevVec<block_q8_0> dw_q8(hq8.size());
        DevVec<float> dx(hx.size()), dy_ref(size_t(T) * n_out), dy_i4(size_t(T) * n_out);
        DevVec<uint8_t> dx_q8(size_t(T) * nb * 36);
        dw_q8.upload(hq8);
        dx.upload(hx);
        CHECK_TKN(tkn_quantize_q8_1(dx.ptr, dx_q8.ptr, T, n_in, stream));

        const int qtypes[4] = {TKN_QTYPE_Q8_0, TKN_QTYPE_Q4_0, TKN_QTYPE_Q5_0, TKN_QTYPE_Q6_0};
        const char* qnames[4] = {"Q8_0", "Q4_0", "Q5_0", "Q6_0"};
        const size_t blk_bytes[4] = {34, 18, 22, 26};
        for (int qi = 0; qi < 4; ++qi) {
            DevVec<uint8_t> dw_q(size_t(n_out) * nb * blk_bytes[qi]);
            const void* w_ptr = dw_q8.ptr;
            if (qtypes[qi] != TKN_QTYPE_Q8_0) {
                CHECK_TKN(tkn_requant_q8_0(dw_q8.ptr, dw_q.ptr, qtypes[qi], n_out, n_in, stream));
                w_ptr = dw_q.ptr;
            }
            tkn_set_prefill_i4(0);
            tkn_set_prefill_i8(1);
            CHECK_TKN(tkn_linear_q8(qtypes[qi], w_ptr, n_out, dx_q8.ptr, dy_ref.ptr,
                                    n_in, n_out, T, stream));
            tkn_set_prefill_i8(0);
            tkn_set_prefill_i4(1);
            CHECK_TKN(tkn_linear_q8(qtypes[qi], w_ptr, n_out, dx_q8.ptr, dy_i4.ptr,
                                    n_in, n_out, T, stream));
            CHECK_HIP(hipStreamSynchronize(stream));
            std::vector<float> hr(dy_ref.n), h4(dy_i4.n);
            dy_ref.download(hr);
            dy_i4.download(h4);
            double se = 0.0, sr = 0.0;
            for (size_t i = 0; i < hr.size(); ++i) {
                const double d = double(h4[i]) - double(hr[i]);
                se += d * d;
                sr += double(hr[i]) * double(hr[i]);
            }
            const double rel_rmse = std::sqrt(se / std::max(sr, 1e-12));
            std::printf("[PASS] prefill_i4 %s (T=%d, %dx%d): rel_rmse(vs exact i8) = %.4f (sr=%.2f, h0=%.3f/%.3f)\n",
                        qnames[qi], T, n_out, n_in, rel_rmse, sr, hr[0], h4[0]);
            if (!std::isfinite(rel_rmse) || sr < 1.0 || rel_rmse > 0.25) {
                std::fprintf(stderr, "prefill_i4 %s accuracy failed: rel_rmse=%.4f\n", qnames[qi], rel_rmse);
                std::exit(1);
            }
        }
    }

    tkn_set_prefill_i8(prev_pf_i8);
    tkn_set_prefill_i4(prev_pf_i4);
}

static void test_mxfp4_i8_prefill(std::mt19937& rng, hipStream_t stream) {
    const int prev_mx = tkn_get_mxfp4_i8();
    const int E = 16, k = 2, n_in = 256, n_out = 256;
    const size_t expert_bytes = size_t(n_out) * (n_in / 32) * 17;
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_int_distribution<int> exp_dist(0, E - 1);
    std::uniform_real_distribution<float> fdist(-0.5f, 0.5f);

    std::vector<uint8_t> hw(size_t(E) * expert_bytes);
    for (int e = 0; e < E; ++e) {
        for (int r = 0; r < n_out; ++r) {
            for (int b = 0; b < n_in / 32; ++b) {
                uint8_t* blk = hw.data() + size_t(e) * expert_bytes + (size_t(r) * (n_in / 32) + b) * 17;
                blk[0] = uint8_t(125 + (byte_dist(rng) & 3));
                for (int j = 1; j < 17; ++j) blk[j] = uint8_t(byte_dist(rng));
            }
        }
    }
    DevVec<uint8_t> dw(hw.size());
    dw.upload(hw);

    // Test both MT=32 (T=48) and MT=64 (T=1600) for both down and up_relu2_q8 vs exact T=1/sudot4 reference.
    for (int T : {48, 1600}) {
        const int n_pairs = T * k;
        std::vector<int32_t> hids(n_pairs);
        for (int i = 0; i < n_pairs; ++i) hids[i] = exp_dist(rng);
        std::vector<float> hx(size_t(T) * n_in);
        for (auto& v : hx) v = fdist(rng);

        DevVec<int32_t> dids(n_pairs);
        DevVec<float> dx(hx.size()), dy_bf(size_t(n_pairs) * n_out), dy_i8(size_t(n_pairs) * n_out);
        DevVec<uint8_t> dx_q8(size_t(T) * (n_in / 32) * 36);
        DevVec<uint8_t> dy_up_bf(size_t(n_pairs) * (n_out / 32) * 36);
        DevVec<uint8_t> dy_up_i8(size_t(n_pairs) * (n_out / 32) * 36);
        dids.upload(hids);
        dx.upload(hx);
        CHECK_TKN(tkn_quantize_q8_1(dx.ptr, dx_q8.ptr, T, n_in, stream));

        // Compare i8 vs BF16 WMMA down & up_relu2_q8, plus exact sudot4 T=16 chunked reference for down!
        tkn_set_mxfp4_i8(0);
        CHECK_TKN(tkn_mxfp4_ids_matvec_q8(dw.ptr, expert_bytes, dids.ptr, T, k, dx_q8.ptr, 0,
                                          dy_bf.ptr, n_in, n_out, stream));
        CHECK_TKN(tkn_mxfp4_up_relu2_q8(dw.ptr, expert_bytes, dids.ptr, T, k, dx_q8.ptr, 0,
                                        dy_up_bf.ptr, n_in, n_out, 16.0f, stream));

        tkn_set_mxfp4_i8(1);
        CHECK_TKN(tkn_mxfp4_ids_matvec_q8(dw.ptr, expert_bytes, dids.ptr, T, k, dx_q8.ptr, 0,
                                          dy_i8.ptr, n_in, n_out, stream));
        CHECK_TKN(tkn_mxfp4_up_relu2_q8(dw.ptr, expert_bytes, dids.ptr, T, k, dx_q8.ptr, 0,
                                        dy_up_i8.ptr, n_in, n_out, 16.0f, stream));

        // Exact reference for down: run T=16 chunks (below T>=32 WMMA threshold -> sudot4)
        DevVec<float> dy_ref(size_t(n_pairs) * n_out);
        for (int t0 = 0; t0 < T; t0 += 16) {
            const int tc = std::min(16, T - t0);
            CHECK_TKN(tkn_mxfp4_ids_matvec_q8(dw.ptr, expert_bytes, dids.ptr + t0 * k, tc, k,
                                              dx_q8.ptr + size_t(t0) * (n_in / 32) * 36, 0,
                                              dy_ref.ptr + size_t(t0 * k) * n_out, n_in, n_out, stream));
        }
        CHECK_HIP(hipStreamSynchronize(stream));

        std::vector<float> hr(dy_ref.n), hi(dy_i8.n), hb(dy_bf.n);
        dy_ref.download(hr);
        dy_i8.download(hi);
        dy_bf.download(hb);
        const float md_i8 = max_abs_diff(hr, hi);
        const float md_bf = max_abs_diff(hr, hb);

        // Quick timing comparison for down at T=1600
        if (T == 1600) {
            hipEvent_t e0, e1;
            CHECK_HIP(hipEventCreate(&e0));
            CHECK_HIP(hipEventCreate(&e1));
            auto bench = [&](int mode) -> float {
                tkn_set_mxfp4_i8(mode);
                for (int i = 0; i < 3; ++i)
                    CHECK_TKN(tkn_mxfp4_ids_matvec_q8(dw.ptr, expert_bytes, dids.ptr, T, k, dx_q8.ptr, 0,
                                                      dy_i8.ptr, n_in, n_out, stream));
                CHECK_HIP(hipEventRecord(e0, stream));
                for (int i = 0; i < 10; ++i)
                    CHECK_TKN(tkn_mxfp4_ids_matvec_q8(dw.ptr, expert_bytes, dids.ptr, T, k, dx_q8.ptr, 0,
                                                      dy_i8.ptr, n_in, n_out, stream));
                CHECK_HIP(hipEventRecord(e1, stream));
                CHECK_HIP(hipEventSynchronize(e1));
                float ms = 0.0f;
                CHECK_HIP(hipEventElapsedTime(&ms, e0, e1));
                return ms / 10.0f;
            };
            const float ms_bf = bench(0);
            const float ms_i8 = bench(1);
            CHECK_HIP(hipEventDestroy(e0));
            CHECK_HIP(hipEventDestroy(e1));
            std::printf("[PASS] mxfp4_i8 prefill (T=%d): down max_abs_diff(i8 vs exact)=%.2e (bf16=%.2e) | bf16=%.3f ms vs i8=%.3f ms (%.2fx)\n",
                        T, md_i8, md_bf, ms_bf, ms_i8, ms_bf / ms_i8);
        } else {
            std::printf("[PASS] mxfp4_i8 prefill (T=%d): down max_abs_diff(i8 vs exact)=%.2e (bf16=%.2e)\n",
                        T, md_i8, md_bf);
        }
        if (md_i8 > 1e-4f) {
            std::fprintf(stderr, "mxfp4_i8 down parity failed at T=%d: md=%.3e\n", T, md_i8);
            std::exit(1);
        }
    }
    tkn_set_mxfp4_i8(prev_mx);
}

static void test_slot_view_graph(std::mt19937& rng, hipStream_t stream) {
    // Capture ONE dense graph and ONE sparse graph via tkn_slot_view_t, then execute each on
    // TWO independent slots (different buffers, different pos, different ld_scores) and verify 0.0 diff!
    const int Tw = 4, n_heads = 16, D = 256, IH = 4, ID = 128, top_k = 2048;
    const int capA = 2560, capB = 4096;
    const int H = 24, DK = 128, DV = 64, R = 3;
    const int cq = H * DK, ck = R * H * DK, cv = R * H * DV, C = cq + ck + cv;
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    std::vector<float> hq(size_t(Tw) * n_heads * D), hqi(size_t(Tw) * IH * ID), hwi(size_t(Tw) * IH);
    std::vector<float> hk_new(size_t(Tw) * D), hv_new(size_t(Tw) * D), hki_new(size_t(Tw) * ID);
    std::vector<float> hgq(size_t(Tw) * cq), hgk(size_t(Tw) * ck), hgv(size_t(Tw) * cv);
    std::vector<float> hcw(size_t(C) * 4), hal(size_t(Tw) * H), hbe(size_t(Tw) * R * H), hsa(H), hdt(H);
    for (auto& v : hq) v = dist(rng);
    for (auto& v : hqi) v = dist(rng);
    for (auto& v : hwi) v = 0.5f + 0.5f * dist(rng);
    for (auto& v : hk_new) v = dist(rng);
    for (auto& v : hv_new) v = dist(rng);
    for (auto& v : hki_new) v = dist(rng);
    for (auto& v : hgq) v = dist(rng);
    for (auto& v : hgk) v = dist(rng);
    for (auto& v : hgv) v = dist(rng);
    for (auto& v : hcw) v = dist(rng);
    for (auto& v : hal) v = dist(rng);
    for (auto& v : hbe) v = dist(rng);
    for (auto& v : hsa) v = -0.2f - 0.1f * std::fabs(dist(rng));
    for (auto& v : hdt) v = dist(rng);

    DevVec<float> dq(hq.size()), dqi(hqi.size()), dwi(hwi.size()), dkn(hk_new.size()), dvn(hv_new.size()), dkin(hki_new.size());
    DevVec<float> dgq(hgq.size()), dgk(hgk.size()), dgv(hgv.size()), dcw(hcw.size());
    DevVec<float> dqmix(hgq.size()), dkmix(hgk.size()), dvmix(hgv.size()), dal(hal.size()), dbe(hbe.size()), dsa(hsa.size()), ddt(hdt.size());
    DevVec<float> dcsn(size_t(Tw) * C * 3), dssn(size_t(Tw) * H * DV * DK), dgout_g(size_t(Tw) * H * DV), dgout_r(size_t(Tw) * H * DV);
    DevVec<float> dsc(size_t(Tw) * capB), do_g(size_t(Tw) * n_heads * D), do_r(size_t(Tw) * n_heads * D);
    DevVec<int32_t> dtk(size_t(Tw) * top_k);
    dq.upload(hq); dqi.upload(hqi); dwi.upload(hwi); dkn.upload(hk_new); dvn.upload(hv_new); dkin.upload(hki_new);
    dgq.upload(hgq); dgk.upload(hgk); dgv.upload(hgv); dcw.upload(hcw);
    dal.upload(hal); dbe.upload(hbe); dsa.upload(hsa); ddt.upload(hdt);

    // Two completely independent slots A (capA) and B (capB) with distinct initial states!
    DevVec<float> dcsA(size_t(C) * 3), dssA(size_t(H) * DV * DK), dcsB(size_t(C) * 3), dssB(size_t(H) * DV * DK);
    DevVec<float> dcsRef(size_t(C) * 3), dssRef(size_t(H) * DV * DK);
    DevVec<uint16_t> dkA(size_t(capA) * D), dvA(size_t(capA) * D), dkiA(size_t(capA) * ID);
    DevVec<uint16_t> dkB(size_t(capB) * D), dvB(size_t(capB) * D), dkiB(size_t(capB) * ID);
    std::vector<float> hcsA(dcsA.n), hssA(dssA.n), hcsB(dcsB.n), hssB(dssB.n);
    for (auto& v : hcsA) v = dist(rng);
    for (auto& v : hssA) v = dist(rng);
    for (auto& v : hcsB) v = dist(rng);
    for (auto& v : hssB) v = dist(rng);
    dcsA.upload(hcsA); dssA.upload(hssA); dcsB.upload(hcsB); dssB.upload(hssB);

    std::vector<float> hkf(size_t(capB) * D), hvf(size_t(capB) * D), hkif(size_t(capB) * ID);
    for (auto& v : hkf) v = dist(rng);
    for (auto& v : hvf) v = dist(rng);
    for (auto& v : hkif) v = dist(rng);
    DevVec<float> dkf(hkf.size()), dvf(hvf.size()), dkif(hkif.size());
    dkf.upload(hkf); dvf.upload(hvf); dkif.upload(hkif);
    CHECK_TKN(tkn_kv_store_f16(dkf.ptr, dvf.ptr, dkA.ptr, dvA.ptr, 0, capA - Tw, 1, D, stream));
    CHECK_TKN(tkn_idx_store_f16(dkif.ptr, nullptr, nullptr, 1e-5f, dkiA.ptr, 0, capA - Tw, ID, stream));
    CHECK_TKN(tkn_kv_store_f16(dkf.ptr, dvf.ptr, dkB.ptr, dvB.ptr, 0, capB - Tw, 1, D, stream));
    CHECK_TKN(tkn_idx_store_f16(dkif.ptr, nullptr, nullptr, 1e-5f, dkiB.ptr, 0, capB - Tw, ID, stream));

    tkn_slot_view_t* d_view = nullptr;
    CHECK_HIP(hipMalloc(&d_view, sizeof(tkn_slot_view_t)));
    CHECK_TKN(tkn_graph_prepare(160, 256));
    CHECK_HIP(hipStreamSynchronize(stream));

    const float scale = 1.0f / std::sqrt(float(D));
    const float w_scale = 1.0f / std::sqrt(float(IH * ID));

    // Capture ONE sparse graph using d_view (layer_idx = 0)
    hipGraph_t gr = nullptr;
    hipGraphExec_t exec = nullptr;
    CHECK_HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
    CHECK_TKN(tkn_gdp_conv_silu_snaps_view(dgq.ptr, dgk.ptr, dgv.ptr, d_view, 0, dcsn.ptr, dcw.ptr, dqmix.ptr, dkmix.ptr, dvmix.ptr, Tw, cq, ck, cv, stream));
    CHECK_TKN(tkn_gdp_step_snaps_view(dqmix.ptr, dkmix.ptr, dvmix.ptr, dal.ptr, dbe.ptr, dsa.ptr, ddt.ptr, d_view, 0, dssn.ptr, dgout_g.ptr, Tw, H, DK, DV, R, 1e-6f, -10.0f, stream));
    CHECK_TKN(tkn_kv_store_f16_view(dkn.ptr, dvn.ptr, d_view, 0, Tw, 1, D, stream));
    CHECK_TKN(tkn_idx_store_f16_view(dkin.ptr, nullptr, nullptr, 1e-5f, d_view, 0, Tw, ID, stream));
    CHECK_TKN(tkn_idx_scores_view(dqi.ptr, d_view, 0, dwi.ptr, dsc.ptr, Tw, IH, ID, w_scale, stream));
    CHECK_TKN(tkn_idx_topk_view(dsc.ptr, dtk.ptr, d_view, Tw, top_k, stream));
    CHECK_TKN(tkn_mqa_attn_sparse_view(dq.ptr, d_view, 0, dtk.ptr, top_k, do_g.ptr, Tw, n_heads, 1, D, scale, stream));
    CHECK_HIP(hipStreamEndCapture(stream, &gr));
    CHECK_HIP(hipGraphInstantiate(&exec, gr, nullptr, nullptr, 0));
    CHECK_HIP(hipGraphDestroy(gr));

    for (int sidx = 0; sidx < 2; ++sidx) {
        const int pos0 = (sidx == 0) ? (capA - Tw) : (capB - Tw);
        const int cap = (sidx == 0) ? capA : capB;
        tkn_slot_view_t hv{};
        hv.gdp_conv[0] = (sidx == 0) ? dcsA.ptr : dcsB.ptr;
        hv.gdp_ssm[0]  = (sidx == 0) ? dssA.ptr : dssB.ptr;
        hv.mqa_k[0]    = (sidx == 0) ? dkA.ptr  : dkB.ptr;
        hv.mqa_v[0]    = (sidx == 0) ? dvA.ptr  : dvB.ptr;
        hv.mqa_k_idx[0]= (sidx == 0) ? dkiA.ptr : dkiB.ptr;
        hv.pos = pos0;
        hv.ld_scores = cap;

        // Save pre-step GDP state into Ref buffers
        dcsRef.upload((sidx == 0) ? hcsA : hcsB);
        dssRef.upload((sidx == 0) ? hssA : hssB);

        // Execute the SAME captured graph on slot sidx
        CHECK_HIP(hipMemcpyAsync(d_view, &hv, sizeof(hv), hipMemcpyHostToDevice, stream));
        CHECK_HIP(hipGraphLaunch(exec, stream));

        // Direct reference GDP + sparse MQA on the same topk set
        CHECK_TKN(tkn_gdp_conv_silu_snaps(dgq.ptr, dgk.ptr, dgv.ptr, dcsRef.ptr, dcsn.ptr, dcw.ptr, dqmix.ptr, dkmix.ptr, dvmix.ptr, Tw, cq, ck, cv, stream));
        CHECK_TKN(tkn_gdp_step_snaps(dqmix.ptr, dkmix.ptr, dvmix.ptr, dal.ptr, dbe.ptr, dsa.ptr, ddt.ptr, dssRef.ptr, dssn.ptr, dgout_r.ptr, Tw, H, DK, DV, R, 1e-6f, -10.0f, stream));
        CHECK_TKN(tkn_mqa_attn(dq.ptr, hv.mqa_k[0], hv.mqa_v[0], dtk.ptr, top_k, do_r.ptr, pos0, Tw, n_heads, 1, D, scale, stream));
        CHECK_HIP(hipStreamSynchronize(stream));

        std::vector<float> hgg(dgout_g.n), hgr(dgout_r.n), hog(do_g.n), hor(do_r.n);
        dgout_g.download(hgg); dgout_r.download(hgr);
        do_g.download(hog); do_r.download(hor);
        const float gd = max_abs_diff(hgg, hgr);
        const float ad = max_abs_diff(hog, hor);
        std::printf("[PASS] tkn_slot_view_t shared HIP graph (slot %d, pos0=%d, cap=%d): gdp_diff=%.2e attn_diff=%.2e\n",
                    sidx, pos0, cap, gd, ad);
        if (gd > 1e-6f || ad > 1e-5f) std::exit(1);
    }
    CHECK_HIP(hipGraphExecDestroy(exec));
    CHECK_HIP(hipFree(d_view));
}

static void test_topk_logits_rows(std::mt19937& rng, hipStream_t stream) {
    const int rows = 4;
    const int n = 131072;
    const int k = 128;
    const float temp = 0.7f;
    const float inv_t = 1.0f / temp;
    std::uniform_real_distribution<float> dist(-8.0f, 8.0f);
    std::vector<float> hx(size_t(rows) * n);
    for (auto& v : hx) v = dist(rng);
    // Row 1: adversarial — cluster 140 high values inside split 7, plus exact ties at threshold!
    for (int i = 0; i < 140; ++i) hx[size_t(1) * n + 57344 + i] = 15.0f + (i < 50 ? 2.0f : 0.0f);
    // Row 2: negative logits + exact ties spread across splits
    for (int i = 0; i < n; ++i) hx[size_t(2) * n + i] = -20.0f - (i % 17) * 0.5f;

    DevVec<float> dx(hx.size()), d_vals(size_t(rows) * k), d_max(rows), d_sum(rows);
    DevVec<int32_t> d_ids(size_t(rows) * k);
    dx.upload(hx);

    CHECK_TKN(tkn_topk_logits_rows(dx.ptr, n, rows, n, k, inv_t,
                                   d_ids.ptr, d_vals.ptr, d_max.ptr, d_sum.ptr, stream));
    CHECK_HIP(hipStreamSynchronize(stream));

    std::vector<int32_t> g_ids(size_t(rows) * k);
    std::vector<float> g_vals(size_t(rows) * k), g_max(rows), g_sum(rows);
    d_ids.download(g_ids);
    d_vals.download(g_vals);
    d_max.download(g_max);
    d_sum.download(g_sum);

    for (int r = 0; r < rows; ++r) {
        std::vector<std::pair<float, int32_t>> ref(n);
        float rmax = -INFINITY;
        for (int i = 0; i < n; ++i) {
            const float v = hx[size_t(r) * n + i];
            ref[i] = {v, i};
            if (v > rmax) rmax = v;
        }
        double rsum = 0.0;
        for (int i = 0; i < n; ++i) {
            rsum += std::exp(double(hx[size_t(r) * n + i] - rmax) * double(inv_t));
        }
        std::partial_sort(ref.begin(), ref.begin() + k, ref.end(),
                          [](const auto& a, const auto& b) {
                              return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                          });
        if (g_max[r] != rmax) {
            std::fprintf(stderr, "topk row %d max mismatch: gpu=%f ref=%f\n", r, g_max[r], rmax);
            std::exit(1);
        }
        const double z_err = std::fabs(double(g_sum[r]) - rsum) / std::max(1e-6, rsum);
        if (z_err > 1e-4) {
            std::fprintf(stderr, "topk row %d sum_exp rel_err=%g (gpu=%f ref=%f)\n", r, z_err, g_sum[r], rsum);
            std::exit(1);
        }
        for (int j = 0; j < k; ++j) {
            const int32_t gi = g_ids[size_t(r) * k + j];
            const float gv = g_vals[size_t(r) * k + j];
            if (gi != ref[j].second || gv != ref[j].first) {
                std::fprintf(stderr, "topk row %d pos %d mismatch: gpu=(%d,%f) ref=(%d,%f)\n",
                             r, j, gi, gv, ref[j].second, ref[j].first);
                std::exit(1);
            }
        }
    }
    std::printf("[PASS] tkn_topk_logits_rows (4x131072, k=128, adversarial cluster & ties): exact match\n");
}

// Graph capture + replay of the quantized-KV view entries (the engine pre-warms this exact
// path at boot): store+attn captured once, replayed over two slot views; outputs must be
// bitwise identical to the direct host-pos0 calls.
static void test_kv_quant_graph(std::mt19937& rng, hipStream_t stream) {
    const int n_heads = 16, D = 256, T = 3, top_k = 2048, n_kv = 2500;
    const int pos0 = n_kv - T;
    std::uniform_real_distribution<float> dist(-0.6f, 0.6f);
    std::vector<float> k_all(size_t(n_kv) * D), v_all(size_t(n_kv) * D), q(size_t(T) * n_heads * D);
    for (auto& x : k_all) x = dist(rng);
    for (auto& x : v_all) x = dist(rng);
    for (auto& x : q) x = dist(rng);
    DevVec<float> dk(k_all.size()), dv(v_all.size()), dq(q.size());
    dk.upload(k_all);
    dv.upload(v_all);
    dq.upload(q);
    std::vector<int32_t> topk(size_t(T) * top_k, -1);
    for (int t = 0; t < T; ++t) {
        const int n_valid = pos0 + t + 1;
        const int cnt = std::min(n_valid, top_k);
        for (int j = 0; j < cnt; ++j) topk[size_t(t) * top_k + j] = n_valid - cnt + j;
    }
    DevVec<int32_t> dtopk(topk.size());
    dtopk.upload(topk);
    const float scale = 1.0f / std::sqrt(float(D));

    tkn_slot_view_t* d_view = nullptr;
    CHECK_HIP(hipMalloc(&d_view, sizeof(tkn_slot_view_t)));
    hipGraph_t gr = nullptr;
    hipGraphExec_t exec = nullptr;

    struct GCase {
        int fmt;
        const char* name;
        int k_rb, v_rb;
    };
    const GCase cases[] = {
        {TKN_KV_INT8, "int8", 264, 264},
        {TKN_KV_K8V4, "k8v4", 264, 144},
        {TKN_KV_RHT_K4V4, "rht_k4v4", 136, 136},
        {TKN_KV_RHT_K4V2, "rht_k4v2", 136, 72},
        {TKN_KV_RHT_K2V2, "rht_k2v2", 72, 72},
    };
    for (const auto& c : cases) {
        // Direct reference with the SAME partial-store semantics as the graph: only rows
        // [pos0, pos0+T) are written; everything else stays zero on both sides.
        DevVec<uint8_t> dka(size_t(n_kv) * c.k_rb), dva(size_t(n_kv) * c.v_rb);
        CHECK_HIP(hipMemset(dka.ptr, 0, dka.n));
        CHECK_HIP(hipMemset(dva.ptr, 0, dva.n));
        CHECK_TKN(tkn_kv_store_fmt(dk.ptr, dv.ptr, dka.ptr, dva.ptr, pos0, T, 1, D, c.fmt, stream));
        DevVec<float> ref(size_t(T) * n_heads * D);
        CHECK_TKN(tkn_mqa_attn_fmt(dq.ptr, dka.ptr, dva.ptr, dtopk.ptr, top_k, ref.ptr,
                                   pos0, T, n_heads, 1, D, scale, c.fmt, stream));

        DevVec<float> dout(size_t(T) * n_heads * D);  // allocate before capture (HIP rejects alloc mid-capture)
        CHECK_HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
        CHECK_TKN(tkn_kv_store_fmt_view(dk.ptr, dv.ptr, d_view, 0, T, 1, D, c.fmt, stream));
        CHECK_TKN(tkn_mqa_attn_sparse_fmt_view(dq.ptr, d_view, 0, dtopk.ptr, top_k, dout.ptr,
                                               T, n_heads, 1, D, scale, c.fmt, stream));
        CHECK_HIP(hipStreamEndCapture(stream, &gr));
        CHECK_HIP(hipGraphInstantiate(&exec, gr, nullptr, nullptr, 0));
        CHECK_HIP(hipGraphDestroy(gr));

        std::vector<float> r(ref.n);
        ref.download(r);
        for (int sidx = 0; sidx < 2; ++sidx) {
            DevVec<uint8_t> dkc(size_t(n_kv) * c.k_rb), dvc(size_t(n_kv) * c.v_rb);
            CHECK_HIP(hipMemset(dkc.ptr, 0, dkc.n));
            CHECK_HIP(hipMemset(dvc.ptr, 0, dvc.n));
            tkn_slot_view_t hv{};
            hv.mqa_k[0] = dkc.ptr;
            hv.mqa_v[0] = dvc.ptr;
            hv.pos = pos0;
            CHECK_HIP(hipMemcpy(d_view, &hv, sizeof(hv), hipMemcpyHostToDevice));
            CHECK_HIP(hipGraphLaunch(exec, stream));
            // Both slots store the same source rows at the same pos, so the replayed attention
            // must match the direct host-pos0 reference bitwise.
            std::vector<float> out(dout.n);
            dout.download(out);
            const float md = max_abs_diff(out, r);
            std::printf("[PASS] kv %s graph capture+replay slot %d vs direct: max_abs_diff=%.2e\n",
                        c.name, sidx, md);
            if (md > 1e-6f) std::exit(1);
        }
        CHECK_HIP(hipGraphExecDestroy(exec));
    }
    CHECK_HIP(hipFree(d_view));
}

// Parity test for k_mqa_attn_d256_wmma_fmt (prefill path, T >= 16) across int8/q4_0/k8v4,
// both dense and sparse DSA, compared against the FP16 WMMA reference.
static void test_kv_quant_wmma_prefill(std::mt19937& rng, hipStream_t stream) {
    const int n_heads = 16, D = 256, T = 32, top_k = 2048, n_kv = 2500;
    const int pos0 = n_kv - T;
    std::uniform_real_distribution<float> dist(-0.6f, 0.6f);
    std::vector<float> k_all(size_t(n_kv) * D), v_all(size_t(n_kv) * D), q(size_t(T) * n_heads * D);
    for (auto& x : k_all) x = dist(rng);
    for (auto& x : v_all) x = dist(rng);
    for (auto& x : q) x = dist(rng);
    DevVec<float> dk(k_all.size()), dv(v_all.size()), dq(q.size());
    dk.upload(k_all);
    dv.upload(v_all);
    dq.upload(q);

    std::vector<int32_t> topk(size_t(T) * top_k, -1);
    for (int t = 0; t < T; ++t) {
        const int n_valid = pos0 + t + 1;
        const int cnt = std::min(n_valid, top_k);
        for (int j = 0; j < cnt; ++j) topk[size_t(t) * top_k + j] = n_valid - cnt + j;
    }
    DevVec<int32_t> dtopk(topk.size());
    dtopk.upload(topk);
    const float scale = 1.0f / std::sqrt(float(D));

    DevVec<uint8_t> dkf(size_t(n_kv) * D * 2), dvf(size_t(n_kv) * D * 2);
    CHECK_TKN(tkn_kv_store_f16(dk.ptr, dv.ptr, dkf.ptr, dvf.ptr, 0, n_kv, 1, D, stream));
    DevVec<float> dref_d(size_t(T) * n_heads * D), dref_s(size_t(T) * n_heads * D);
    CHECK_TKN(tkn_mqa_attn(dq.ptr, dkf.ptr, dvf.ptr, nullptr, 0, dref_d.ptr,
                           pos0, T, n_heads, 1, D, scale, stream));
    CHECK_TKN(tkn_mqa_attn(dq.ptr, dkf.ptr, dvf.ptr, dtopk.ptr, top_k, dref_s.ptr,
                           pos0, T, n_heads, 1, D, scale, stream));
    std::vector<float> ref_d(dref_d.n), ref_s(dref_s.n);
    dref_d.download(ref_d);
    dref_s.download(ref_s);

    struct WCase {
        int fmt;
        const char* name;
        int k_rb, v_rb;
        float tol;
    };
    const WCase cases[] = {
        {TKN_KV_INT8, "int8", 264, 264, 0.002f},
        {TKN_KV_Q4_0, "q4_0", 144, 144, 0.02f},
        {TKN_KV_K8V4, "k8v4", 264, 144, 0.02f},
        {TKN_KV_RHT_K4V4, "rht_k4v4", 136, 136, 0.02f},
        {TKN_KV_RHT_K4V2, "rht_k4v2", 136, 72, 0.06f},
        {TKN_KV_RHT_K2V2, "rht_k2v2", 72, 72, 0.06f},
    };
    for (const auto& c : cases) {
        DevVec<uint8_t> dkc(size_t(n_kv) * c.k_rb), dvc(size_t(n_kv) * c.v_rb);
        CHECK_TKN(tkn_kv_store_fmt(dk.ptr, dv.ptr, dkc.ptr, dvc.ptr, 0, n_kv, 1, D, c.fmt, stream));
        DevVec<float> dout_d(size_t(T) * n_heads * D), dout_s(size_t(T) * n_heads * D);
        CHECK_TKN(tkn_mqa_attn_fmt(dq.ptr, dkc.ptr, dvc.ptr, nullptr, 0, dout_d.ptr,
                                   pos0, T, n_heads, 1, D, scale, c.fmt, stream));
        CHECK_TKN(tkn_mqa_attn_fmt(dq.ptr, dkc.ptr, dvc.ptr, dtopk.ptr, top_k, dout_s.ptr,
                                   pos0, T, n_heads, 1, D, scale, c.fmt, stream));
        std::vector<float> out_d(dout_d.n), out_s(dout_s.n);
        dout_d.download(out_d);
        dout_s.download(out_s);
        const float md = max_abs_diff(out_d, ref_d);
        const float ms = max_abs_diff(out_s, ref_s);
        std::printf("[PASS] kv %s WMMA prefill (T=%d, n_kv=%d) vs f16: dense max_abs_diff=%.2e sparse=%.2e\n",
                    c.name, T, n_kv, md, ms);
        if (md > c.tol || ms > c.tol) {
            std::printf("[FAIL] kv %s WMMA prefill exceeded tol=%.2e\n", c.name, c.tol);
            std::exit(1);
        }
    }
}

// Opt-in decode-attention microbench (TALUS_KV_BENCH=1): per-format kernel time at decode
// depth. The box co-hosts production serving, so wall-clock batches are worthless; each launch
// is timed with HIP events and the min/median over reps filters preemption noise. Compare
// formats within one run only.
static void bench_kv_decode_formats(hipStream_t stream) {
    const int n_heads = 16, D = 256;
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> dist(-0.6f, 0.6f);
    struct BenchFmt {
        int fmt;
        const char* name;
        int k_rb, v_rb;
    };
    const BenchFmt cases[] = {
        {TKN_KV_F16, "fp16", 512, 512},
        {TKN_KV_INT8, "int8", 264, 264},
        {TKN_KV_Q4_0, "q4_0", 144, 144},
        {TKN_KV_K8V4, "k8v4", 264, 144},
    };
    for (int n_kv : {4096, 16384}) {
        std::vector<float> k(size_t(n_kv) * D), v(size_t(n_kv) * D), q(size_t(n_heads) * D);
        for (auto& x : k) x = dist(rng);
        for (auto& x : v) x = dist(rng);
        for (auto& x : q) x = dist(rng);
        DevVec<float> dk(k.size()), dv(v.size()), dq(q.size());
        dk.upload(k);
        dv.upload(v);
        dq.upload(q);
        const float scale = 1.0f / std::sqrt(float(D));
        // Sparse DSA decode reads exactly top_k rows per query (the engine's deep path).
        const int top_k = 2048;
        std::vector<int32_t> topk(top_k);
        for (int j = 0; j < top_k; ++j) topk[j] = n_kv - top_k + j;
        DevVec<int32_t> dtopk(topk.size());
        dtopk.upload(topk);
        std::printf("[bench] decode T=1 n_kv=%d (event-timed min/median over reps)\n", n_kv);
        const int reps = 5, iters = (n_kv >= 16384) ? 60 : 150;
        for (const auto& c : cases) {
            DevVec<uint8_t> dkc(size_t(n_kv) * c.k_rb), dvc(size_t(n_kv) * c.v_rb);
            CHECK_TKN(tkn_kv_store_fmt(dk.ptr, dv.ptr, dkc.ptr, dvc.ptr, 0, n_kv, 1, D, c.fmt, stream));
            DevVec<float> out(size_t(n_heads) * D);
            for (int mode = 0; mode < 2; ++mode) {
                const int32_t* tk = (mode == 0) ? nullptr : dtopk.ptr;
                const int tkn = (mode == 0) ? 0 : top_k;
                const char* mname = (mode == 0) ? "dense" : "sparse";
                for (int i = 0; i < 20; ++i) {
                    CHECK_TKN(tkn_mqa_attn_fmt(dq.ptr, dkc.ptr, dvc.ptr, tk, tkn, out.ptr,
                                               n_kv - 1, 1, n_heads, 1, D, scale, c.fmt, stream));
                }
                CHECK_HIP(hipStreamSynchronize(stream));
                std::vector<hipEvent_t> evs(size_t(iters) * 2);
                for (auto& e : evs) CHECK_HIP(hipEventCreate(&e));
                std::vector<float> samples;
                samples.reserve(size_t(reps) * iters);
                for (int r = 0; r < reps; ++r) {
                    for (int i = 0; i < iters; ++i) {
                        CHECK_HIP(hipEventRecord(evs[size_t(i) * 2], stream));
                        CHECK_TKN(tkn_mqa_attn_fmt(dq.ptr, dkc.ptr, dvc.ptr, tk, tkn, out.ptr,
                                                   n_kv - 1, 1, n_heads, 1, D, scale, c.fmt, stream));
                        CHECK_HIP(hipEventRecord(evs[size_t(i) * 2 + 1], stream));
                    }
                    CHECK_HIP(hipStreamSynchronize(stream));
                    for (int i = 0; i < iters; ++i) {
                        float ms = 0.0f;
                        CHECK_HIP(hipEventElapsedTime(&ms, evs[size_t(i) * 2], evs[size_t(i) * 2 + 1]));
                        samples.push_back(ms);
                    }
                }
                for (auto& e : evs) CHECK_HIP(hipEventDestroy(e));
                std::sort(samples.begin(), samples.end());
                const float med = samples[samples.size() / 2];
                std::printf("[bench]   %-5s %-6s min=%7.3f ms  median=%7.3f ms\n",
                            c.name, mname, samples.front(), med);
            }
        }
    }
}

int main() {
    if (tkn_abi_version() != TKN_ABI_VERSION) {
        std::fprintf(stderr, "ABI version mismatch\n");
        return 1;
    }
    hipStream_t stream = nullptr;
    CHECK_HIP(hipStreamCreate(&stream));
    void* blas = nullptr;
    CHECK_TKN(tkn_blas_create(&blas));

    std::mt19937 rng(42);
    test_wide_residual_and_norms(rng, stream);
    test_q8_linear_and_embed(rng, stream, blas);
    test_mxfp4_and_router(rng, stream);
    test_gdp_pipeline(rng, stream);
    test_mqa_and_dsa(rng, stream);
    test_kv_quant_formats(rng, stream);
    test_kv_quant_graph(rng, stream);
    test_kv_quant_wmma_prefill(rng, stream);
    if (std::getenv("TALUS_KV_BENCH")) bench_kv_decode_formats(stream);
    test_bf16_x_linear(rng, stream);
    test_prefill_i8_linear(rng, stream);
    test_mxfp4_i8_prefill(rng, stream);
    test_slot_view_graph(rng, stream);
    test_topk_logits_rows(rng, stream);

    // Optional real-mmproj Pixtral smoke check (runs when local GGUF + llama.cpp test-1.jpeg exist)
    const char* mm_path = "/home/jlo/hf/loom-fun/NemoChonk-Nano-95B-A7B-Preview-GGUF/mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf";
    const char* img_path = "/home/jlo/src/llama.cpp/tools/mtmd/test-1.jpeg";
    std::ifstream f_mm(mm_path, std::ios::binary), f_img(img_path, std::ios::binary);
    if (f_mm.good() && f_img.good()) {
        std::vector<uint8_t> jpeg((std::istreambuf_iterator<char>(f_img)), std::istreambuf_iterator<char>());
        void* vctx = nullptr;
        char ebuf[256] = {};
        if (tkn_vision_load(mm_path, &vctx, ebuf, sizeof(ebuf)) != 0) {
            std::fprintf(stderr, "tkn_vision_load failed: %s\n", ebuf);
            return 1;
        }
        int align = 0, ledge = 0, max_tok = 0, pdim = 0;
        tkn_vision_geom(vctx, &align, &ledge, &max_tok, &pdim);
        std::vector<float> rows(size_t(max_tok) * pdim);
        int n_rows = 0;
        double prep_ms = 0.0, tower_ms = 0.0;
        if (tkn_vision_encode(vctx, jpeg.data(), jpeg.size(), rows.data(), max_tok,
                              &n_rows, &prep_ms, &tower_ms, ebuf, sizeof(ebuf)) != 0) {
            std::fprintf(stderr, "tkn_vision_encode failed: %s\n", ebuf);
            tkn_vision_destroy(vctx);
            return 1;
        }
        double sum_sq = 0.0;
        for (int i = 0; i < n_rows * pdim; ++i) {
            if (!std::isfinite(rows[i])) {
                std::fprintf(stderr, "NaN/Inf in Pixtral output at %d\n", i);
                tkn_vision_destroy(vctx);
                return 1;
            }
            sum_sq += double(rows[i]) * double(rows[i]);
        }
        const double rms = std::sqrt(sum_sq / (double(n_rows) * pdim));
        std::printf("[PASS] pixtral vision encode (test-1.jpeg, cold): rows=%d dim=%d rms=%.4f prep=%.1fms tower=%.1fms\n",
                    n_rows, pdim, rms, prep_ms, tower_ms);
        double prep2 = 0.0, tower2 = 0.0;
        int n_rows2 = 0;
        if (tkn_vision_encode(vctx, jpeg.data(), jpeg.size(), rows.data(), max_tok,
                              &n_rows2, &prep2, &tower2, ebuf, sizeof(ebuf)) != 0 || n_rows2 != n_rows) {
            std::fprintf(stderr, "tkn_vision_encode warm failed: %s\n", ebuf);
            return 1;
        }
        std::printf("[PASS] pixtral vision encode (test-1.jpeg, warm): rows=%d dim=%d prep=%.1fms tower=%.1fms\n",
                    n_rows2, pdim, prep2, tower2);
        tkn_vision_destroy(vctx);
    }

    // Optional XDNA2 NPU parity check (runs when tools/npu/talus_npu_nemochonk_aie2p.xclbin & /dev/accel/accel0 exist)
    {
        char nerr[256] = {};
        void* nctx = nullptr;
        if (tkn_npu_create("tools/npu", &nctx, nerr, sizeof(nerr)) == 0 && nctx != nullptr) {
            const int Tn = 256, K3 = 3072, N1 = 2048;
            std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
            std::vector<block_q8_0> wq8(size_t(N1) * (K3 / 32));
            for (auto& b : wq8) {
                float tmp[32], amax = 0.0f;
                for (int i = 0; i < 32; ++i) { tmp[i] = dist(rng); amax = std::max(amax, std::fabs(tmp[i])); }
                b.d = f32_to_f16_bits(amax / 127.0f);
                float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                for (int i = 0; i < 32; ++i) b.qs[i] = int8_t(std::nearbyint(tmp[i] * inv));
            }
            std::vector<float> hx(size_t(Tn) * K3);
            for (auto& v : hx) v = dist(rng) * 2.0f;
            DevVec<block_q8_0> dW8(wq8.size()); dW8.upload(wq8);
            DevVec<uint8_t> dW4(size_t(N1) * (K3 / 32) * 18);
            CHECK_TKN(tkn_requant_q8_0(dW8.ptr, dW4.ptr, TKN_QTYPE_Q4_0, K3, N1, stream));
            DevVec<float> dx(hx.size()), dy_g(size_t(Tn) * N1), dy_n(size_t(Tn) * N1);
            DevVec<uint8_t> dxq(size_t(Tn) * (K3 / 32) * 36);
            dx.upload(hx);
            CHECK_TKN(tkn_quantize_q8_1(dx.ptr, dxq.ptr, Tn, K3, stream));
            int32_t aid = -1, cids[2] = {-1, -1};
            CHECK_TKN(tkn_npu_alloc_a(nctx, Tn, K3, &aid));
            CHECK_TKN(tkn_npu_alloc_c(nctx, Tn, 1024, &cids[0]));
            CHECK_TKN(tkn_npu_alloc_c(nctx, Tn, 1024, &cids[1]));
            for (int qt : {TKN_QTYPE_Q8_0, TKN_QTYPE_Q4_0}) {
                const void* dW = (qt == TKN_QTYPE_Q8_0) ? static_cast<const void*>(dW8.ptr)
                                                        : static_cast<const void*>(dW4.ptr);
                int32_t bids[2] = {-1, -1}; int ns = 0;
                CHECK_TKN(tkn_npu_encode_weight_slices(nctx, qt, dW, K3, N1, 0, K3, bids, 2, &ns, stream));
                CHECK_TKN(tkn_linear_q8(qt, dW, N1, dxq.ptr, dy_g.ptr, K3, N1, Tn, stream));
                if (qt == TKN_QTYPE_Q8_0) {
                    CHECK_TKN(tkn_npu_submit_f32(nctx, dx.ptr, Tn, Tn, K3, 1024, aid, bids, cids, ns, stream));
                } else {
                    CHECK_TKN(tkn_npu_submit_reuse_a(nctx, Tn, K3, 1024, aid, bids, cids, ns, stream));
                }
                CHECK_TKN(tkn_npu_wait(nctx, stream));
                CHECK_TKN(tkn_npu_decode_slices_f32(nctx, cids, ns, Tn, Tn, 1024, N1, dy_n.ptr, 0, stream));
                CHECK_HIP(hipStreamSynchronize(stream));
                std::vector<float> hg(size_t(Tn) * N1), hn(size_t(Tn) * N1);
                dy_g.download(hg); dy_n.download(hn);
                double se = 0.0, sr = 0.0;
                for (size_t i = 0; i < hg.size(); ++i) {
                    double d = double(hg[i]) - double(hn[i]);
                    se += d * d; sr += double(hg[i]) * double(hg[i]);
                }
                const double rel_rmse = std::sqrt(se / std::max(1e-12, sr));
                std::printf("[PASS] xdna2 npu linear qt=%d (256x3072->2048): rel_rmse=%.4f\n", qt, rel_rmse);
                if (rel_rmse > 0.03) {
                    std::fprintf(stderr, "NPU parity failed qt=%d rel_rmse=%.4f\n", qt, rel_rmse);
                    tkn_npu_destroy(nctx);
                    return 1;
                }
            }
            tkn_npu_destroy(nctx);
        }
    }

    if (const char* bk = std::getenv("TALUS_BENCH_KERNELS"); bk && bk[0] == '1') {
        hipEvent_t e0, e1;
        CHECK_HIP(hipEventCreate(&e0));
        CHECK_HIP(hipEventCreate(&e1));
        // Cold-DRAM Q8_0 & Q4_0 decode/verify bandwidth (n_out=131072, n_in=3072 -> 428 MiB Q8_0 / 226 MiB Q4_0)
        {
            const int n_in = 3072, n_out = 131072;
            const size_t n_blks = size_t(n_out) * (n_in / 32);
            DevVec<uint8_t> dw_q8(n_blks * 34), dw_q4(n_blks * 18);
            CHECK_HIP(hipMemset(dw_q8.ptr, 0x22, dw_q8.n));
            CHECK_HIP(hipMemset(dw_q4.ptr, 0x22, dw_q4.n));
            DevVec<uint8_t> dx_q8(16 * (n_in / 32) * 36);
            DevVec<float> dy(size_t(16) * n_out);
            CHECK_HIP(hipMemset(dx_q8.ptr, 0x11, dx_q8.n));
            for (int Tb : {1, 4, 8, 16}) {
                for (int i = 0; i < 2; ++i)
                    CHECK_TKN(tkn_linear_q8(TKN_QTYPE_Q8_0, dw_q8.ptr, n_out, dx_q8.ptr, dy.ptr, n_in, n_out, Tb, stream));
                CHECK_HIP(hipEventRecord(e0, stream));
                for (int i = 0; i < 6; ++i)
                    CHECK_TKN(tkn_linear_q8(TKN_QTYPE_Q8_0, dw_q8.ptr, n_out, dx_q8.ptr, dy.ptr, n_in, n_out, Tb, stream));
                CHECK_HIP(hipEventRecord(e1, stream));
                CHECK_HIP(hipEventSynchronize(e1));
                float ms8 = 0.0f;
                CHECK_HIP(hipEventElapsedTime(&ms8, e0, e1));
                ms8 /= 6.0f;
                for (int i = 0; i < 2; ++i)
                    CHECK_TKN(tkn_linear_q8(TKN_QTYPE_Q4_0, dw_q4.ptr, n_out, dx_q8.ptr, dy.ptr, n_in, n_out, Tb, stream));
                CHECK_HIP(hipEventRecord(e0, stream));
                for (int i = 0; i < 6; ++i)
                    CHECK_TKN(tkn_linear_q8(TKN_QTYPE_Q4_0, dw_q4.ptr, n_out, dx_q8.ptr, dy.ptr, n_in, n_out, Tb, stream));
                CHECK_HIP(hipEventRecord(e1, stream));
                CHECK_HIP(hipEventSynchronize(e1));
                float ms4 = 0.0f;
                CHECK_HIP(hipEventElapsedTime(&ms4, e0, e1));
                ms4 /= 6.0f;
                std::printf("[BENCH] linear_q8 cold (T=%d, 131Kx3072): Q8_0=%.3f ms (%.1f GB/s) Q4_0=%.3f ms (%.1f GB/s)\n",
                            Tb, ms8, double(dw_q8.n) / (ms8 * 1e6), ms4, double(dw_q4.n) / (ms4 * 1e6));
            }
        }
        for (int Tb : {1024, 2048}) {
            const int H = 24, DK = 128, DV = 64, R = 3;
            DevVec<float> dq(size_t(Tb) * H * DK), dk(size_t(Tb) * R * H * DK), dv(size_t(Tb) * R * H * DV);
            DevVec<float> da(size_t(Tb) * H), db(size_t(Tb) * R * H), dsa(H), ddt(H);
            DevVec<float> dst(size_t(H) * DV * DK), dout(size_t(Tb) * H * DV);
            CHECK_HIP(hipMemset(dq.ptr, 0, dq.n * 4));
            CHECK_HIP(hipMemset(dk.ptr, 0, dk.n * 4));
            CHECK_HIP(hipMemset(dv.ptr, 0, dv.n * 4));
            CHECK_HIP(hipMemset(da.ptr, 0, da.n * 4));
            CHECK_HIP(hipMemset(db.ptr, 0, db.n * 4));
            CHECK_HIP(hipMemset(dsa.ptr, 0, dsa.n * 4));
            CHECK_HIP(hipMemset(ddt.ptr, 0, ddt.n * 4));
            CHECK_HIP(hipMemset(dst.ptr, 0, dst.n * 4));
            for (int i = 0; i < 2; ++i)
                CHECK_TKN(tkn_gdp_step(dq.ptr, dk.ptr, dv.ptr, da.ptr, db.ptr, dsa.ptr, ddt.ptr, dst.ptr, dout.ptr, Tb, H, DK, DV, R, 1e-6f, -10.0f, stream));
            CHECK_HIP(hipEventRecord(e0, stream));
            for (int i = 0; i < 8; ++i)
                CHECK_TKN(tkn_gdp_step(dq.ptr, dk.ptr, dv.ptr, da.ptr, db.ptr, dsa.ptr, ddt.ptr, dst.ptr, dout.ptr, Tb, H, DK, DV, R, 1e-6f, -10.0f, stream));
            CHECK_HIP(hipEventRecord(e1, stream));
            CHECK_HIP(hipEventSynchronize(e1));
            float ms = 0.0f;
            CHECK_HIP(hipEventElapsedTime(&ms, e0, e1));
            std::printf("[BENCH] gdp_wy (T=%d): %.3f ms/layer (32L = %.1f ms, %.1f ms/1K)\n",
                        Tb, ms / 8.0f, (ms / 8.0f) * 32.0f, (ms / 8.0f) * 32.0f * (1024.0f / Tb));
        }
        // MXFP4 512 experts, k=10, 768 <-> 4096
        {
            const int n_exp = 512, k = 10, d_lat = 768, d_ff = 4096;
            const size_t up_exp_bytes = size_t(d_ff) * (d_lat / 32) * 17;
            const size_t dn_exp_bytes = size_t(d_lat) * (d_ff / 32) * 17;
            DevVec<uint8_t> d_up(size_t(n_exp) * up_exp_bytes);
            DevVec<uint8_t> d_dn(size_t(n_exp) * dn_exp_bytes);
            CHECK_HIP(hipMemset(d_up.ptr, 0x33, d_up.n));
            CHECK_HIP(hipMemset(d_dn.ptr, 0x33, d_dn.n));
            for (int Tb : {1, 4, 1024, 2048}) {
                std::vector<int32_t> h_ids(size_t(Tb) * k);
                std::uniform_int_distribution<int32_t> edist(0, n_exp - 1);
                for (auto& v : h_ids) v = edist(rng);
                DevVec<int32_t> d_ids(h_ids.size());
                d_ids.upload(h_ids);
                DevVec<uint8_t> dx_q8(size_t(Tb) * (d_lat / 32) * 36);
                DevVec<uint8_t> dmid_q8(size_t(Tb) * k * (d_ff / 32) * 36);
                DevVec<float> dy(size_t(Tb) * k * d_lat);
                CHECK_HIP(hipMemset(dx_q8.ptr, 0, dx_q8.n));
                const int reps = (Tb <= 16) ? 20 : 4;
                for (int i = 0; i < 2; ++i) {
                    CHECK_TKN(tkn_mxfp4_up_relu2_q8(d_up.ptr, up_exp_bytes, d_ids.ptr, Tb, k, dx_q8.ptr, 0, dmid_q8.ptr, d_lat, d_ff, 16.0f, stream));
                    CHECK_TKN(tkn_mxfp4_ids_matvec_q8(d_dn.ptr, dn_exp_bytes, d_ids.ptr, Tb, k, dmid_q8.ptr, 1, dy.ptr, d_ff, d_lat, stream));
                }
                CHECK_HIP(hipEventRecord(e0, stream));
                for (int i = 0; i < reps; ++i)
                    CHECK_TKN(tkn_mxfp4_up_relu2_q8(d_up.ptr, up_exp_bytes, d_ids.ptr, Tb, k, dx_q8.ptr, 0, dmid_q8.ptr, d_lat, d_ff, 16.0f, stream));
                CHECK_HIP(hipEventRecord(e1, stream));
                CHECK_HIP(hipEventSynchronize(e1));
                float ms_up = 0.0f;
                CHECK_HIP(hipEventElapsedTime(&ms_up, e0, e1));
                CHECK_HIP(hipEventRecord(e0, stream));
                for (int i = 0; i < reps; ++i)
                    CHECK_TKN(tkn_mxfp4_ids_matvec_q8(d_dn.ptr, dn_exp_bytes, d_ids.ptr, Tb, k, dmid_q8.ptr, 1, dy.ptr, d_ff, d_lat, stream));
                CHECK_HIP(hipEventRecord(e1, stream));
                CHECK_HIP(hipEventSynchronize(e1));
                float ms_dn = 0.0f;
                CHECK_HIP(hipEventElapsedTime(&ms_dn, e0, e1));
                const float tot = (ms_up + ms_dn) / float(reps);
                std::printf("[BENCH] mxfp4 512x10 (T=%d): up=%.3f ms dn=%.3f ms tot=%.3f ms/L (28L=%.1f ms)\n",
                            Tb, ms_up / float(reps), ms_dn / float(reps), tot, tot * 28.0f);
            }
        }
        CHECK_HIP(hipEventDestroy(e0));
        CHECK_HIP(hipEventDestroy(e1));
    }

    // Tree-DFlash2 verification parity: branching 7-node tree (root 0 -> 1 -> 2, 1 -> 3, 0 -> 4 -> 5 -> 6)
    // verified bit-exact / < 1e-5 against linear per-path execution for GDP conv+step, MQA (FP16 & INT8),
    // and in-place KV compaction + row gather.
    {
        const int T = 7;
        const std::vector<int32_t> parent = {-1, 0, 1, 1, 0, 4, 5};
        std::vector<uint32_t> tmask(T, 0u);
        tmask[0] = 1u;
        for (int i = 1; i < T; ++i) tmask[i] = tmask[parent[i]] | (1u << i);
        const std::vector<std::vector<int>> paths = {
            {0, 1, 2},
            {0, 1, 3},
            {0, 4, 5, 6},
        };
        DevVec<int32_t> d_par(T);
        DevVec<uint32_t> d_mask(T);
        d_par.upload(parent);
        d_mask.upload(tmask);

        // 1) GDP conv1d + step tree snapshots parity
        const int H = 4, DK = 128, DV = 64, r = 2;
        const int c_q = H * DK, c_k = r * H * DK, c_v = r * H * DV;
        const int C = c_q + c_k + c_v;
        std::uniform_real_distribution<float> gd(-0.4f, 0.4f);
        std::vector<float> h_qr(T * c_q), h_kr(T * c_k), h_vr(T * c_v);
        std::vector<float> h_cs0(C * 3), h_cw(C * 4);
        std::vector<float> h_al(T * H), h_be(T * r * H), h_sa(H), h_db(H), h_ss0(H * DV * DK);
        for (auto& x : h_qr) x = gd(rng);
        for (auto& x : h_kr) x = gd(rng);
        for (auto& x : h_vr) x = gd(rng);
        for (auto& x : h_cs0) x = gd(rng);
        for (auto& x : h_cw) x = gd(rng);
        for (auto& x : h_al) x = gd(rng);
        for (auto& x : h_be) x = gd(rng);
        for (auto& x : h_sa) x = -0.5f - std::abs(gd(rng));
        for (auto& x : h_db) x = gd(rng);
        for (auto& x : h_ss0) x = gd(rng);

        DevVec<float> d_qr(h_qr.size()), d_kr(h_kr.size()), d_vr(h_vr.size());
        DevVec<float> d_cs0(h_cs0.size()), d_cw(h_cw.size()), d_csn(T * C * 3);
        DevVec<float> d_qm(T * c_q), d_km(T * c_k), d_vm(T * c_v);
        DevVec<float> d_al(h_al.size()), d_be(h_be.size()), d_sa(H), d_db(H);
        DevVec<float> d_ss0(h_ss0.size()), d_ssn(T * H * DV * DK), d_go(T * H * DV);
        d_qr.upload(h_qr); d_kr.upload(h_kr); d_vr.upload(h_vr);
        d_cs0.upload(h_cs0); d_cw.upload(h_cw);
        d_al.upload(h_al); d_be.upload(h_be); d_sa.upload(h_sa); d_db.upload(h_db);
        d_ss0.upload(h_ss0);

        CHECK_TKN(tkn_gdp_conv_silu_tree_snaps(
            d_qr.ptr, d_kr.ptr, d_vr.ptr, d_cs0.ptr, d_csn.ptr, d_cw.ptr, d_par.ptr,
            d_qm.ptr, d_km.ptr, d_vm.ptr, T, c_q, c_k, c_v, stream));
        CHECK_TKN(tkn_gdp_step_tree_snaps(
            d_qm.ptr, d_km.ptr, d_vm.ptr, d_al.ptr, d_be.ptr, d_sa.ptr, d_db.ptr,
            d_ss0.ptr, d_ssn.ptr, d_par.ptr, d_go.ptr, T, H, DK, DV, r, 1e-6f, -5.0f, stream));
        CHECK_HIP(hipStreamSynchronize(stream));
        std::vector<float> tree_go(T * H * DV), tree_ssn(T * H * DV * DK);
        d_go.download(tree_go);
        d_ssn.download(tree_ssn);

        float gdp_max_diff = 0.0f;
        for (const auto& path : paths) {
            const int L = static_cast<int>(path.size());
            std::vector<float> p_qr(L * c_q), p_kr(L * c_k), p_vr(L * c_v), p_al(L * H), p_be(L * r * H);
            for (int i = 0; i < L; ++i) {
                const int u = path[i];
                std::memcpy(&p_qr[i * c_q], &h_qr[u * c_q], c_q * sizeof(float));
                std::memcpy(&p_kr[i * c_k], &h_kr[u * c_k], c_k * sizeof(float));
                std::memcpy(&p_vr[i * c_v], &h_vr[u * c_v], c_v * sizeof(float));
                std::memcpy(&p_al[i * H], &h_al[u * H], H * sizeof(float));
                std::memcpy(&p_be[i * r * H], &h_be[u * r * H], r * H * sizeof(float));
            }
            DevVec<float> dq2(p_qr.size()), dk2(p_kr.size()), dv2(p_vr.size());
            DevVec<float> dal2(p_al.size()), dbe2(p_be.size()), dcs_run(h_cs0.size()), dss_run(h_ss0.size());
            DevVec<float> dcsn2(L * C * 3), dssn2(L * H * DV * DK);
            DevVec<float> dqm2(L * c_q), dkm2(L * c_k), dvm2(L * c_v), dgo2(L * H * DV);
            dq2.upload(p_qr); dk2.upload(p_kr); dv2.upload(p_vr);
            dal2.upload(p_al); dbe2.upload(p_be); dcs_run.upload(h_cs0); dss_run.upload(h_ss0);
            CHECK_TKN(tkn_gdp_conv_silu_snaps(
                dq2.ptr, dk2.ptr, dv2.ptr, dcs_run.ptr, dcsn2.ptr, d_cw.ptr,
                dqm2.ptr, dkm2.ptr, dvm2.ptr, L, c_q, c_k, c_v, stream));
            CHECK_TKN(tkn_gdp_step_snaps(
                dqm2.ptr, dkm2.ptr, dvm2.ptr, dal2.ptr, dbe2.ptr, d_sa.ptr, d_db.ptr,
                dss_run.ptr, dssn2.ptr, dgo2.ptr, L, H, DK, DV, r, 1e-6f, -5.0f, stream));
            CHECK_HIP(hipStreamSynchronize(stream));
            std::vector<float> lin_go(L * H * DV), lin_ss(H * DV * DK);
            dgo2.download(lin_go);
            dss_run.download(lin_ss);
            for (int i = 0; i < L; ++i) {
                const int u = path[i];
                for (int j = 0; j < H * DV; ++j)
                    gdp_max_diff = std::max(gdp_max_diff, std::abs(tree_go[u * H * DV + j] - lin_go[i * H * DV + j]));
            }
            const int leaf = path.back();
            for (size_t j = 0; j < lin_ss.size(); ++j)
                gdp_max_diff = std::max(gdp_max_diff, std::abs(tree_ssn[leaf * H * DV * DK + j] - lin_ss[j]));
        }

        // 2) MQA tree attention (FP16 & INT8) + in-place KV compaction parity
        const int n_heads = 16, D = 256, pos0 = 24;
        const float attn_scale = 1.0f / std::sqrt(float(D));
        std::vector<float> h_kp(pos0 * D), h_vp(pos0 * D), h_kt(T * D), h_vt(T * D), h_qt(T * n_heads * D);
        for (auto& x : h_kp) x = gd(rng);
        for (auto& x : h_vp) x = gd(rng);
        for (auto& x : h_kt) x = gd(rng);
        for (auto& x : h_vt) x = gd(rng);
        for (auto& x : h_qt) x = gd(rng);
        DevVec<float> d_kp(h_kp.size()), d_vp(h_vp.size()), d_kt(h_kt.size()), d_vt(h_vt.size()), d_qt(h_qt.size());
        d_kp.upload(h_kp); d_vp.upload(h_vp); d_kt.upload(h_kt); d_vt.upload(h_vt); d_qt.upload(h_qt);

        float mqa_max_diff = 0.0f;
        for (int fmt : {TKN_KV_F16, TKN_KV_INT8}) {
            const size_t rb = (fmt == TKN_KV_F16) ? (D * 2) : 264;
            DevVec<uint8_t> d_kc((pos0 + T) * rb), d_vc((pos0 + T) * rb);
            CHECK_TKN(tkn_kv_store_fmt(d_kp.ptr, d_vp.ptr, d_kc.ptr, d_vc.ptr, 0, pos0, 1, D, fmt, stream));
            CHECK_TKN(tkn_kv_store_fmt(d_kt.ptr, d_vt.ptr, d_kc.ptr, d_vc.ptr, pos0, T, 1, D, fmt, stream));
            DevVec<float> d_to(T * n_heads * D);
            CHECK_TKN(tkn_mqa_attn_tree_fmt(
                d_qt.ptr, d_kc.ptr, d_vc.ptr, nullptr, 0, d_mask.ptr,
                d_to.ptr, pos0, T, n_heads, 1, D, attn_scale, fmt, stream));
            CHECK_HIP(hipStreamSynchronize(stream));
            std::vector<float> tree_mo(T * n_heads * D);
            d_to.download(tree_mo);

            for (const auto& path : paths) {
                const int L = static_cast<int>(path.size());
                std::vector<float> pk(L * D), pv(L * D), pq(L * n_heads * D);
                for (int i = 0; i < L; ++i) {
                    const int u = path[i];
                    std::memcpy(&pk[i * D], &h_kt[u * D], D * sizeof(float));
                    std::memcpy(&pv[i * D], &h_vt[u * D], D * sizeof(float));
                    std::memcpy(&pq[i * n_heads * D], &h_qt[u * n_heads * D], n_heads * D * sizeof(float));
                }
                DevVec<float> dpk(pk.size()), dpv(pv.size()), dpq(pq.size()), dlo(L * n_heads * D);
                dpk.upload(pk); dpv.upload(pv); dpq.upload(pq);
                DevVec<uint8_t> dkc2((pos0 + L) * rb), dvc2((pos0 + L) * rb);
                CHECK_TKN(tkn_kv_store_fmt(d_kp.ptr, d_vp.ptr, dkc2.ptr, dvc2.ptr, 0, pos0, 1, D, fmt, stream));
                CHECK_TKN(tkn_kv_store_fmt(dpk.ptr, dpv.ptr, dkc2.ptr, dvc2.ptr, pos0, L, 1, D, fmt, stream));
                CHECK_TKN(tkn_mqa_attn_fmt(dpq.ptr, dkc2.ptr, dvc2.ptr, nullptr, 0, dlo.ptr,
                                           pos0, L, n_heads, 1, D, attn_scale, fmt, stream));
                CHECK_HIP(hipStreamSynchronize(stream));
                std::vector<float> lin_mo(L * n_heads * D);
                dlo.download(lin_mo);
                for (int i = 0; i < L; ++i) {
                    const int u = path[i];
                    for (int j = 0; j < n_heads * D; ++j)
                        mqa_max_diff = std::max(mqa_max_diff, std::abs(tree_mo[u * n_heads * D + j] - lin_mo[i * n_heads * D + j]));
                }
            }

            // Compact winning branch {0, 4, 5, 6} in place and verify byte-exact match against linear store!
            const std::vector<int32_t> win = {0, 4, 5, 6};
            DevVec<int32_t> d_win(win.size());
            d_win.upload(win);
            CHECK_TKN(tkn_mqa_compact_kv(d_kc.ptr, d_vc.ptr, nullptr, pos0, d_win.ptr, 4, 1, D, 0, fmt, stream));
            std::vector<float> wk(4 * D), wv(4 * D);
            for (int i = 0; i < 4; ++i) {
                std::memcpy(&wk[i * D], &h_kt[win[i] * D], D * sizeof(float));
                std::memcpy(&wv[i * D], &h_vt[win[i] * D], D * sizeof(float));
            }
            DevVec<float> dwk(wk.size()), dwv(wv.size());
            dwk.upload(wk); dwv.upload(wv);
            DevVec<uint8_t> ref_kc((pos0 + 4) * rb), ref_vc((pos0 + 4) * rb);
            CHECK_TKN(tkn_kv_store_fmt(d_kp.ptr, d_vp.ptr, ref_kc.ptr, ref_vc.ptr, 0, pos0, 1, D, fmt, stream));
            CHECK_TKN(tkn_kv_store_fmt(dwk.ptr, dwv.ptr, ref_kc.ptr, ref_vc.ptr, pos0, 4, 1, D, fmt, stream));
            CHECK_HIP(hipStreamSynchronize(stream));
            std::vector<uint8_t> got_k((pos0 + T) * rb), exp_k((pos0 + 4) * rb);
            d_kc.download(got_k); ref_kc.download(exp_k);
            if (std::memcmp(got_k.data(), exp_k.data(), (pos0 + 4) * rb) != 0) {
                std::fprintf(stderr, "Tree KV compaction mismatch for fmt=%d\n", fmt);
                return 1;
            }
        }
        std::printf("[PASS] tree verify parity (T=7, 3 branches, GDP + MQA FP16/INT8 + KV compact): gdp_diff=%.2e mqa_diff=%.2e\n",
                    gdp_max_diff, mqa_max_diff);
        if (gdp_max_diff > 1e-5f || mqa_max_diff > 1e-5f) {
            std::fprintf(stderr, "Tree verify parity failed!\n");
            return 1;
        }
    }

    CHECK_TKN(tkn_blas_destroy(blas));
    CHECK_HIP(hipStreamDestroy(stream));
    std::printf("ALL NEMOCHONK KERNEL PARITY TESTS PASSED\n");
    return 0;
}
