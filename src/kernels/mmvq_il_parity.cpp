// mmvq_il_parity.cpp — the interleaved multi-column MMVQ path's bitwise contract, standalone (fork F4, Eddoursul;
// the HIP wave32 port of #6). Every native_mmvq_il call must produce native_mmvq's output bit for bit — the
// contract the CUDA original held by construction, which this re-proves on the card it runs on. Exit 0: every
// comparison matched. Exit 3: no usable GPU, or the IL path reports itself unsupported engine-wide (skip, the
// ctest convention). Exit 1: a mismatch, printed with its type / shape / column count.
//
//     ./mmvq_il_parity                 the shapes a qwen4-30B-class drafter and verifier hit, every IL type
//     ./mmvq_il_parity --shapes 2048x2048x4,...   replace the shape list (n_in x n_out x nc)
//     ./mmvq_il_parity --bench --emit-table      time rows {0,1,2,4,8} per (type, ncols) and print the kIlRows
//                                              block docs/MMVQ_IL_TABLE.md's procedure feeds back
//
// The comparisons are over synthetic Q8_1 activations — the parity is in the reduction reduction order and the! layout
// reads, which no real model's weights change. Types outside native_mmvq_il_supported's set are still called:
// there the dispatch falls back to native_mmvq, and an inequality would mean the fall-through broke.
#include <cuda_runtime.h>

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/verify_wide.hpp"

namespace {

bool check(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return true;
    std::fprintf(stderr, "mmvq_il_parity: %s: %s\n", what, cudaGetErrorString(e));
    std::exit(1);
}

// One Q8_1 activation row in the library's bytes: half2 ds (scale, min-offset), then 32 int8 quantisations.
struct Q81 {
    _Float16 d, dmin;
    int8_t qs[32];
};
static_assert(sizeof(Q81) == 36, "the layout native_quantize_q8_1 writes");

// A deterministic xorshift: the same bytes on every run, so two runs' failures line up.
uint64_t rng_s = 88172645463325252ull;
uint32_t rnd() {
    rng_s ^= rng_s << 13;
    rng_s ^= rng_s >> 7;
    rng_s ^= rng_s << 17;
    return uint32_t(rng_s >> 32);
}

void fill_q81(std::vector<Q81>& v) {
    for (auto& b : v) {
        for (auto& q : b.qs) q = int8_t(int(rnd() & 255u) - 128);
        b.d = _Float16(0.0009f + float(rnd() % 4096) * 1e-6f);   // finite, positive: no NaN to settle
        b.dmin = _Float16(0.f);
    }
}

// The weight types' on-device sizes, for the allocation: the caller-side helper the engine itself uses.
std::vector<uint8_t> host_weights(int type, int n_in, int n_out) {
    const std::size_t bytes = strata::kernels::native_mmvq_weight_bytes(type, n_in, n_out);
    std::vector<uint8_t> w(bytes);
    for (auto& b : w) b = uint8_t(rnd() & 255u);   // parity is about the reads, not the values' sense
    for (std::size_t i = 0; i + 1 < w.size(); i += 2) w[i + 1] = uint8_t(w[i + 1] & 0x1fu);   // NaN-free halves
    return w;
}

// One (type, n_in, n_out, ncols) comparison. Returns the mismatch description, or empty when the outputs match.
std::string compare_one(int type, int n_in, int n_out, int nc, bool verbose) {
    using namespace strata::kernels;
    if (n_in % 32) return {};   // not a shape the kernels see
    const std::size_t x_bytes = std::size_t(nc) * (n_in / 32) * sizeof(Q81);
    std::vector<Q81> hx(std::size_t(nc) * (n_in / 32));
    fill_q81(hx);
    const std::vector<uint8_t> hw = host_weights(type, n_in, n_out);

    cudaStream_t cs = nullptr;
    check(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking), "stream");
    void *dx = nullptr, *dw = nullptr, *dxil = nullptr, *dy_plain = nullptr, *dy_il = nullptr;
    const std::size_t nq = std::size_t(nc) * n_out;
    check(cudaMalloc(&dx, x_bytes), "malloc x");
    check(cudaMalloc(&dw, hw.size()), "malloc w");
    check(cudaMalloc(&dxil, native_q8_1_il_bytes(n_in, nc)), "malloc xil");
    check(cudaMalloc(&dy_plain, std::size_t(16) * n_out * 4), "malloc y plain");   // slot (nc-1) * 4 * n_out, as
    check(cudaMalloc(&dy_il, std::size_t(16) * n_out * 4), "malloc y il");          //   the selftest's: 12 was short
    check(cudaMemcpy(dx, hx.data(), x_bytes, cudaMemcpyHostToDevice), "copy x");
    check(cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice), "copy w");
    if (nc >= 2) native_q8_1_interleave(dx, dxil, n_in, nc, cs);
    try {
        native_mmvq(type, dw, dx, (float*) dy_plain, n_in, n_out, nc, cs);
        native_mmvq_il(type, dw, dx, dxil, (float*) dy_il, n_in, n_out, nc, cs);
    } catch (const std::invalid_argument& e) {   // a type the plain dispatcher itself declines: nothing to compare
        cudaStreamDestroy(cs); cudaFree(dx); cudaFree(dw); cudaFree(dxil); cudaFree(dy_plain); cudaFree(dy_il);
        if (verbose) std::printf("  skip type %2d  %5dx%-5d nc %d  (%s)\n", type, n_in, n_out, nc, e.what());
        return {};
    }
    check(cudaStreamSynchronize(cs), "sync");
    cudaStreamDestroy(cs);

    std::vector<float> a(nq), b(nq);
    check(cudaMemcpy(a.data(), dy_plain, nq * 4, cudaMemcpyDeviceToHost), "read y plain");
    check(cudaMemcpy(b.data(), dy_il, nq * 4, cudaMemcpyDeviceToHost), "read y il");
    cudaFree(dx); cudaFree(dw); cudaFree(dxil); cudaFree(dy_plain); cudaFree(dy_il);
    check(cudaGetLastError(), "leak check");

    const bool bit = std::memcmp(a.data(), b.data(), nq * 4) == 0;
    if (bit) {
        if (verbose)
            std::printf("  ok   type %2d  %5dx%-5d nc %d   (il: %s)\n", type, n_in, n_out, nc,
                        native_mmvq_il_supported(type, nc, n_out) ? "own kernel" : "fall-through");
        return {};
    }
    std::size_t i = 0;
    while (i < nq && std::memcmp(&a[i], &b[i], 4) == 0) ++i;
    char buf[160];
    std::snprintf(buf, sizeof buf, "type %d, %d x %d, %d columns: element %zu plain %g (0x%08x) vs il %g (0x%08x)",
                  type, n_in, n_out, nc, i, a[i], (unsigned) *reinterpret_cast<uint32_t*>(&a[i]), b[i],
                  (unsigned) *reinterpret_cast<uint32_t*>(&b[i]));
    return std::string(buf);
}

// --bench: the rows sweep docs/MMVQ_IL_TABLE.md's procedure runs, printing a kIlRows candidate per (type, shape):
// times rows {0,1,2,4,8} over `iters` calls, and the plain path's time for the speedup the doc quotes.
void bench_one(int type, int n_in, int n_out) {
    using namespace strata::kernels;
    if (n_in % 32) return;
    constexpr int iters = 60;
    const int cands[] = {0, 1, 2, 4, 8};
    std::printf("    {%2d, {{", type);
    bool first = true;
    for (int nc = 2; nc <= 4; ++nc) {
        const std::size_t x_bytes = std::size_t(nc) * (n_in / 32) * sizeof(Q81);
        std::vector<Q81> hx(std::size_t(nc) * (n_in / 32));
        fill_q81(hx);
        const std::vector<uint8_t> hw = host_weights(type, n_in, n_out);
        void *dx = nullptr, *dw = nullptr, *dxil = nullptr, *dy = nullptr;
        check(cudaMalloc(&dx, x_bytes), "bench malloc");
        check(cudaMalloc(&dw, hw.size()), "bench malloc w");
        check(cudaMalloc(&dxil, native_q8_1_il_bytes(n_in, nc)), "bench malloc il");
        check(cudaMalloc(&dy, std::size_t(nc) * n_out * 4), "bench malloc y");
        check(cudaMemcpy(dx, hx.data(), x_bytes, cudaMemcpyHostToDevice), "bench copy");
        check(cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice), "bench copy w");
        cudaStream_t cs = nullptr;
        check(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking), "bench stream");
        if (nc >= 2) native_q8_1_interleave(dx, dxil, n_in, nc, cs);
        double best = 1e30; int best_r = 0;
        for (int r : cands) {
            native_mmvq_il_tune(r);
            for (int i = 0; i < 5; ++i) native_mmvq_il(type, dw, dx, dxil, (float*) dy, n_in, n_out, nc, cs);
            check(cudaDeviceSynchronize(), "bench sync");
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < iters; ++i) native_mmvq_il(type, dw, dx, dxil, (float*) dy, n_in, n_out, nc, cs);
            check(cudaDeviceSynchronize(), "bench sync2");
            const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
            if (us < best) { best = us; best_r = r; }
        }
        native_mmvq_il_tune(0);
        for (int i = 0; i < 5; ++i) native_mmvq(type, dw, dx, (float*) dy, n_in, n_out, nc, cs);
        check(cudaDeviceSynchronize(), "bench sync3");
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) native_mmvq(type, dw, dx, (float*) dy, n_in, n_out, nc, cs);
        check(cudaDeviceSynchronize(), "bench sync4");
        const double plain = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
        std::printf("%s{%d,0,%.2f}", first ? "" : ", ", best_r, plain / best);
        first = false;
        cudaStreamDestroy(cs);
        cudaFree(dx); cudaFree(dw); cudaFree(dxil); cudaFree(dy);
    }
    std::printf("}},\n");
}

int run_t_invariance() {
    using namespace strata::kernels;
    setenv("STRATA_HIP_FAST_DEC", "1", 0);
    setenv("STRATA_Q6_PACKED", "1", 0);
    setenv("TALUS_MMVQ_W32_TS", "1", 0);
    setenv("TALUS_MMVQ_IL_WIDE", "1", 0);
    const int types[] = {8, 12, 13, 14, 21, 23, 10, 11};
    const std::array<int, 2> shapes[] = {
        {2560, 2560}, {2560, 6144}, {2560, 16384},
        {2048, 512},  {2048, 768},  {2048, 2048}, {2048, 4096}, {2048, 10240},
    };
    constexpr int kMaxT = 20;
    int fails = 0, ran = 0;

    cudaStream_t cs = nullptr;
    check(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking), "t-inv stream");

    for (int type : types) {
        for (const auto& sh : shapes) {
            const int n_in = sh[0], n_out = sh[1];
            const std::size_t blk_per_col = std::size_t(n_in / 32);
            std::vector<Q81> hx(std::size_t(kMaxT) * blk_per_col);
            fill_q81(hx);
            const std::vector<uint8_t> hw = host_weights(type, n_in, n_out);

            void *dx = nullptr, *dw = nullptr, *dxil = nullptr;
            float *dy_ref = nullptr, *dy_test = nullptr;
            check(cudaMalloc(&dx, hx.size() * sizeof(Q81)), "malloc dx");
            check(cudaMalloc(&dw, hw.size()), "malloc dw");
            check(cudaMalloc(&dxil, native_q8_1_il_bytes(n_in, 16)), "malloc dxil");
            check(cudaMalloc(&dy_ref, std::size_t(kMaxT) * n_out * sizeof(float)), "malloc ref");
            check(cudaMalloc(&dy_test, std::size_t(kMaxT) * n_out * sizeof(float)), "malloc test");
            check(cudaMemcpy(dx, hx.data(), hx.size() * sizeof(Q81), cudaMemcpyHostToDevice), "copy dx");
            check(cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice), "copy dw");

            const bool packed_q6 = (type == 14 && n_out >= 16384 && native_q6_k_pack(dw, n_in, n_out, "tinv-q6"));

            for (int c = 0; c < kMaxT; ++c) {
                native_mmvq(type, dw, static_cast<const uint8_t*>(dx) + std::size_t(c) * blk_per_col * sizeof(Q81),
                            dy_ref + std::size_t(c) * n_out, n_in, n_out, 1, cs);
            }
            check(cudaStreamSynchronize(cs), "sync ref");
            std::vector<float> ref(std::size_t(kMaxT) * n_out), got(std::size_t(kMaxT) * n_out);
            check(cudaMemcpy(ref.data(), dy_ref, ref.size() * sizeof(float), cudaMemcpyDeviceToHost), "read ref");

            for (int nc = 2; nc <= kMaxT; ++nc) {
                native_mmvq(type, dw, dx, dy_test, n_in, n_out, nc, cs);
                check(cudaStreamSynchronize(cs), "sync mmvq");
                check(cudaMemcpy(got.data(), dy_test, std::size_t(nc) * n_out * sizeof(float), cudaMemcpyDeviceToHost),
                      "read mmvq");
                ++ran;
                if (std::memcmp(ref.data(), got.data(), std::size_t(nc) * n_out * sizeof(float)) != 0) {
                    std::fprintf(stderr, "t-invariance MISMATCH native_mmvq type=%d %dx%d nc=%d\n",
                                 type, n_in, n_out, nc);
                    ++fails;
                }
                if (nc <= 16 && native_mmvq_il_supported(type, nc, n_out)) {
                    native_q8_1_interleave(dx, dxil, n_in, nc, cs);
                    native_mmvq_il(type, dw, dx, dxil, dy_test, n_in, n_out, nc, cs);
                    check(cudaStreamSynchronize(cs), "sync il direct");
                    check(cudaMemcpy(got.data(), dy_test, std::size_t(nc) * n_out * sizeof(float),
                                     cudaMemcpyDeviceToHost), "read il direct");
                    ++ran;
                    if (std::memcmp(ref.data(), got.data(), std::size_t(nc) * n_out * sizeof(float)) != 0) {
                        std::fprintf(stderr, "t-invariance MISMATCH il_direct type=%d %dx%d nc=%d\n",
                                     type, n_in, n_out, nc);
                        ++fails;
                    }
                }
                {
                    const size_t xq_stride = native_q8_1_bytes(n_in, 1);
                    verify_row_chunks(nc, [&](int c0, int c) {
                        const void* xqc = static_cast<const uint8_t*>(dx) + std::size_t(c0) * xq_stride;
                        float* yc = dy_test + std::size_t(c0) * n_out;
                        if (native_mmvq_il_supported(type, c, n_out)) {
                            if (c >= 2) native_q8_1_interleave(xqc, dxil, n_in, c, cs);
                            native_mmvq_il(type, dw, xqc, dxil, yc, n_in, n_out, c, cs);
                        } else {
                            native_mmvq(type, dw, xqc, yc, n_in, n_out, c, cs);
                        }
                    });
                    check(cudaStreamSynchronize(cs), "sync il");
                    check(cudaMemcpy(got.data(), dy_test, std::size_t(nc) * n_out * sizeof(float),
                                     cudaMemcpyDeviceToHost), "read il");
                    ++ran;
                    if (std::memcmp(ref.data(), got.data(), std::size_t(nc) * n_out * sizeof(float)) != 0) {
                        std::fprintf(stderr, "t-invariance MISMATCH il type=%d %dx%d nc=%d\n",
                                     type, n_in, n_out, nc);
                        ++fails;
                    }
                }
            }
            if (packed_q6) native_q6_k_unpack(dw);
            cudaFree(dx); cudaFree(dw); cudaFree(dxil); cudaFree(dy_ref); cudaFree(dy_test);
        }
    }
    cudaStreamDestroy(cs);
    std::printf("mmvq_t_invariance: %d comparisons, %d mismatches\n", ran, fails);
    return fails ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);   // abort() must not swallow the printed history
    using namespace strata::kernels;
    bool do_bench = false;
    bool do_t_inv = false;
    std::vector<std::array<int, 3>> shapes = {
        {2048, 2048, 2}, {2048, 2048, 3}, {2048, 2048, 4},       // the drafter's square projections
        {2048, 768, 2},   {2048, 768, 4},                         // k/v projections at GQA width
        {768, 2048, 2},   {2048, 512, 4},                         // o_proj and the router
        {4096, 4096, 2},  {4096, 1024, 4}, {1024, 4096, 3},       // the 4096-class family
        {2048, 2048, 1},                                          // nc 1: the fall-through, exact as well
        // The gate's live served shapes (the f683c74 set), for the IL-vs-w32-routed arbitration:
        {2560, 2560, 2},  {2560, 2560, 3},  {2560, 2560, 4},       // the drafter's square class, every width
        {2560, 12288, 2}, {2560, 12288, 3}, {2560, 12288, 4},      // q_proj and the draft head's 12288 rows
        {2560, 10240, 2}, {10240, 2560, 3}, {2560, 6144, 4},       // the shared-expert and o_proj classes
        {2560, 40960, 2},                                           // the verify head's full-vocabulary width
    };
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--bench") || !std::strcmp(argv[i], "--emit-table")) do_bench = true;
        else if (!std::strcmp(argv[i], "--t-invariance")) do_t_inv = true;
        else if (!std::strncmp(argv[i], "--shapes", 8)) {
            std::string s = std::strcmp(argv[i], "--shapes") ? argv[i] + 9 : (i + 1 < argc ? argv[i + 1] : "");
            shapes.clear();
            const char* p = s.c_str();
            while (*p) {
                int a = 0, b = 0, c = 0;
                if (std::sscanf(p, "%dx%dx%d", &a, &b, &c) == 3) {
                    shapes.push_back({a, b, c});
                    const char* comma = std::strchr(p, ',');
                    p = comma ? comma + 1 : p + std::strlen(p);
                } else
                    break;
            }
        }
    }
    if (do_t_inv) return run_t_invariance();
    if (!std::getenv("MMVQ_IL_PARITY_W32")) setenv("STRATA_MMVQ_W32", "0", 1);   // reference = multi's sums
    const int types[] = {23, 12, 13, 14, 8, 10, 11};   // IQ4_XS, Q4_K, Q5_K, Q6_K, Q8_0, Q2_K, Q3_K

    if (!native_mmvq_il_supported(14, 2, 16384) && !native_mmvq_il_supported(23, 4, 512)) {
        std::fprintf(stderr,
                     "mmvq_il_parity: the interleaved path reports itself unsupported on this device (il_cc() "
                     "0, or every table empty) - skipping\n");
        return 3;
    }

    if (do_bench) {
        std::printf("// mmvq_il_parity --bench --emit-table, this card. {r, cg, speedup-vs-native_mmvq} per nc 2,3,4.\n");
        for (int type : types)
            for (auto sh : shapes)
                if (sh[2] >= 2) {
                    bench_one(type, sh[0], sh[1]);
                    break;   // one sweep per type, at the first qualifying shape
                }
        return 0;
    }

    int fails = 0, ran = 0;
    for (int type : types)
        for (auto sh : shapes) {
            const std::string bad = compare_one(type, sh[0], sh[1], sh[2], true);
            ++ran;
            if (!bad.empty()) {
                std::fprintf(stderr, "mmvq_il_parity: MISMATCH %s\n", bad.c_str());
                ++fails;
            }
        }
    std::printf("mmvq_il_parity: %d comparisons, %d mismatches\n", ran, fails);
    return fails ? 1 : 0;
}
