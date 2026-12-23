// tests/hip/mmq_few_bench.cu - upstream's few-row MMQ (#32224, RDNA3/4 WMMA; mmq-few.cu is compiled into strata_mmq)
// against the regular MMQ path (strata::prefill::mmq, mul_mat_q_case through q8_1 activations): eligibility per
// upstream's own gate, agreement on random-but-structurally-valid expert blocks, and timing at small column counts -
// the data for the STRATA_PF_FEWMMQ complement decision.  One expert product per cell: src0 [K, N] in the pack's
// type, src1 F32 [K, T], dst F32 [N, T]; T is what a prompt ubatch gives one expert (the WMMA path takes no ids and
// caps the columns: Q4_K/Q6_K/IQ4_NL up to 16, Q5_K up to 8 on gfx1151).
#include "strata/prefill/moe_mmq.hpp"

#include "mmq-few.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

constexpr int64_t kK = 2048;   // one expert's input width (a prompt-path shape, not a model constant)
constexpr int64_t kN = 768;    // its output rows
constexpr int kWarmup = 3, kIters = 10;

struct Types { ggml_type t; const char* name; bool d_last; bool k_two_scales; };
// random bytes make every f16 scale field a NaN half, so each block's scales are overwritten with positive normal
// halves (the rest of the block may stay random: both paths read the same weights, and the comparison is between
// them, not against a float reference).  The K-quants carry two: d at 0 and dmin at 2 in this pin.
const Types kTypes[] = {
    {GGML_TYPE_Q4_K, "Q4_K", false, true}, {GGML_TYPE_Q5_K, "Q5_K", false, true},
    {GGML_TYPE_Q6_K, "Q6_K", true, false},  {GGML_TYPE_IQ4_NL, "IQ4_NL", false, false},   // this pin: d first, no sign array
};

void* aligned(size_t n) {
    void* p = nullptr;
    if (posix_memalign(&p, 256, n) != 0) { std::fprintf(stderr, "oom\n"); std::exit(1); }
    return p;
}

double time_ms(void (*run)(void*), void* arg) {
    for (int i = 0; i < kWarmup; ++i) run(arg);
    cudaDeviceSynchronize();
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kIters; ++i) run(arg);
    cudaDeviceSynchronize();
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / kIters;
}

struct Cell {
    const Types* ty;
    ggml_backend_cuda_context* ctx;
    ggml_tensor src0, src1, dst;
    void* w; int64_t row_bytes;
    float* x; void* xq; float* out_few; float* out_reg;   // all device buffers
    int32_t* bounds;
    strata::prefill::mmq::Context* mmq_ctx;
    int T;
};

void run_few(void* a) {
    Cell& c = *(Cell*) a;
    ggml_cuda_mul_mat_q_few(*c.ctx, &c.src0, &c.src1, nullptr, &c.dst, nullptr);
}

void run_reg(void* a) {
    Cell& c = *(Cell*) a;
    strata::prefill::mmq::Product p;
    p.w = c.w; p.type = (int) c.ty->t; p.w_rows = kN; p.w_cols = kK;
    p.expert_bytes = kN * c.row_bytes; p.n = 1; p.xq = c.xq; p.bounds = c.bounds; p.ids = nullptr;
    p.total_rows = c.T; p.max_rows = c.T; p.dst = c.out_reg; p.ld_dst = kN;
    c.mmq_ctx->run(p, nullptr);
}

void set_tensor(ggml_tensor& t, ggml_type type, const void* data, int64_t ne0, int64_t ne1, size_t nb0, size_t nb1) {
    std::memset(&t, 0, sizeof t);
    t.type = type;
    t.data = const_cast<void*>(data);
    t.ne[0] = ne0; t.ne[1] = ne1; t.ne[2] = 1; t.ne[3] = 1;
    t.nb[0] = nb0; t.nb[1] = nb1; t.nb[2] = nb1 * (size_t) ne1; t.nb[3] = t.nb[2];
}

}  // namespace

int main() {
    const int cc = ggml_cuda_info().devices[0].cc;
    std::printf("few-row MMQ bench: gfx cc %08x, K %lld N %lld, %d iters after %d warmup\n", cc, (long long) kK,
                (long long) kN, kIters, kWarmup);
    std::printf("%-7s %4s %10s %12s %10s %9s %10s %8s\n", "type", "T", "eligible", "maxabs diff", "rel", "rel rms",
                "ms few/reg", "speedup");
    std::printf("rows with ms few = 0 are ineligible for the few path (diff columns meaningless there); per-element rel\n"
                "explodes on cancellation-near-zero outputs, so judge agreement by rel rms (few's in-kernel q8_1 rounds\n"
                "activations slightly differently from the shared quantizer: ~2e-4 K-quants, ~2e-7 the rest)\n");

    std::mt19937 rng(1234);
    ggml_backend_cuda_context ctx(0);
    strata::prefill::mmq::Context mmq_ctx;

    for (const Types& ty : kTypes) {
        const int64_t tsz = ggml_type_size(ty.t), qk = ggml_blck_size(ty.t);
        const int64_t row_bytes = (kK / qk) * tsz;
        void* w = aligned((size_t) kN * row_bytes);   // host fill, then staged to the device once per type
        std::uniform_int_distribution<int> byte(0, 255);
        uint8_t* wb = (uint8_t*) w;
        for (int64_t i = 0; i < kN * row_bytes; ++i) wb[i] = (uint8_t) byte(rng);
        const int d_off = ty.d_last ? tsz - 2 : 0;
        for (int64_t r = 0; r < kN; ++r)
            for (int64_t b = 0; b < kK / qk; ++b) {
                for (int h = 0; h < (ty.k_two_scales ? 2 : 1); ++h) {   // K-quants: d and dmin; dmin zeroed so both
                    const uint16_t d = h == 1 && ty.k_two_scales ? 0     // interpretations of it agree exactly
                        : (uint16_t) (0x2C00 | (rng() & 0x3FF));   // positive normal halves, ~6e-2..1.2e-1
                    std::memcpy(wb + r * row_bytes + b * tsz + d_off + 2 * h, &d, 2);
                }
            }
        void* dw = nullptr;
        cudaMalloc(&dw, (size_t) kN * row_bytes);
        cudaMemcpy(dw, w, (size_t) kN * row_bytes, cudaMemcpyHostToDevice);

        int32_t* bounds = nullptr;   // {0, T} per cell: the expert covers exactly that cell's rows
        cudaMalloc(&bounds, 2 * sizeof(int32_t));

        for (int T : {2, 4, 8, 16}) {
            Cell c{};
            c.ty = &ty; c.ctx = &ctx; c.w = dw; c.row_bytes = row_bytes; c.mmq_ctx = &mmq_ctx; c.T = T;
            strata::prefill::mmq::set_bounds(bounds, T, nullptr);
            c.bounds = bounds;
            float* xh = (float*) aligned((size_t) kK * T * sizeof(float));   // host fill, staged per row count
            std::uniform_real_distribution<float> val(-1.0f, 1.0f);
            for (int64_t i = 0; i < kK * T; ++i) xh[i] = val(rng);
            float* dx = nullptr;
            cudaMalloc(&dx, (size_t) kK * T * sizeof(float));
            cudaMemcpy(dx, xh, (size_t) kK * T * sizeof(float), cudaMemcpyHostToDevice);   // xh stays for the ref check
            c.x = dx;
            void* xqd = nullptr;   // quantize and both products touch xq only from the device
            cudaMalloc(&xqd, strata::prefill::mmq::q8_bytes(T, kK));
            c.xq = xqd;
            strata::prefill::mmq::quantize(c.x, nullptr, c.xq, (int) ty.t, kK, kK, T, nullptr);
            cudaDeviceSynchronize();
            float* out_few_d = nullptr; float* out_reg_d = nullptr;
            cudaMalloc(&out_few_d, (size_t) kN * T * sizeof(float));
            cudaMalloc(&out_reg_d, (size_t) kN * T * sizeof(float));
            cudaMemset(out_few_d, 0, (size_t) kN * T * sizeof(float));   // a path that skips rows shows up as 0, not garbage
            cudaMemset(out_reg_d, 0, (size_t) kN * T * sizeof(float));
            c.out_few = out_few_d; c.out_reg = out_reg_d;
            set_tensor(c.src0, ty.t, dw, kK, kN, tsz, (size_t) row_bytes);
            set_tensor(c.src1, GGML_TYPE_F32, dx, kK, T, sizeof(float), (size_t) kK * sizeof(float));
            set_tensor(c.dst, GGML_TYPE_F32, out_few_d, kN, T, sizeof(float), (size_t) kN * sizeof(float));

            const bool ok = ggml_cuda_should_use_mmq_few(&c.src0, &c.src1, nullptr, &c.dst, cc);
            double ms_few = 0.0, ms_reg = time_ms(run_reg, &c);
            c.dst.data = out_few_d;
            if (ok) {
                ggml_cuda_mul_mat_q_few(ctx, &c.src0, &c.src1, nullptr, &c.dst, nullptr);
                cudaDeviceSynchronize();
                ms_few = time_ms(run_few, &c);
            }

            // compare on the host: both results staged back
            float* out_few = (float*) aligned((size_t) kN * T * sizeof(float));
            float* out_reg = (float*) aligned((size_t) kN * T * sizeof(float));
            cudaMemcpy(out_few, out_few_d, (size_t) kN * T * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(out_reg, out_reg_d, (size_t) kN * T * sizeof(float), cudaMemcpyDeviceToHost);
            double max_abs = 0.0, max_rel = 0.0; int n_inf_few = 0, n_inf_reg = 0;
            double err_sq = 0.0, out_sq = 0.0;   // RMS-normalized agreement: robust to the cancellation that makes
            for (int64_t i = 0; i < kN * T; ++i) {   // per-element relative error explode near zero on random data
                const bool bad_few = !std::isfinite(out_few[i]), bad_reg = !std::isfinite(out_reg[i]);
                n_inf_few += bad_few; n_inf_reg += bad_reg;
                if (bad_few || bad_reg) continue;
                const double d = std::fabs((double) out_few[i] - out_reg[i]);
                err_sq += d * d; out_sq += (double) out_reg[i] * out_reg[i];
                max_abs = std::max(max_abs, d);
                if (std::fabs(out_reg[i]) > 1e-6) max_rel = std::max(max_rel, d / std::fabs(out_reg[i]));
            }
            const double rel_rms = out_sq > 0 ? std::sqrt(err_sq / out_sq) : 0.0;
            std::printf("%-7s %4d %10s %12.3e %10.3e %9.2e %5.3f/%-5.3f %8.2fx  nonfinite few/reg: %d/%d\n", ty.name, T,
                        ok ? "yes" : "no", max_abs, max_rel, rel_rms, ms_few, ms_reg,
                        ms_reg / (ms_few > 0 ? ms_few : 1.0), n_inf_few, n_inf_reg);
            std::fflush(stdout);
            free(out_few); free(out_reg); free(xh);
            cudaFree(dx); cudaFree(xqd); cudaFree(out_few_d); cudaFree(out_reg_d);
        }
        cudaFree(bounds);
        cudaFree(dw);
        free(w);
    }
    return 0;
}
