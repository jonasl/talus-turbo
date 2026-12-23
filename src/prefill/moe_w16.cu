// src/prefill/moe_w16.cu - dispatcher for moe_w16_nat_gu.cu, moe_w16_nat_d.cu, moe_w16_mq_gu.cu, moe_w16_mq_d.cu.
// Split into 4 kernel TUs for parallel compilation (-j); kernel definitions live in moe_w16_kernel.cuh.
// Copyright (c) 2026 nsbradley88
// SPDX-License-Identifier: MIT
#include "moe_w16_kernel.cuh"

namespace strata::prefill::fused {

namespace {
size_t tiles_at(int n_expert) { return ((size_t) (4 * n_expert + 2) * 4 + 15) / 16 * 16; }
Tables tables(void* scratch, int n_expert) {
    int32_t* p = (int32_t*) scratch;
    return {p, p + n_expert, p + 2 * n_expert + 1, p + 3 * n_expert + 1, (int2*) ((uint8_t*) scratch + tiles_at(n_expert))};
}
int sms() {
    static int n = [] {
        hipDeviceProp_t p{};
        int dev = 0;
        if (hipGetDevice(&dev) != hipSuccess || hipGetDeviceProperties(&p, dev) != hipSuccess) return 0;
        return p.multiProcessorCount;
    }();
    return n;
}
}  // namespace

static int g_w16v = [] { const char* v = std::getenv("TALUS_PF_W16_V"); return v ? std::atoi(v) & 7 : 0; }();
void w16_bench_set_v(int v) { g_w16v = v & 7; }

void w16_host_iq3s_grid(uint32_t* out) {
    if (hipMemcpyFromSymbol(out, HIP_SYMBOL(iq3s_grid), 512 * sizeof(uint32_t)) != hipSuccess) std::memset(out, 0, 2048);
}

static bool w16_gu_supported(int t) {
    return t == T_IQ3_S || (kW16KqDownGeo && (t == T_Q4_K || t == T_Q5_K));
}
static bool w16_d_supported(int t) {
    return t == T_IQ4_NL || (kW16KqDownGeo && (t == T_Q4_K || t == T_Q5_K || t == T_Q6_K));
}

bool w16_enabled(int gu_type, int d_type) {
    // the tune row's pf_w16: 0 not allowed, 1 opt-in (STRATA_PF_W16=1), 2 on by default (STRATA_PF_W16=0 = kill switch)
    static const int mode = talus::prefill::tp_tune_current().pf_w16;
    static const bool on = [] {
        const char* v = std::getenv("STRATA_PF_W16");
        return v != nullptr ? v[0] == '1' : talus::prefill::tp_tune_current().pf_w16 >= 2;
    }();
    return on && mode != 0 && w16_gu_supported(gu_type) && w16_d_supported(d_type);
}

bool experts_native_w16(const Batch& b, const NativeGeom& g, int n_expert, int64_t n, const void* scratch, const void* xa,
                        const int32_t* src, void* ha, float* dm, void* stream, int phase, bool force, bool d16) {
    if (!(force || w16_enabled(g.gu_type, g.d_type)) || !w16_gu_supported(g.gu_type) || !w16_d_supported(g.d_type)) return false;
    if (b.e1 <= b.e0 || n <= 0) return true;
    const talus::prefill::TpTune& tu = talus::prefill::tp_tune_current();
    if (tu.pf_w16 == 0 && !force) return false;
    static const int env_min = [] { const char* v = std::getenv("STRATA_PF_W16_MIN"); return v ? std::atoi(v) : -1; }();
    if (!force && n < (int64_t) n_expert * (env_min >= 0 ? env_min : tu.pf_w16_min_rows)) return false;
    const hipStream_t s = (hipStream_t) stream;
    const Tables tb = tables(const_cast<void*>(scratch), n_expert);
    static const bool dbg = std::getenv("STRATA_PF_W16_DEBUG") != nullptr;
    static int ncall = 0;
    if (dbg && ncall < 200) {
        ++ncall;
        std::fprintf(stderr, "w16: experts [%d, %d) n %lld\n", b.e0, b.e1, (long long) n);
    }
    const int64_t tiles = (n + TR - 1) / TR + (b.e1 - b.e0);
    static const int env_per = [] { const char* v = std::getenv("STRATA_PF_W16_BLOCKS"); return v ? std::atoi(v) : 0; }();
    static const int env_bm = [] { const char* v = std::getenv("STRATA_PF_W16_BM"); return v ? std::atoi(v) : -1; }();
    const int64_t mean = n / std::max(1, n_expert);
    auto pick = [&](int t) { const int v = env_bm >= 0 ? env_bm : t; return v == 64 ? 64 : v == 128 ? 128 : (mean >= 32 ? 128 : 64); };
    static const int env_gu = [] { const char* v = std::getenv("STRATA_PF_W16_BM_GU"); return v ? std::atoi(v) : -1; }();
    const int bm_gu = env_gu > 0 ? (env_gu == 128 ? 128 : 64) : pick(tu.pf_w16_bm_gu), bm_d = pick(tu.pf_w16_bm_d);
    constexpr int64_t kNfbGu = W16_FF / (WROWS / 2);
    constexpr int64_t kNfbD = W16_EMBD / WROWS;
    auto per_of = [&](int bm) { return env_per > 0 ? env_per : bm == 128 ? tu.pf_w16_blocks128 : tu.pf_w16_blocks; };
    auto grid = [&](int bm, int64_t nfb) {
        const int per = per_of(bm);
        return (unsigned) std::min<int64_t>(tiles * nfb, per > 0 ? (int64_t) sms() * per : tiles * nfb);
    };
    const unsigned g_gu = grid(bm_gu, kNfbGu), g_d = grid(bm_d, kNfbD);
    static const bool ncmp_env = [] { const char* v = std::getenv("TALUS_PF_W16_NCMP"); return v == nullptr || v[0] != '0'; }();
    const bool ncmp_gu = ncmp_env && per_of(bm_gu) == 0 && (b.e1 - b.e0) <= 512;
    const bool ncmp_d = ncmp_env && per_of(bm_d) == 0 && (b.e1 - b.e0) <= 512;
    const dim3 gc_gu((unsigned) kNfbGu, (unsigned) ((n + bm_gu - 1) / bm_gu + (b.e1 - b.e0)), 1u);
    const dim3 gc_d((unsigned) kNfbD, (unsigned) ((n + bm_d - 1) / bm_d + (b.e1 - b.e0)), 1u);
    static const bool bf = [] { const char* v = std::getenv("STRATA_PF_W16_BF16"); return v && v[0] == '1'; }();
    static const int diag = [] { const char* v = std::getenv("STRATA_PF_W16_DIAG"); return v ? std::atoi(v) : 0; }();
    const int w16v = g_w16v;
    const uint8_t* xa8 = (const uint8_t*) xa;
    uint8_t* ha8 = (uint8_t*) ha;
    MqArgs mq_d;
    mq_d.dst16 = d16 ? 1 : 0;
    const bool h = !bf;
    if (phase != 2) w16_launch_native_gu(g.gu_type, bm_gu, h, diag, w16v, ncmp_gu, g_gu, gc_gu, b, g, tb, xa8, src, ha8, s);
    if (phase != 1) w16_launch_native_d(g.d_type, bm_d, h, diag, w16v, ncmp_d, g_d, gc_d, b, g, tb, ha8, src, dm, mq_d, s);
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) {
        std::fprintf(stderr, "prefill experts (bf16): %s\n", hipGetErrorString(e));
        std::exit(1);
    }
    return true;
}

}  // namespace strata::prefill::fused

namespace talus::prefill {

bool moe_w16_enabled(int type) {
    static const bool on = [] { const char* v = std::getenv("STRATA_PF_W16_MOE"); return v != nullptr && v[0] == '1'; }();
    return on && (type == GGML_TYPE_IQ2_S || type == GGML_TYPE_IQ3_S || type == GGML_TYPE_IQ4_NL || type == GGML_TYPE_IQ2_XXS ||
                  type == GGML_TYPE_IQ3_XXS) && tp_tune_current().pf_w16 != 0;
}

static int w16_ft() {
    static const int v = [] { const char* e = std::getenv("TALUS_W16_FT"); return e && e[0] == '1' ? 1 : 0; }();
    return v;
}
bool moe_gemm_w16(const MoeProduct& p, void* stream, bool force) {
    namespace F = strata::prefill::fused;
    if (!(force || moe_w16_enabled(p.type))) return false;
    const bool gu = p.w_up != nullptr;
    const int t = p.type;
    const bool cov = t == GGML_TYPE_IQ2_S || t == GGML_TYPE_IQ3_S || t == GGML_TYPE_IQ2_XXS || t == GGML_TYPE_IQ3_XXS ||
                     (!gu && t == GGML_TYPE_IQ4_NL);
    if (!cov) return false;
    if (p.n % (gu ? 128 : 256) != 0 || p.k % (t == GGML_TYPE_IQ4_NL ? 128 : 256) != 0 || p.k <= 0) return false;
    if (p.max_rows <= 0 || p.n_experts <= 0 || p.total_rows <= 0) return false;
    static const int env_min = [] { const char* v = std::getenv("STRATA_PF_W16_MOE_MIN"); return v ? std::atoi(v) : -1; }();
    if (!force && p.total_rows < (int64_t) p.n_experts * (env_min >= 0 ? env_min : tp_tune_current().pf_w16_moe_min_rows)) {
        TALUS_VTRACE("pf_moe_w16", "below_min", t, gu ? 1 : 0, p.n_experts > 1 ? 1 : 0, env_min >= 0 ? env_min : tp_tune_current().pf_w16_moe_min_rows);
        return false;
    }
    const int bb = t == GGML_TYPE_IQ2_S ? 82 : t == GGML_TYPE_IQ3_S ? 110 : t == GGML_TYPE_IQ2_XXS ? 66 : t == GGML_TYPE_IQ3_XXS ? 98 : 18;
    const int bv = t == GGML_TYPE_IQ4_NL ? 32 : 256;
    F::MqArgs a;
    a.w = (const uint8_t*) p.w;
    a.up_delta = gu ? (int64_t) ((const uint8_t*) p.w_up - (const uint8_t*) p.w) : 0;
    a.expert_bytes = p.expert_bytes;
    a.row_bytes = (uint32_t) (p.k / bv * bb);
    a.k = p.k;
    a.xq = (const uint8_t*) p.xq;
    a.xstride = (uint32_t) (p.total_rows * F::MQ_XB);
    a.bounds = p.bounds;
    a.ids = p.ids;
    a.dst = p.dst;
    a.ldd = p.ld_dst;
    a.limit = p.swiglu_limit;
    a.n_experts = p.n_experts;
    a.ft = w16_ft();
    const uint64_t ad = (uint64_t) (a.up_delta < 0 ? -a.up_delta : a.up_delta);
    const bool u2 = gu && p.expert_bytes + ad + 8 > 0x7fffffffull;
    if (p.expert_bytes + 8 > 0x7fffffffull || (uint64_t) p.total_rows * F::MQ_XB * (p.k / 128) > 0xffffffffull) return false;
    static const int env_bm = [] { const char* v = std::getenv("STRATA_PF_W16_BM"); return v ? std::atoi(v) : -1; }();
    static const bool bf = [] { const char* v = std::getenv("STRATA_PF_W16_BF16"); return v && v[0] == '1'; }();
    const int64_t mean = p.total_rows / p.n_experts;
    const int bm = env_bm == 64 ? 64 : env_bm == 128 ? 128 : (mean >= 64 ? 128 : 64);
    const hipStream_t s = (hipStream_t) stream;
    const dim3 grid((unsigned) ((p.max_rows + bm - 1) / bm), (unsigned) (p.n / (gu ? 128 : 256)), (unsigned) p.n_experts);
    static const bool cmp = [] { const char* v = std::getenv("TALUS_W16_CMP"); return v == nullptr || v[0] != '0'; }();
    const bool use_cmp = cmp && p.n_experts <= 512;
    TALUS_VTRACE("pf_moe_w16", "mq", t, gu ? 1 : 0, bm * 100 + (use_cmp ? 10 : 0) + (bf ? 1 : 0) + (u2 ? 2 : 0), w16_ft());
    const dim3 gridc((unsigned) (p.n / (gu ? 128 : 256)), (unsigned) ((p.total_rows + bm - 1) / bm + p.n_experts), 1u);
    if (gu) F::w16_launch_mq_gu(t, bf, bm, use_cmp, u2, grid, gridc, a, s);
    else F::w16_launch_mq_d(t, bf, bm, use_cmp, grid, gridc, a, s);
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) {
        std::fprintf(stderr, "prefill experts (bf16, tp_moe contract): %s\n", hipGetErrorString(e));
        std::exit(1);
    }
    return true;
}

int g_w16_ed16 = 0;   // set by tkg_w16_moe_down when its rows are fp16, taken by the combine
namespace {
bool w16_glm_launch(int t, bool gu, bool u2, int64_t total_rows, int n, int n_experts, const strata::prefill::fused::MqArgs& a,
                    hipStream_t s) {
    namespace F = strata::prefill::fused;
    static const int env_bm = [] { const char* v = std::getenv("STRATA_PF_W16_BM"); return v ? std::atoi(v) : -1; }();
    const int64_t mean = total_rows / n_experts;
    const int bm = env_bm == 64 ? 64 : env_bm == 128 ? 128 : (mean >= 32 ? 128 : 64);
    const dim3 g((unsigned) (n / (gu ? 128 : 256)), (unsigned) ((total_rows + bm - 1) / bm + n_experts), 1u);
    TALUS_VTRACE("pf_w16_glm", gu ? "gu_q8" : (a.dst16 ? "down_f16" : "down"), t, bm, u2 ? 1 : 0, a.ft);
    return gu ? F::w16_launch_glm_gu(t, u2, bm, g, a, s) : F::w16_launch_glm_d(t, bm, g, a, s);
}
bool w16_glm_on(int type, int64_t total_rows, int n_experts) {
    static const bool on = [] { const char* v = std::getenv("TALUS_W16_GLMQ"); return v == nullptr || v[0] != '0'; }();
    if (!on || !moe_w16_enabled(type) || n_experts <= 0 || n_experts > 512 || total_rows <= 0) return false;
    if (type != GGML_TYPE_IQ2_S && type != GGML_TYPE_IQ3_S) return false;
    static const int env_min = [] { const char* v = std::getenv("STRATA_PF_W16_MOE_MIN"); return v ? std::atoi(v) : -1; }();
    return total_rows >= (int64_t) n_experts * (env_min >= 0 ? env_min : tp_tune_current().pf_w16_moe_min_rows);
}
int w16_bb(int t) { return t == GGML_TYPE_IQ2_S ? 82 : 110; }
}  // namespace

}  // namespace talus::prefill

extern "C" int tkg_w16_moe_gu_q8(int type, const void* w_gate, const void* w_up, size_t expert_bytes, int n_ff, int n_embd,
                                 int n_experts, const void* xq, const int32_t* src, int64_t n_src_rows, const int32_t* bounds,
                                 int64_t total_rows, void* hq, float limit, void* stream) {
    using namespace talus::prefill;
    namespace F = strata::prefill::fused;
    if (!w16_glm_on(type, total_rows, n_experts) || n_ff % 128 || n_embd % 256) return -1;
    if (expert_bytes + 8 > 0x7fffffffull || (uint64_t) n_src_rows * F::MQ_XB * (n_embd / 128) > 0xffffffffull ||
        (uint64_t) total_rows * F::MQ_XB * (n_ff / 128) > 0xffffffffull)
        return -1;
    F::MqArgs a;
    a.w = (const uint8_t*) w_gate;
    a.up_delta = (int64_t) ((const uint8_t*) w_up - (const uint8_t*) w_gate);
    a.expert_bytes = expert_bytes;
    a.row_bytes = (uint32_t) (n_embd / 256 * w16_bb(type));
    a.k = n_embd;
    a.xq = (const uint8_t*) xq;
    a.xstride = (uint32_t) (n_src_rows * F::MQ_XB);
    a.bounds = bounds;
    a.limit = limit;
    a.n_experts = n_experts;
    a.ft = w16_ft();
    a.src = src;
    a.hq = (uint8_t*) hq;
    a.hq_stride = (uint32_t) (total_rows * F::MQ_XB);
    const uint64_t ad = (uint64_t) (a.up_delta < 0 ? -a.up_delta : a.up_delta);
    const bool u2 = expert_bytes + ad + 8 > 0x7fffffffull;
    if (!w16_glm_launch(type, true, u2, total_rows, n_ff, n_experts, a, (hipStream_t) stream)) return -1;
    const hipError_t e = hipGetLastError();
    return e == hipSuccess ? 0 : (int) e;
}
extern "C" int tkg_w16_moe_on(int type, int64_t total_rows, int n_experts) {
    return talus::prefill::w16_glm_on(type, total_rows, n_experts) ? 1 : 0;
}
extern "C" int tkg_w16_moe_down(int type, const void* w, size_t expert_bytes, int n_out, int k, int n_experts, const void* hq,
                                const int32_t* bounds, const int32_t* ids, int64_t total_rows, float* dst, int64_t ldd,
                                void* stream) {
    using namespace talus::prefill;
    namespace F = strata::prefill::fused;
    if (!w16_glm_on(type, total_rows, n_experts) || n_out % 256 || k % 256) return -1;
    if (expert_bytes + 8 > 0x7fffffffull || (uint64_t) total_rows * F::MQ_XB * (k / 128) > 0xffffffffull) return -1;
    F::MqArgs a;
    a.w = (const uint8_t*) w;
    a.expert_bytes = expert_bytes;
    a.row_bytes = (uint32_t) (k / 256 * w16_bb(type));
    a.k = k;
    a.xq = (const uint8_t*) hq;
    a.xstride = (uint32_t) (total_rows * F::MQ_XB);
    a.bounds = bounds;
    a.ids = ids;
    a.dst = dst;
    a.ldd = ldd;
    a.n_experts = n_experts;
    a.ft = w16_ft();
    static const int n4 = [] { const char* v = std::getenv("GLM_N4"); return v && v[0] == '1' ? 1 : 0; }();
    a.dst16 = n4;
    if (!w16_glm_launch(type, false, false, total_rows, n_out, n_experts, a, (hipStream_t) stream)) return -1;
    talus::prefill::g_w16_ed16 = n4;
    const hipError_t e = hipGetLastError();
    return e == hipSuccess ? 0 : (int) e;
}
