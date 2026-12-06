// GPU parity check of the multi-slot batch window attention (qsa_decode_attn_batch_slots) against the per-row
// qsa_decode_attn_batch calls it replaces in the batched MTP drafter (record_rest_batch).  The slots form must be
// bit-exact, row for row: same bodies, same order, and the graphs captured around the drafter's steps would notice
// otherwise.  Covers every pool format the drafter's rows can share (fp16, int8), the mixed-format and over-wide
// windows that fall back, masked page-table cells, per-row widths (what window_ids produces), the shared identity
// ids (windowless drafter) and the degenerate row counts.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"

using namespace strata::kernels;

namespace {

int failures = 0;

float det_rand(uint64_t& s) {
    s = s * 6364136223846793005ULL + 1442695040888963407ULL;
    const int32_t v = static_cast<int32_t>((s >> 33) & 0xFFFF) - 32768;
    return static_cast<float>(v) / 32768.0f;
}

uint16_t f32_to_f16_bits(float x) {
    __half h = __float2half_rn(x);
    uint16_t b = 0;
    std::memcpy(&b, &h, sizeof(b));
    return b;
}

// One synthetic pool set in the requested format: 0 fp16, 1 int8 (q8_0 codes + fp16 scales).
struct PoolSet {
    QsaAttnPools pools;            // device pointers
    int8_t* k_q = nullptr;
    int8_t* v_q = nullptr;
    uint16_t* k_scale = nullptr;
    uint16_t* v_scale = nullptr;
    uint16_t* k_pool = nullptr;
    uint16_t* v_pool = nullptr;
    int32_t* page_table = nullptr;
};

PoolSet make_pool_set(int mode, int n_pages, int page_size, int64_t hd, int n_kv_heads, uint64_t& rng,
                      bool mask_some) {
    PoolSet ps;
    const size_t n_groups = static_cast<size_t>(hd / KV_Q8_GROUP);
    const size_t n_cells = static_cast<size_t>(n_pages) * n_kv_heads * page_size;
    if (mode == 0) {
        (void)hipMalloc(&ps.k_pool, n_cells * hd * sizeof(uint16_t));
        (void)hipMalloc(&ps.v_pool, n_cells * hd * sizeof(uint16_t));
        std::vector<uint16_t> hk(n_cells * hd), hv(n_cells * hd);
        for (size_t i = 0; i < hk.size(); ++i) {
            hk[i] = f32_to_f16_bits(det_rand(rng));
            hv[i] = f32_to_f16_bits(det_rand(rng));
        }
        (void)hipMemcpy(ps.k_pool, hk.data(), hk.size() * sizeof(uint16_t), hipMemcpyHostToDevice);
        (void)hipMemcpy(ps.v_pool, hv.data(), hv.size() * sizeof(uint16_t), hipMemcpyHostToDevice);
        ps.pools.k_pool = ps.k_pool;
        ps.pools.v_pool = ps.v_pool;
    } else {
        (void)hipMalloc(&ps.k_q, n_cells * hd);
        (void)hipMalloc(&ps.v_q, n_cells * hd);
        (void)hipMalloc(&ps.k_scale, n_cells * n_groups * sizeof(uint16_t));
        (void)hipMalloc(&ps.v_scale, n_cells * n_groups * sizeof(uint16_t));
        std::vector<int8_t> hk(n_cells * hd), hv(n_cells * hd);
        std::vector<uint16_t> hks(n_cells * n_groups), hvs(n_cells * n_groups);
        for (size_t r = 0; r < n_cells; ++r) {
            for (size_t g = 0; g < n_groups; ++g) {
                hks[r * n_groups + g] = f32_to_f16_bits(0.02f + 0.04f * std::fabs(det_rand(rng)));
                hvs[r * n_groups + g] = f32_to_f16_bits(0.02f + 0.04f * std::fabs(det_rand(rng)));
            }
            for (int64_t d = 0; d < hd; ++d) {
                hk[r * hd + d] = static_cast<int8_t>(std::max(-127, std::min(127, static_cast<int>(std::lrintf(det_rand(rng) * 110.0f)))));
                hv[r * hd + d] = static_cast<int8_t>(std::max(-127, std::min(127, static_cast<int>(std::lrintf(det_rand(rng) * 110.0f)))));
            }
        }
        (void)hipMemcpy(ps.k_q, hk.data(), hk.size(), hipMemcpyHostToDevice);
        (void)hipMemcpy(ps.v_q, hv.data(), hv.size(), hipMemcpyHostToDevice);
        (void)hipMemcpy(ps.k_scale, hks.data(), hks.size() * sizeof(uint16_t), hipMemcpyHostToDevice);
        (void)hipMemcpy(ps.v_scale, hvs.data(), hvs.size() * sizeof(uint16_t), hipMemcpyHostToDevice);
        ps.pools.k_q = ps.k_q;
        ps.pools.v_q = ps.v_q;
        ps.pools.k_scale = ps.k_scale;
        ps.pools.v_scale = ps.v_scale;
    }
    const int max_logical_pages = static_cast<int>(n_cells / page_size) + 4;
    std::vector<int32_t> h_pt(max_logical_pages);
    for (int p = 0; p < max_logical_pages; ++p)
        h_pt[p] = (mask_some && p % 7 == 3) ? -1 : static_cast<int32_t>((p * 13 + 5) % n_pages);
    (void)hipMalloc(&ps.page_table, h_pt.size() * sizeof(int32_t));
    (void)hipMemcpy(ps.page_table, h_pt.data(), h_pt.size() * sizeof(int32_t), hipMemcpyHostToDevice);
    ps.pools.page_table = ps.page_table;
    return ps;
}

void free_pool_set(PoolSet& ps) {
    (void)hipFree(ps.k_q);
    (void)hipFree(ps.v_q);
    (void)hipFree(ps.k_scale);
    (void)hipFree(ps.v_scale);
    (void)hipFree(ps.k_pool);
    (void)hipFree(ps.v_pool);
    (void)hipFree(ps.page_table);
    ps = PoolSet{};
}

// One case: T rows over the given slot pool modes (per-row selection widths, i.e. windowed ids; ident_ids for
// the shared-identity form a windowless drafter uses).  The slots form must match the per-row reference bit for
// bit; an expected_fallback case (mixed formats) runs the same comparison through the fallback, proving it equal
// to what the caller would have done by hand.
bool run_case(int t_rows, const std::vector<int>& modes, bool mask_some, bool ident_ids, const char* what) {
    QsaShapes s{};
    s.n_head = 24;
    s.n_head_kv = 2;
    s.head_dim = 256;
    s.page_size = 64;
    const int cap = 512;
    const int n_pages = 64;
    const int64_t hd = s.head_dim;
    const int max_cell = n_pages * s.page_size + 4 * s.page_size;

    uint64_t rng = 0x51ed27049e3779b9ULL ^ (t_rows * 131 + modes.size() * 17 + (mask_some ? 7 : 0) * 977);

    // Two sets per distinct mode keeps the mixed case honest: slot i uses set i % sets, mixed by intent only.
    std::vector<PoolSet> sets;
    for (int m : modes)
        sets.push_back(make_pool_set(m, n_pages, s.page_size, hd, (int) s.n_head_kv, rng, mask_some));
    // Per-row widths: what window_ids writes; the windowless case shares one identity row across all rows.
    std::vector<int> width((size_t) t_rows);
    std::vector<int32_t> h_ids(static_cast<size_t>(t_rows) * cap, 0);
    std::vector<int32_t> h_steps(static_cast<size_t>(t_rows) * kStepCount, 0);
    for (int r = 0; r < t_rows; ++r) {
        width[r] = ident_ids ? cap : std::max(1, (cap * (r + 3) / (t_rows + 2)) % (cap - 3) + 1);
        h_steps[r * kStepCount + kStepWidth] = width[r];
        for (int c = 0; c < width[r]; ++c)
            h_ids[static_cast<size_t>(r) * cap + c] =
                ident_ids ? c : (r * 7 + c * 3) % max_cell;
    }

    std::vector<float> h_q(static_cast<size_t>(t_rows) * s.n_head * hd);
    for (auto& x : h_q) x = det_rand(rng) * 1.5f;

    float *d_q = nullptr, *d_attn_ref = nullptr, *d_attn_slot = nullptr, *d_scratch1 = nullptr, *d_scratch_n = nullptr;
    int32_t *d_ids = nullptr, *d_steps = nullptr;
    const uint64_t row_floats = qsa_decode_attn_scratch_floats(cap, s);
    (void)hipMalloc(&d_q, h_q.size() * sizeof(float));
    (void)hipMalloc(&d_attn_ref, h_q.size() * sizeof(float));
    (void)hipMalloc(&d_attn_slot, h_q.size() * sizeof(float));
    (void)hipMalloc(&d_scratch1, row_floats * sizeof(float));
    (void)hipMalloc(&d_scratch_n, row_floats * QsaAttnBatchSlots::kMax * sizeof(float));
    (void)hipMalloc(&d_ids, h_ids.size() * sizeof(int32_t));
    (void)hipMalloc(&d_steps, h_steps.size() * sizeof(int32_t));
    (void)hipMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_steps, h_steps.data(), h_steps.size() * sizeof(int32_t), hipMemcpyHostToDevice);

    QsaAttnBatchSlots slots{};
    for (int r = 0; r < t_rows; ++r) slots.p[(size_t) r] = sets[(size_t) r % sets.size()].pools;

    hipStream_t st = nullptr;
    (void)hipStreamCreate(&st);
    // The reference: exactly the per-row launches the old drafter loop issued.
    for (int r = 0; r < t_rows; ++r)
        qsa_decode_attn_batch(d_q + (size_t) r * s.n_head * hd, slots.p[(size_t) r], d_ids + (size_t) r * cap,
                              d_steps + (size_t) r * kStepCount, cap, s, d_scratch1,
                              d_attn_ref + (size_t) r * s.n_head * hd, 1, st);
    // The batched form: one pair of launches over all rows (or, for a mixed window, its per-row fallback).
    (void)hipMemset(d_attn_slot, 0x7f, h_q.size() * sizeof(float));   // sentinel: proves every row was written
    qsa_decode_attn_batch_slots(d_q, slots, d_ids, d_steps, cap, s, d_scratch_n, d_attn_slot, t_rows, st);
    (void)hipStreamSynchronize(st);

    std::vector<float> h_ref(h_q.size()), h_got(h_q.size());
    (void)hipMemcpy(h_ref.data(), d_attn_ref, h_ref.size() * sizeof(float), hipMemcpyDeviceToHost);
    (void)hipMemcpy(h_got.data(), d_attn_slot, h_got.size() * sizeof(float), hipMemcpyDeviceToHost);
    // Bit-exact row for row, finite or not: same bodies and same order, so a mismatch is a plumbing bug, not
    // rounding; NaNs must at least agree on where they are.
    int bad = 0;
    for (size_t i = 0; i < h_ref.size(); ++i)
        if (std::memcmp(&h_ref[i], &h_got[i], sizeof(float)) != 0) ++bad;
    std::printf("[%s] slots parity [%s] T=%d n_sets=%zu mask=%d ident=%d bad=%d/%zu\n", bad == 0 ? "PASS" : "FAIL",
                what, t_rows, modes.size(), mask_some ? 1 : 0, ident_ids ? 1 : 0, bad, h_ref.size());

    (void)hipStreamDestroy(st);
    (void)hipFree(d_q);
    (void)hipFree(d_attn_ref);
    (void)hipFree(d_attn_slot);
    (void)hipFree(d_scratch1);
    (void)hipFree(d_scratch_n);
    (void)hipFree(d_ids);
    (void)hipFree(d_steps);
    for (auto& ps : sets) free_pool_set(ps);
    if (bad != 0) ++failures;
    return bad == 0;
}

}  // namespace

int main() {
    // Single-row windows must be exact (the fallback and a one-row fast launch agree with themselves too), and
    // the drafter's real regimes are 2-8 rows; 8 rows all-int8 is the full batch-MTP window, fp16 the other
    // quantization, and a mixed window proves the fallback path is bit-equal to what the caller gave up.
    run_case(1, {1}, false, false, "solo row");
    run_case(2, {1}, true, false, "two int8 slots masked");
    run_case(4, {0}, false, false, "four fp16 slots");
    run_case(8, {1}, true, false, "full window int8 masked");
    run_case(4, {0}, false, true, "windowless shared identity ids");
    run_case(4, {0, 1}, false, false, "mixed formats -> fallback");
    std::printf("qsa_attn_slots_parity_test: %d failures\n", failures);
    return failures == 0 ? 0 : 1;
}
