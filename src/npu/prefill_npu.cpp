#include "prefill_npu.hpp"

#include <hip/hip_runtime.h>
#include <sys/stat.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "strata/core/geometry.hpp"
#include "strata/core/small_npu_ops.hpp"
#include "strata/kernels/dequant_bf16.hpp"
#include "strata/prefill/kernels.hpp"
#include "talus_npu.h"
#include "vision/vit_npu_ops.h"

namespace talus::npu {
namespace {

constexpr uint32_t kNpuMaxTokens = 4096;
constexpr uint32_t kSmallMaxTokens = 512;
constexpr uint32_t kNpuK2560 = 2560;
constexpr uint32_t kNpuK6144 = 6144;
constexpr uint32_t kNpuK5120 = 5120;
constexpr uint32_t kNpuK2048 = 2048;
constexpr uint32_t kNpuK640 = 640;
constexpr uint32_t kNpuK1152 = 1152;
constexpr uint32_t kNpuK4352 = 4352;
constexpr uint32_t kVitFfnCols = 4304;
constexpr uint32_t kNpuN = 1024;
constexpr uint32_t kNpuN1280 = 1280;
constexpr uint32_t kNpuN2560 = 2560;
constexpr uint32_t kHotBatch = 4;
constexpr uint32_t kHotDefaultMaxTokens = kNpuMaxTokens;
constexpr uint32_t kNpuK = static_cast<uint32_t>(strata::core::kCompiledGeometry.n_embd);
constexpr uint32_t kNpuOutK = static_cast<uint32_t>(strata::core::kCompiledGeometry.ssm_value_dim);
constexpr int64_t kMaxGroups = 4;
constexpr int64_t kGpuTailThreshold = 384;
constexpr uint32_t kZCols = static_cast<uint32_t>(strata::core::kCompiledGeometry.ssm_value_dim);
constexpr uint32_t kZSlicesMax = kZCols / kNpuN;
constexpr uint32_t kQkvCols = static_cast<uint32_t>(strata::core::kCompiledGeometry.ssm_conv_channels);
constexpr uint32_t kQkvSlicesMax = kQkvCols / kNpuN;
constexpr uint32_t kQkvAutoMax = 3;
constexpr uint32_t kZAutoMax = 3;
constexpr uint32_t kQAutoMax = 6;
constexpr uint32_t kQkvPoolOffset = kZSlicesMax;  // C slots disjoint from GDN Z
constexpr uint32_t kQCols =
    static_cast<uint32_t>(2 * strata::core::kCompiledGeometry.n_head * strata::core::kCompiledGeometry.head_dim);
constexpr uint32_t kQSlicesMax = kQCols / kNpuN;
constexpr uint32_t kOutCols = static_cast<uint32_t>(strata::core::kCompiledGeometry.n_embd);
constexpr uint32_t kOutSlicesMax = kOutCols / kNpuN;
constexpr uint32_t kPoolSlices = 16;  // >= max(kQSlicesMax, kZSlicesMax + kQkvSlicesMax)
constexpr uint32_t kShexpCols = static_cast<uint32_t>(strata::core::kCompiledGeometry.n_ff_shexp);
constexpr uint32_t kShexpPackedN = 2 * kShexpCols;  // 1280 on flash_next (2x640), 1024 on q4_lite (2x512)
constexpr uint32_t kShexpPackedTileN = (kShexpPackedN == kNpuN1280) ? 80u : 128u;
constexpr size_t kReadyEventPoolSize = 256;
constexpr size_t kBytesPer8 = 9;

enum class OpKind : uint8_t {
    GdnZ = 0,
    QsaQ = 1,
    ShexpGate = 2,
    ShexpUp = 3,
    GdnQkv = 4,
    OutProj = 5,
};

enum class StatOp : uint8_t {
    GdnQkv = 0,
    GdnZ = 1,
    QsaQ = 2,
    Shexp = 3,
    OutProj = 4,
};

struct SliceKey {
    int64_t layer;
    uint8_t op;
    uint32_t slice;
    bool operator==(const SliceKey& o) const noexcept {
        return layer == o.layer && op == o.op && slice == o.slice;
    }
};

struct SliceKeyHash {
    size_t operator()(const SliceKey& k) const noexcept {
        return (static_cast<size_t>(k.layer) * 1315423911u) ^
               (static_cast<size_t>(k.op) << 16) ^
               static_cast<size_t>(k.slice);
    }
};

struct CachedWeight {
    int32_t buf_id{-1};
    const void* src_ptr{nullptr};
    int src_type{-1};
};

struct SmallWeightKey {
    const void* src_ptr{nullptr};
    int src_type{-1};
    uint32_t row0{0};
    uint32_t valid_cols{0};
    uint32_t k_dim{0};
    bool operator==(const SmallWeightKey& o) const noexcept {
        return src_ptr == o.src_ptr && src_type == o.src_type && row0 == o.row0 &&
               valid_cols == o.valid_cols && k_dim == o.k_dim;
    }
};

struct SmallWeightKeyHash {
    size_t operator()(const SmallWeightKey& k) const noexcept {
        return reinterpret_cast<size_t>(k.src_ptr) ^ (static_cast<size_t>(k.src_type) << 4) ^
               (static_cast<size_t>(k.row0) << 12) ^ (static_cast<size_t>(k.k_dim) << 24) ^
               static_cast<size_t>(k.valid_cols);
    }
};

struct LruWeightKey {
    const void* ptr_a{nullptr};
    const void* ptr_b{nullptr};
    int src_type{-1};
    uint32_t row0{0};
    uint32_t valid_cols{0};
    uint32_t k_pad{0};
    uint32_t k_valid{0};
    uint32_t cols{0};
    uint32_t tile_n{128};
    bool is_vit{false};
    bool operator==(const LruWeightKey& o) const noexcept {
        return ptr_a == o.ptr_a && ptr_b == o.ptr_b && src_type == o.src_type && row0 == o.row0 &&
               valid_cols == o.valid_cols && k_pad == o.k_pad && k_valid == o.k_valid &&
               cols == o.cols && tile_n == o.tile_n && is_vit == o.is_vit;
    }
};

struct LruWeightKeyHash {
    size_t operator()(const LruWeightKey& k) const noexcept {
        size_t h = reinterpret_cast<size_t>(k.ptr_a) ^ (reinterpret_cast<size_t>(k.ptr_b) * 1315423911u);
        h ^= (static_cast<size_t>(k.src_type) << 4) ^ (static_cast<size_t>(k.row0) << 12);
        h ^= (static_cast<size_t>(k.k_pad) << 20) ^ (static_cast<size_t>(k.cols) << 28);
        h ^= (static_cast<size_t>(k.valid_cols) << 8) ^ (static_cast<size_t>(k.k_valid) << 16) ^
             k.tile_n ^ (static_cast<size_t>(k.is_vit) << 31);
        return h;
    }
};

struct LruWeightEntry {
    int32_t buf_id{-1};
    size_t bytes{0};
    uint64_t last_use{0};
    bool is_vit{false};
};

struct GroupPlan {
    int64_t row_offset{0};
    uint32_t valid_rows{0};
    uint32_t kernel_rows{0};
    int32_t kernel_id{0};
};

struct KernelEntry {
    uint32_t m{0};
    uint32_t k{0};
    int32_t id{-1};
};

int EnvInt(const char* name, int def_val) {
    const char* v = std::getenv(name);
    if (!v || !v[0]) return def_val;
    return std::atoi(v);
}

std::string ResolveDir() {
    const char* d = std::getenv("TALUS_NPU_DIR");
    if (!d || !d[0]) d = std::getenv("GUFO_NPU_DIR");
    return (d && d[0]) ? std::string(d) : std::string();
}

bool FileExists(const std::string& path) {
    struct stat st{};
    return stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

int BucketForTokens(int64_t t_n) {
    if (t_n < 1536) return 0;
    if (t_n < 3584) return 1;
    return 2;
}

}  // namespace

struct PrefillNpu::Impl {
    talus_npu_ctx* ctx{nullptr};
    talus_npu_ctx* vit_ctx{nullptr};
    bool vit_init_attempted{false};
    std::string npu_dir;
    std::vector<hipEvent_t> ready_evs;
    size_t ready_ev_cursor{0};
    hipStream_t weight_stream{nullptr};
    int64_t min_t{512};
    int64_t max_groups{kMaxGroups};

    bool multi_kernel{false};
    bool has_k6144{false};
    bool has_k5120{false};
    bool has_k2048{false};
    bool has_n1280{false};
    bool has_k640{false};
    bool has_vit{false};
    uint32_t max_k{kNpuK};
    std::vector<KernelEntry> k2560_kernels;       // sorted descending by m (N=1024)
    std::vector<KernelEntry> k2560_n1280_kernels; // sorted descending by m (N=1280, tile_n=80)
    std::vector<KernelEntry> k640_n2560_kernels;  // sorted descending by m (K=640, N=2560, tile_n=80)
    std::vector<KernelEntry> k1152_kernels;       // sorted descending by m (K=1152, N=1024)
    std::vector<KernelEntry> k4352_kernels;       // sorted descending by m (K=4352, N=1024)
    std::vector<KernelEntry> k6144_kernels;       // sorted descending by m
    std::vector<KernelEntry> k5120_kernels;       // sorted descending by m
    std::vector<KernelEntry> k2048_kernels;       // sorted descending by m

    int qkv_slices_cfg{-1};  // -1 = auto
    int z_slices_cfg{-1};    // -1 = auto
    int q_slices_cfg{-1};    // -1 = auto
    int out_slices_cfg{-1};  // -1 = auto
    bool shexp_on{true};
    bool shexp_n1280_on{true};
    bool shexp_down_on{false};
    bool hot_moe_on{false};
    int32_t hot_min_rows{192};
    int32_t hot_max_experts{12};
    bool vit_npu_on{false};
    bool auto_tune{true};

    struct TuneBucket {
        uint32_t qkv_slices{1};
        uint32_t z_slices{1};
        uint32_t q_slices{2};
        uint32_t out_slices{1};
        double qkv_wait_us{0.0};
        int qkv_samples{0};
        double z_wait_us{0.0};
        int z_samples{0};
        double q_wait_us{0.0};
        int q_samples{0};
        double out_wait_us{0.0};
        int out_samples{0};
    };
    std::array<TuneBucket, 3> buckets{};

    // Pooled A and C NPU buffers sized for up to `alloc_groups` groups of 4096 tokens
    int64_t alloc_groups{0};
    std::vector<int32_t> a_bufs;       // [alloc_groups]
    std::vector<int32_t> c_pool;       // [alloc_groups * kPoolSlices] (N=1024)
    int64_t vit_alloc_groups{0};
    std::vector<int32_t> vit_a_bufs;   // [vit_alloc_groups]
    std::vector<int32_t> vit_c_pool;   // [vit_alloc_groups * kPoolSlices] (N=1024)
    std::vector<int32_t> c_shexp_bufs; // [alloc_groups] (N=1280)
    std::vector<int32_t> c_down_bufs;  // [alloc_groups] (N=2560)
    std::vector<int32_t> a_down_bufs;  // [alloc_groups] (K=640)
    std::vector<int32_t> hot_a_gu;     // [kHotBatch]
    std::vector<int32_t> hot_c_gu;     // [kHotBatch]
    std::vector<int32_t> hot_a_d;      // [kHotBatch]
    std::vector<int32_t> hot_c_d;      // [kHotBatch]
    std::array<uint16_t*, kHotBatch> hot_h_f16{};
    uint32_t hot_alloc_tokens{0};
    int32_t small_a_buf{-1};
    std::vector<int32_t> small_c_pool;  // [kPoolSlices]
    const uint8_t** z_ptrs_host{nullptr};
    const uint8_t** z_ptrs_dev{nullptr};
    uint16_t* w_scratch_f16{nullptr};
    uint16_t* small_x_u16{nullptr};
    size_t small_x_u16_elems{0};

    const void* current_wt{nullptr};
    std::unordered_map<SliceKey, CachedWeight, SliceKeyHash> weight_cache;
    std::unordered_map<SmallWeightKey, int32_t, SmallWeightKeyHash> small_weight_cache;
    std::unordered_map<LruWeightKey, LruWeightEntry, LruWeightKeyHash> lru_weight_cache;
    std::unordered_map<size_t, std::vector<int32_t>> free_bo_by_size;
    std::unordered_map<size_t, std::vector<int32_t>> vit_free_bo_by_size;
    size_t lru_bytes{0};
    size_t lru_cap_bytes{size_t{2048} << 20};
    uint64_t lru_seq{0};

    // Active in-flight tracking for current half-layer
    std::atomic<bool> op_inflight{false};
    bool shexp_packed{false};
    bool shexp_swiglu_done{false};
    bool shexp_down_inflight{false};
    std::vector<GroupPlan> shexp_down_plan;
    std::vector<GroupPlan> active_plan;
    std::vector<GroupPlan> plan_scratch;
    std::atomic<bool> small_inflight{false};
    std::vector<GroupPlan> small_plan_scratch;
    GroupPlan small_active_plan{};
    bool small_plan_valid{false};
    int64_t active_npu_rows{0};
    int active_bucket{2};
    uint32_t active_qkv_gpu_cols{kQkvCols};
    uint32_t active_qkv_slices{0};
    uint32_t active_z_gpu_cols{kZCols};
    uint32_t active_z_group_tokens{kNpuMaxTokens};
    uint32_t active_q_gpu_cols{kQCols};
    uint32_t active_q_slices{0};
    uint32_t active_out_gpu_cols{kOutCols};
    uint32_t active_out_slices{0};
    uint32_t active_small_row0{0};
    uint32_t active_small_slices{0};
    uint32_t active_small_valid_cols[kPoolSlices]{};
    const void* cached_small_x{nullptr};
    int64_t cached_small_tn{0};
    uint32_t cached_small_k{0};
    int64_t cached_a_layer{-1};
    size_t mixed_h_stride{0};
    int64_t cached_a_tn{0};
    int64_t cached_a_npu_rows{0};

    // Auto-tune telemetry
    double last_wait_us{0.0};
    uint64_t last_waits{0};

    std::mutex mutex;

    ~Impl() {
        for (uint16_t* p : hot_h_f16) {
            if (p) (void)hipFree(p);
        }
        if (w_scratch_f16) (void)hipFree(w_scratch_f16);
        if (small_x_u16) (void)hipFree(small_x_u16);
        if (z_ptrs_host) (void)hipHostFree(const_cast<uint8_t**>(z_ptrs_host));
        for (hipEvent_t ev : ready_evs) {
            if (ev) (void)hipEventDestroy(ev);
        }
        if (weight_stream) (void)hipStreamDestroy(weight_stream);
        if (vit_ctx) talus_npu_destroy(vit_ctx);
        if (ctx) talus_npu_destroy(ctx);
    }

    hipEvent_t NextReadyEvent() {
        const size_t n = ready_evs.size();
        for (size_t i = 0; i < n; ++i) {
            const size_t idx = (ready_ev_cursor + i) % n;
            hipEvent_t ev = ready_evs[idx];
            const hipError_t q = hipEventQuery(ev);
            if (q == hipSuccess) {
                ready_ev_cursor = idx + 1;
                return ev;
            }
            if (q != hipErrorNotReady) {
                (void)hipGetLastError();
            }
        }
        hipEvent_t ev = nullptr;
        if (hipEventCreateWithFlags(&ev, hipEventDisableTiming) != hipSuccess) {
            hipEvent_t fallback = ready_evs[ready_ev_cursor % n];
            ++ready_ev_cursor;
            return fallback;
        }
        ready_evs.push_back(ev);
        ready_ev_cursor = ready_evs.size();
        return ev;
    }

    const std::vector<KernelEntry>& KernelsForKN(uint32_t k_dim, uint32_t n_dim) const noexcept {
        if (k_dim == kNpuK2560 && n_dim == kNpuN1280) return k2560_n1280_kernels;
        if (k_dim == kNpuK640 && n_dim == kNpuN2560) return k640_n2560_kernels;
        if (k_dim == kNpuK1152) return k1152_kernels;
        if (k_dim == kNpuK4352) return k4352_kernels;
        if (k_dim == kNpuK6144) return k6144_kernels;
        if (k_dim == kNpuK5120) return k5120_kernels;
        if (k_dim == kNpuK2048) return k2048_kernels;
        if (k_dim == kNpuK2560) return k2560_kernels;
        static const std::vector<KernelEntry> kEmpty;
        return kEmpty;
    }

    const std::vector<KernelEntry>& KernelsForK(uint32_t k_dim) const noexcept {
        return KernelsForKN(k_dim, kNpuN);
    }

    int32_t FindSmallestGe(uint32_t k_dim, int64_t rows, uint32_t* out_m, uint32_t n_dim = kNpuN) const noexcept {
        const auto& ks = KernelsForKN(k_dim, n_dim);
        int32_t best_id = -1;
        uint32_t best_m = 0;
        for (const auto& e : ks) {
            if (static_cast<int64_t>(e.m) >= rows && (best_id < 0 || e.m < best_m)) {
                best_id = e.id;
                best_m = e.m;
            }
        }
        if (best_id >= 0 && out_m) *out_m = best_m;
        return best_id;
    }

    int32_t FindLargestLe(uint32_t k_dim, int64_t rows, uint32_t* out_m, uint32_t n_dim = kNpuN) const noexcept {
        const auto& ks = KernelsForKN(k_dim, n_dim);
        for (const auto& e : ks) {
            if (static_cast<int64_t>(e.m) <= rows) {
                if (out_m) *out_m = e.m;
                return e.id;
            }
        }
        return -1;
    }

    bool PlanGroups(int64_t t_n, uint32_t k_dim, bool allow_gpu_tail, std::vector<GroupPlan>* out,
                    int64_t* total_rows_out, int64_t min_t_override = -1, uint32_t n_dim = kNpuN) const {
        out->clear();
        const auto& ks = KernelsForKN(k_dim, n_dim);
        const int64_t eff_min_t = min_t_override > 0 ? min_t_override : min_t;
        if (ks.empty() || t_n < eff_min_t) return false;

        int64_t rem = t_n;
        int64_t row0 = 0;
        const int64_t tail_thresh = eff_min_t <= 64 ? 48 : std::min<int64_t>(eff_min_t, kGpuTailThreshold);
        for (int64_t g = 0; g < max_groups && rem > 0; ++g) {
            if (allow_gpu_tail && g > 0 && rem < tail_thresh) {
                break;
            }
            if (allow_gpu_tail && g == 0 && ks.size() > 1 && rem < tail_thresh) {
                break;
            }

            int32_t kid = -1;
            uint32_t km = 0;

            if (ks.size() == 1) {
                // Single-kernel legacy mode (4096 only)
                km = ks[0].m;
                kid = ks[0].id;
            } else {
                // Multi-M kernel selection: pick exact/near-fit tile to minimize wasted padding
                if (rem >= 3584) {
                    kid = FindLargestLe(k_dim, 4096, &km, n_dim);
                } else if (rem >= 1536) {
                    kid = FindSmallestGe(k_dim, std::min<int64_t>(rem, 2048), &km, n_dim);
                } else if (rem >= 768) {
                    kid = FindSmallestGe(k_dim, std::min<int64_t>(rem, 1024), &km, n_dim);
                } else if (rem >= 384) {
                    kid = FindSmallestGe(k_dim, std::min<int64_t>(rem, 512), &km, n_dim);
                } else if (rem >= 192 && eff_min_t <= 256) {
                    kid = FindSmallestGe(k_dim, std::min<int64_t>(rem, 256), &km, n_dim);
                } else if (rem >= 96 && eff_min_t <= 128) {
                    kid = FindSmallestGe(k_dim, std::min<int64_t>(rem, 128), &km, n_dim);
                } else if (rem >= 48 && eff_min_t <= 64) {
                    kid = FindSmallestGe(k_dim, std::min<int64_t>(rem, 64), &km, n_dim);
                } else if (rem >= tail_thresh || !allow_gpu_tail) {
                    kid = FindSmallestGe(k_dim, std::min<int64_t>(rem, 128), &km, n_dim);
                }
                if (kid < 0) {
                    kid = FindLargestLe(k_dim, rem, &km, n_dim);
                    if (kid < 0) kid = FindSmallestGe(k_dim, rem, &km, n_dim);
                }
            }
            if (kid < 0 || km == 0) break;

            // Keep every group start offset an exact multiple of group[0].kernel_rows for GDN z_streams.
            const bool last_by_stride = (g > 0 && km < (*out)[0].kernel_rows);
            const uint32_t valid = static_cast<uint32_t>(std::min<int64_t>(rem, km));
            out->push_back(GroupPlan{row0, valid, km, kid});
            row0 += valid;
            rem -= valid;

            if (last_by_stride) break;
            if (allow_gpu_tail && rem > 0 && rem < tail_thresh) break;
        }
        if (out->empty()) return false;
        if (total_rows_out) *total_rows_out = row0;
        return true;
    }

    bool EnsureCapacity(int64_t groups) {
        if (groups <= alloc_groups) return true;
        char err[256] = {};
        const size_t max_a_bytes = static_cast<size_t>(kNpuMaxTokens) * max_k / 8 * kBytesPer8;
        const size_t max_c_bytes = static_cast<size_t>(kNpuMaxTokens) * kNpuN / 8 * kBytesPer8;
        while (alloc_groups < groups) {
            int32_t a_id = talus_npu_alloc_buffer(ctx, max_a_bytes, err, sizeof(err));
            if (a_id < 0) {
                std::fprintf(stderr, "talus npu: alloc A failed: %s\n", err);
                return false;
            }
            a_bufs.push_back(a_id);
            for (uint32_t s = 0; s < kPoolSlices; ++s) {
                int32_t c_id = talus_npu_alloc_buffer(ctx, max_c_bytes, err, sizeof(err));
                if (c_id < 0) {
                    std::fprintf(stderr, "talus npu: alloc C failed: %s\n", err);
                    return false;
                }
                c_pool.push_back(c_id);
            }
            ++alloc_groups;
        }
        if (z_ptrs_host == nullptr) {
            void* h = nullptr;
            void* d = nullptr;
            const size_t bytes = static_cast<size_t>(kMaxGroups * kZSlicesMax) * sizeof(uint8_t*);
            if (hipHostMalloc(&h, bytes, hipHostMallocMapped) != hipSuccess ||
                hipHostGetDevicePointer(&d, h, 0) != hipSuccess) {
                if (h) (void)hipHostFree(h);
                return false;
            }
            z_ptrs_host = reinterpret_cast<const uint8_t**>(h);
            z_ptrs_dev = reinterpret_cast<const uint8_t**>(d);
        }
        for (int64_t g = 0; g < alloc_groups; ++g) {
            for (uint32_t s = 0; s < kZSlicesMax; ++s) {
                const int32_t c_id = c_pool[static_cast<size_t>(g * kPoolSlices + s)];
                z_ptrs_host[g * kZSlicesMax + s] =
                    static_cast<const uint8_t*>(talus_npu_staged_ptr(ctx, c_id));
            }
        }
        return true;
    }

    bool EnsureShexpCapacity(int64_t groups) {
        if (static_cast<int64_t>(c_shexp_bufs.size()) >= groups) return true;
        char err[256] = {};
        const size_t bytes = static_cast<size_t>(kNpuMaxTokens) * kShexpPackedN / 8 * kBytesPer8;
        while (static_cast<int64_t>(c_shexp_bufs.size()) < groups) {
            int32_t cid = talus_npu_alloc_buffer(ctx, bytes, err, sizeof(err));
            if (cid < 0) {
                std::fprintf(stderr, "talus npu: alloc shexp C failed: %s\n", err);
                return false;
            }
            c_shexp_bufs.push_back(cid);
        }
        return true;
    }

    bool EnsureDownCapacity(int64_t groups) {
        char err[256] = {};
        const size_t a_bytes = static_cast<size_t>(kNpuMaxTokens) * kNpuK640 / 8 * kBytesPer8;
        const size_t c_bytes = static_cast<size_t>(kNpuMaxTokens) * kNpuN2560 / 8 * kBytesPer8;
        while (static_cast<int64_t>(a_down_bufs.size()) < groups) {
            int32_t aid = talus_npu_alloc_buffer(ctx, a_bytes, err, sizeof(err));
            if (aid < 0) {
                std::fprintf(stderr, "talus npu: alloc down A failed: %s\n", err);
                return false;
            }
            a_down_bufs.push_back(aid);
        }
        while (static_cast<int64_t>(c_down_bufs.size()) < groups) {
            int32_t cid = talus_npu_alloc_buffer(ctx, c_bytes, err, sizeof(err));
            if (cid < 0) {
                std::fprintf(stderr, "talus npu: alloc down C failed: %s\n", err);
                return false;
            }
            c_down_bufs.push_back(cid);
        }
        return true;
    }

    bool EnsureHotCapacity(uint32_t max_tokens_needed) {
        const uint32_t cap_t = std::max(kHotDefaultMaxTokens, std::min<uint32_t>(kNpuMaxTokens, max_tokens_needed));
        if (hot_a_gu.size() == kHotBatch && hot_alloc_tokens >= cap_t) return true;
        if (!hot_a_gu.empty() && hot_alloc_tokens < cap_t) {
            // Drain NPU before growing hot-MoE buffers (rare: only if an expert exceeds 1024 rows)
            (void)talus_npu_wait(ctx, nullptr);
            for (uint16_t*& p : hot_h_f16) {
                if (p) {
                    (void)hipFree(p);
                    p = nullptr;
                }
            }
            hot_a_gu.clear();
            hot_c_gu.clear();
            hot_a_d.clear();
            hot_c_d.clear();
        }
        char err[256] = {};
        const size_t a_gu_bytes = static_cast<size_t>(cap_t) * kNpuK / 8 * kBytesPer8;
        const size_t c_gu_bytes = static_cast<size_t>(cap_t) * kNpuN1280 / 8 * kBytesPer8;
        const size_t a_d_bytes = static_cast<size_t>(cap_t) * kNpuK640 / 8 * kBytesPer8;
        const size_t c_d_bytes = static_cast<size_t>(cap_t) * kNpuN2560 / 8 * kBytesPer8;
        for (uint32_t i = 0; i < kHotBatch; ++i) {
            int32_t ag = talus_npu_alloc_buffer(ctx, a_gu_bytes, err, sizeof(err));
            int32_t cg = talus_npu_alloc_buffer(ctx, c_gu_bytes, err, sizeof(err));
            int32_t ad = talus_npu_alloc_buffer(ctx, a_d_bytes, err, sizeof(err));
            int32_t cd = talus_npu_alloc_buffer(ctx, c_d_bytes, err, sizeof(err));
            if (ag < 0 || cg < 0 || ad < 0 || cd < 0) {
                std::fprintf(stderr, "talus npu: alloc hot MoE buffers failed: %s\n", err);
                return false;
            }
            hot_a_gu.push_back(ag);
            hot_c_gu.push_back(cg);
            hot_a_d.push_back(ad);
            hot_c_d.push_back(cd);
            if (hipMalloc(&hot_h_f16[i], static_cast<size_t>(cap_t) * kShexpCols * sizeof(uint16_t)) != hipSuccess) {
                std::fprintf(stderr, "talus npu: hipMalloc hot_h_f16 failed\n");
                return false;
            }
        }
        hot_alloc_tokens = cap_t;
        return true;
    }

    bool EnsureVitCtx() {
        if (vit_ctx != nullptr) return talus_npu_healthy(vit_ctx) != 0 || talus_npu_try_recover(vit_ctx) != 0;
        if (vit_init_attempted || npu_dir.empty()) return false;
        vit_init_attempted = true;
        const std::string vit_xclbin = npu_dir + "/talus_npu_vit_aie2p.xclbin";
        const std::string vit_inst4 = npu_dir + "/insts_4096x1152x1024.bin";
        if (!FileExists(vit_xclbin) || !FileExists(vit_inst4)) return false;

        talus_npu_config_t vcfg{};
        talus_npu_config_default(&vcfg);
        vcfg.xclbin_path = vit_xclbin.c_str();
        vcfg.insts_path = vit_inst4.c_str();
        vcfg.kernel_name = "GEMM_4096_1152_1024";
        vcfg.tokens = kNpuMaxTokens;
        vcfg.k = kNpuK1152;
        vcfg.n = kNpuN;
        char err[512] = {};
        if (talus_npu_create(&vcfg, &vit_ctx, err, sizeof(err)) != 0 || vit_ctx == nullptr) {
            std::fprintf(stderr, "talus npu: vit ctx disabled (%s)\n", err);
            vit_ctx = nullptr;
            return false;
        }
        k1152_kernels.push_back(KernelEntry{kNpuMaxTokens, kNpuK1152, 0});
        constexpr std::array<uint32_t, 4> kExtraM1152 = {2048, 1024, 512, 256};
        for (uint32_t mm : kExtraM1152) {
            char kbuf[64], ibuf[512], ebuf[256] = {};
            std::snprintf(kbuf, sizeof(kbuf), "GEMM_%u_1152_1024", mm);
            std::snprintf(ibuf, sizeof(ibuf), "%s/insts_%ux1152x1024.bin", npu_dir.c_str(), mm);
            if (FileExists(ibuf)) {
                int32_t kid = talus_npu_register_kernel(vit_ctx, kbuf, ibuf, mm, kNpuK1152, kNpuN, ebuf, sizeof(ebuf));
                if (kid >= 0) k1152_kernels.push_back(KernelEntry{mm, kNpuK1152, kid});
            }
        }
        constexpr std::array<uint32_t, 5> kMVit4352 = {4096, 2048, 1024, 512, 256};
        for (uint32_t mm : kMVit4352) {
            char kbuf[64], ibuf[512], ebuf[256] = {};
            std::snprintf(kbuf, sizeof(kbuf), "GEMM_%u_4352_1024", mm);
            std::snprintf(ibuf, sizeof(ibuf), "%s/insts_%ux4352x1024.bin", npu_dir.c_str(), mm);
            if (FileExists(ibuf)) {
                int32_t kid = talus_npu_register_kernel(vit_ctx, kbuf, ibuf, mm, kNpuK4352, kNpuN, ebuf, sizeof(ebuf));
                if (kid >= 0) k4352_kernels.push_back(KernelEntry{mm, kNpuK4352, kid});
            }
        }
        return true;
    }

    bool EnsureVitCapacity(int64_t groups) {
        if (groups <= vit_alloc_groups) return true;
        if (!vit_ctx) return false;
        char err[256] = {};
        const size_t max_a_bytes = static_cast<size_t>(kNpuMaxTokens) * kNpuK4352 / 8 * kBytesPer8;
        const size_t max_c_bytes = static_cast<size_t>(kNpuMaxTokens) * kNpuN / 8 * kBytesPer8;
        while (vit_alloc_groups < groups) {
            int32_t a_id = talus_npu_alloc_buffer(vit_ctx, max_a_bytes, err, sizeof(err));
            if (a_id < 0) {
                std::fprintf(stderr, "talus npu: alloc vit A failed: %s\n", err);
                return false;
            }
            vit_a_bufs.push_back(a_id);
            for (uint32_t s = 0; s < kPoolSlices; ++s) {
                int32_t c_id = talus_npu_alloc_buffer(vit_ctx, max_c_bytes, err, sizeof(err));
                if (c_id < 0) {
                    std::fprintf(stderr, "talus npu: alloc vit C failed: %s\n", err);
                    return false;
                }
                vit_c_pool.push_back(c_id);
            }
            ++vit_alloc_groups;
        }
        return true;
    }

    int32_t AllocOrReuseLruBo(size_t b_bytes, uint64_t protect_after_seq, bool is_vit = false) {
        auto& free_map = is_vit ? vit_free_bo_by_size : free_bo_by_size;
        talus_npu_ctx* target_ctx = is_vit ? vit_ctx : ctx;
        if (!target_ctx) return -1;
        auto fit = free_map.find(b_bytes);
        if (fit != free_map.end() && !fit->second.empty()) {
            const int32_t bid = fit->second.back();
            fit->second.pop_back();
            return bid;
        }
        if (lru_bytes + b_bytes > lru_cap_bytes && !lru_weight_cache.empty()) {
            // Ensure any in-flight NPU run using older weights completes before evicting BOs.
            (void)talus_npu_wait(ctx, nullptr);
            if (vit_ctx) (void)talus_npu_wait(vit_ctx, nullptr);
            while (lru_bytes + b_bytes > lru_cap_bytes && !lru_weight_cache.empty()) {
                auto victim = lru_weight_cache.end();
                for (auto it = lru_weight_cache.begin(); it != lru_weight_cache.end(); ++it) {
                    if (it->second.last_use > protect_after_seq) continue;
                    if (victim == lru_weight_cache.end() || it->second.last_use < victim->second.last_use) {
                        victim = it;
                    }
                }
                if (victim == lru_weight_cache.end()) break;
                const int32_t vbid = victim->second.buf_id;
                const size_t vbytes = victim->second.bytes;
                const bool v_vit = victim->second.is_vit;
                lru_bytes -= vbytes;
                lru_weight_cache.erase(victim);
                (v_vit ? vit_free_bo_by_size : free_bo_by_size)[vbytes].push_back(vbid);
            }
            auto fit2 = free_map.find(b_bytes);
            if (fit2 != free_map.end() && !fit2->second.empty()) {
                const int32_t bid = fit2->second.back();
                fit2->second.pop_back();
                return bid;
            }
        }
        char err[256] = {};
        const int32_t bid = talus_npu_alloc_buffer(target_ctx, b_bytes, err, sizeof(err));
        if (bid < 0) {
            // Self-heal under memlock/host-RAM pressure by evicting an LRU BO of matching size.
            if (!lru_weight_cache.empty()) {
                (void)talus_npu_wait(ctx, nullptr);
                if (vit_ctx) (void)talus_npu_wait(vit_ctx, nullptr);
                for (;;) {
                    auto victim = lru_weight_cache.end();
                    for (auto it = lru_weight_cache.begin(); it != lru_weight_cache.end(); ++it) {
                        if (it->second.is_vit != is_vit || it->second.bytes != b_bytes ||
                            it->second.last_use > protect_after_seq) {
                            continue;
                        }
                        if (victim == lru_weight_cache.end() || it->second.last_use < victim->second.last_use) {
                            victim = it;
                        }
                    }
                    if (victim == lru_weight_cache.end()) break;
                    const int32_t vbid = victim->second.buf_id;
                    lru_bytes -= victim->second.bytes;
                    lru_weight_cache.erase(victim);
                    lru_cap_bytes = std::min(lru_cap_bytes, std::max<size_t>(b_bytes, lru_bytes + b_bytes));
                    return vbid;
                }
            }
            std::fprintf(stderr, "talus npu: alloc LRU weight buffer failed: %s\n", err);
            return -1;
        }
        return bid;
    }

    int32_t EnsureLruWeightSlice(
        const void* src_ptr,
        int src_type,
        uint32_t row0,
        uint32_t valid_cols,
        uint32_t k_pad,
        uint32_t k_valid,
        uint32_t cols,
        uint32_t tile_n,
        uint64_t protect_after_seq,
        bool is_vit = false
    ) {
        talus_npu_ctx* target_ctx = is_vit ? vit_ctx : ctx;
        auto& free_map = is_vit ? vit_free_bo_by_size : free_bo_by_size;
        if (!target_ctx) return -1;
        const LruWeightKey key{src_ptr, nullptr, src_type, row0, valid_cols, k_pad, k_valid, cols, tile_n, is_vit};
        auto it = lru_weight_cache.find(key);
        if (it != lru_weight_cache.end()) {
            it->second.last_use = ++lru_seq;
            return it->second.buf_id;
        }
        const size_t b_bytes = static_cast<size_t>(k_pad) * cols / 8 * kBytesPer8;
        const int32_t bid = AllocOrReuseLruBo(b_bytes, protect_after_seq, is_vit);
        if (bid < 0) return -1;

        void* dst_dev = talus_npu_staged_ptr(target_ctx, bid);
        void* stream_use = weight_stream;
        const bool need_scratch = (src_type != 8 && src_type != 1 && src_type != 30);
        if (need_scratch && w_scratch_f16 == nullptr) {
            if (hipMalloc(&w_scratch_f16, static_cast<size_t>(kNpuN) * max_k * sizeof(uint16_t)) != hipSuccess) {
                free_map[b_bytes].push_back(bid);
                return -1;
            }
        }
        if (talus_npu_encode_weights_ggml_tn(
                src_type, src_ptr, k_valid, row0, cols, valid_cols, k_pad, 0, k_valid,
                dst_dev, w_scratch_f16, tile_n, stream_use) != 0) {
            free_map[b_bytes].push_back(bid);
            return -1;
        }
        (void)hipStreamSynchronize(static_cast<hipStream_t>(stream_use));
        talus_npu_finalize_weights(target_ctx, bid);
        lru_weight_cache[key] = LruWeightEntry{bid, b_bytes, ++lru_seq, is_vit};
        lru_bytes += b_bytes;
        return bid;
    }

    int32_t EnsureLruWeightPair(
        const void* ptr_a,
        const void* ptr_b,
        int src_type,
        uint32_t valid_cols,
        uint32_t k_dim,
        uint32_t cols,
        uint32_t tile_n,
        uint64_t protect_after_seq
    ) {
        const LruWeightKey key{ptr_a, ptr_b, src_type, 0, valid_cols, k_dim, k_dim, cols, tile_n};
        auto it = lru_weight_cache.find(key);
        if (it != lru_weight_cache.end()) {
            it->second.last_use = ++lru_seq;
            return it->second.buf_id;
        }
        const size_t b_bytes = static_cast<size_t>(k_dim) * cols / 8 * kBytesPer8;
        const int32_t bid = AllocOrReuseLruBo(b_bytes, protect_after_seq);
        if (bid < 0) return -1;

        void* dst_dev = talus_npu_staged_ptr(ctx, bid);
        void* stream_use = weight_stream;
        const bool need_scratch = (src_type != 8 && src_type != 1 && src_type != 30);
        if (need_scratch && w_scratch_f16 == nullptr) {
            if (hipMalloc(&w_scratch_f16, static_cast<size_t>(kNpuN) * max_k * sizeof(uint16_t)) != hipSuccess) {
                free_bo_by_size[b_bytes].push_back(bid);
                return -1;
            }
        }
        if (talus_npu_encode_weights_ggml_pair_tn(
                src_type, ptr_a, ptr_b, k_dim, cols, valid_cols, k_dim, 0, k_dim,
                dst_dev, w_scratch_f16, tile_n, stream_use) != 0) {
            free_bo_by_size[b_bytes].push_back(bid);
            return -1;
        }
        (void)hipStreamSynchronize(static_cast<hipStream_t>(stream_use));
        talus_npu_finalize_weights(ctx, bid);
        lru_weight_cache[key] = LruWeightEntry{bid, b_bytes, ++lru_seq};
        lru_bytes += b_bytes;
        return bid;
    }

    bool EnsureSmallCapacity() {
        if (small_a_buf >= 0 && small_c_pool.size() == kPoolSlices) return true;
        char err[256] = {};
        const size_t max_a_bytes = static_cast<size_t>(kSmallMaxTokens) * max_k / 8 * kBytesPer8;
        const size_t max_c_bytes = static_cast<size_t>(kSmallMaxTokens) * kNpuN / 8 * kBytesPer8;
        if (small_a_buf < 0) {
            small_a_buf = talus_npu_alloc_buffer(ctx, max_a_bytes, err, sizeof(err));
            if (small_a_buf < 0) {
                std::fprintf(stderr, "talus npu: alloc small A failed: %s\n", err);
                return false;
            }
        }
        while (small_c_pool.size() < kPoolSlices) {
            int32_t c_id = talus_npu_alloc_buffer(ctx, max_c_bytes, err, sizeof(err));
            if (c_id < 0) {
                std::fprintf(stderr, "talus npu: alloc small C failed: %s\n", err);
                return false;
            }
            small_c_pool.push_back(c_id);
        }
        return true;
    }

    int32_t EnsureWeightSlice(
        [[maybe_unused]] void* cs,
        [[maybe_unused]] strata::prefill::Gemm* gemm,
        int64_t layer,
        OpKind op,
        uint32_t slice,
        uint32_t row0,
        uint32_t valid_cols,
        uint32_t k_dim,
        const WeightDesc& w
    ) {
        const void* src_ptr = w.native_data ? w.native_data : w.bf16_data;
        const int src_type = w.native_data ? w.native_type : (w.is_bf16 ? 30 : -1);
        if (!src_ptr || src_type < 0 || w.ne0 != static_cast<int64_t>(k_dim)) return -1;

        SliceKey key{layer, static_cast<uint8_t>(op), slice};
        auto it = weight_cache.find(key);
        if (it != weight_cache.end() && it->second.src_ptr == src_ptr && it->second.src_type == src_type) {
            return it->second.buf_id;
        }

        int32_t buf_id = (it != weight_cache.end()) ? it->second.buf_id : -1;
        if (buf_id < 0) {
            char err[256] = {};
            const size_t b_bytes = static_cast<size_t>(k_dim) * kNpuN / 8 * kBytesPer8;
            buf_id = talus_npu_alloc_buffer(ctx, b_bytes, err, sizeof(err));
            if (buf_id < 0) {
                std::fprintf(stderr, "talus npu: alloc weight buffer failed: %s\n", err);
                return -1;
            }
        }

        void* dst_dev = talus_npu_staged_ptr(ctx, buf_id);
        void* stream_use = weight_stream;
        if (src_type == 8 && w.native_data != nullptr) {
            talus_npu_encode_weights_q8(
                w.native_data, k_dim, row0, kNpuN, valid_cols, k_dim, 0, k_dim, dst_dev, stream_use);
            (void)hipStreamSynchronize(static_cast<hipStream_t>(stream_use));
        } else if (src_type == 1) {
            talus_npu_encode_weights_f16(
                static_cast<const uint16_t*>(src_ptr), k_dim, row0, kNpuN, valid_cols,
                k_dim, 0, k_dim, dst_dev, stream_use);
            (void)hipStreamSynchronize(static_cast<hipStream_t>(stream_use));
        } else if (src_type == 30) {
            talus_npu_encode_weights_bf16(
                static_cast<const uint16_t*>(src_ptr), k_dim, row0, kNpuN, valid_cols,
                k_dim, 0, k_dim, dst_dev, stream_use);
            (void)hipStreamSynchronize(static_cast<hipStream_t>(stream_use));
        } else {
            // Generic GGML quant fallback (Q4_K, Q6_K, IQ4_XS, etc.) via Strata dequant_f16
            if (w_scratch_f16 == nullptr) {
                if (hipMalloc(&w_scratch_f16, static_cast<size_t>(kNpuN) * max_k * sizeof(uint16_t)) != hipSuccess) {
                    return -1;
                }
            }
            strata::kernels::dequant_f16(src_type, src_ptr, row0, valid_cols, k_dim, w_scratch_f16, stream_use);
            talus_npu_encode_weights_f16(
                w_scratch_f16, k_dim, 0, kNpuN, valid_cols, k_dim, 0, k_dim, dst_dev, stream_use);
            (void)hipStreamSynchronize(static_cast<hipStream_t>(stream_use));
        }

        talus_npu_finalize_weights(ctx, buf_id);
        weight_cache[key] = CachedWeight{buf_id, src_ptr, src_type};
        return buf_id;
    }

    void UpdateStatsDelta(StatOp op) {
        talus_npu_stats_t st{};
        talus_npu_get_stats(ctx, &st);
        const double d_wait = std::max(0.0, st.host_wait_us_total - last_wait_us);
        const uint64_t d_cnt = st.waits >= last_waits ? (st.waits - last_waits) : 0;
        last_wait_us = st.host_wait_us_total;
        last_waits = st.waits;
        if (d_cnt == 0) return;
        const double per_wait = d_wait / static_cast<double>(d_cnt);
        TuneBucket& b = buckets[static_cast<size_t>(active_bucket)];
        switch (op) {
            case StatOp::GdnQkv:
                b.qkv_wait_us += per_wait;
                b.qkv_samples += 1;
                break;
            case StatOp::GdnZ:
                b.z_wait_us += per_wait;
                b.z_samples += 1;
                break;
            case StatOp::QsaQ:
                b.q_wait_us += per_wait;
                b.q_samples += 1;
                break;
            case StatOp::OutProj:
                b.out_wait_us += per_wait;
                b.out_samples += 1;
                break;
            case StatOp::Shexp:
                break;
        }
    }
};

PrefillNpu::PrefillNpu() = default;
PrefillNpu::~PrefillNpu() = default;

bool PrefillNpu::EnabledInEnv() {
    if (!ResolveDir().empty()) return true;
    const char* x = std::getenv("TALUS_NPU_XCLBIN");
    const char* i = std::getenv("TALUS_NPU_INSTS");
    return x && x[0] && i && i[0];
}

PrefillNpu* PrefillNpu::GetOrCreate(std::string* err) {
    if (!EnabledInEnv()) return nullptr;
    static std::mutex init_mutex;
    static std::unique_ptr<PrefillNpu> instance;
    static bool attempted = false;
    static std::string cached_err;

    const std::lock_guard lock(init_mutex);
    if (attempted) {
        if (!instance && err) *err = cached_err;
        return instance.get();
    }
    attempted = true;

    const std::string dir = ResolveDir();
    const char* x_env = std::getenv("TALUS_NPU_XCLBIN");
    const char* i_env = std::getenv("TALUS_NPU_INSTS");
    const bool explicit_xclbin = (x_env && x_env[0]) || (i_env && i_env[0]);

    const std::string multi_xclbin = dir.empty() ? std::string() : (dir + "/talus_npu_aie2p.xclbin");
    const std::string multi_inst_4096 = dir.empty() ? std::string() : (dir + "/insts_4096x2560x1024.bin");
    const bool use_multi = !explicit_xclbin && !dir.empty() && FileExists(multi_xclbin) && FileExists(multi_inst_4096);

    std::string xclbin;
    std::string insts;
    std::string kname = "MLIR_AIE";
    if (use_multi) {
        xclbin = multi_xclbin;
        insts = multi_inst_4096;
        kname = "GEMM_4096_2560_1024";
    } else {
        xclbin = (x_env && x_env[0]) ? std::string(x_env) : (dir + "/final_4096x2560x1024_128x64x128.xclbin");
        insts = (i_env && i_env[0]) ? std::string(i_env) : (dir + "/insts_4096x2560x1024_128x64x128.txt");
    }

    talus_npu_config_t cfg{};
    talus_npu_config_default(&cfg);
    cfg.xclbin_path = xclbin.c_str();
    cfg.insts_path = insts.c_str();
    cfg.kernel_name = kname.c_str();
    cfg.tokens = kNpuMaxTokens;
    cfg.k = kNpuK2560;
    cfg.n = kNpuN;

    char buf[512] = {};
    talus_npu_ctx* ctx = nullptr;
    if (talus_npu_create(&cfg, &ctx, buf, sizeof(buf)) != 0 || ctx == nullptr) {
        cached_err = buf[0] ? std::string(buf) : "talus_npu_create failed";
        std::fprintf(stderr, "talus npu: disabled (%s)\n", cached_err.c_str());
        if (err) *err = cached_err;
        return nullptr;
    }

    auto p = std::unique_ptr<PrefillNpu>(new PrefillNpu());
    p->impl_ = std::make_unique<Impl>();
    Impl& m = *p->impl_;
    m.ctx = ctx;
    m.npu_dir = dir;
    m.multi_kernel = use_multi;
    m.k2560_kernels.push_back(KernelEntry{kNpuMaxTokens, kNpuK2560, 0});

    if (use_multi) {
        constexpr std::array<uint32_t, 6> kExtraM2560 = {2048, 1024, 512, 256, 128, 64};
        for (uint32_t mm : kExtraM2560) {
            char kbuf[64], ibuf[512], ebuf[256] = {};
            std::snprintf(kbuf, sizeof(kbuf), "GEMM_%u_2560_1024", mm);
            std::snprintf(ibuf, sizeof(ibuf), "%s/insts_%ux2560x1024.bin", dir.c_str(), mm);
            if (FileExists(ibuf)) {
                int32_t kid = talus_npu_register_kernel(ctx, kbuf, ibuf, mm, kNpuK2560, kNpuN, ebuf, sizeof(ebuf));
                if (kid >= 0) {
                    m.k2560_kernels.push_back(KernelEntry{mm, kNpuK2560, kid});
                } else {
                    std::fprintf(stderr, "talus npu: skipping %s (%s)\n", kbuf, ebuf);
                }
            }
        }
        constexpr std::array<uint32_t, 4> kM6144 = {4096, 2048, 1024, 512};
        for (uint32_t mm : kM6144) {
            char kbuf[64], ibuf[512], ebuf[256] = {};
            std::snprintf(kbuf, sizeof(kbuf), "GEMM_%u_6144_1024", mm);
            std::snprintf(ibuf, sizeof(ibuf), "%s/insts_%ux6144x1024.bin", dir.c_str(), mm);
            if (FileExists(ibuf)) {
                int32_t kid = talus_npu_register_kernel(ctx, kbuf, ibuf, mm, kNpuK6144, kNpuN, ebuf, sizeof(ebuf));
                if (kid >= 0) {
                    m.k6144_kernels.push_back(KernelEntry{mm, kNpuK6144, kid});
                    m.has_k6144 = true;
                    m.max_k = std::max(m.max_k, kNpuK6144);
                } else {
                    std::fprintf(stderr, "talus npu: skipping %s (%s)\n", kbuf, ebuf);
                }
            }
        }
        constexpr std::array<uint32_t, 5> kM5120_2048 = {4096, 2048, 1024, 512, 64};
        for (uint32_t mm : kM5120_2048) {
            char kbuf[64], ibuf[512], ebuf[256] = {};
            std::snprintf(kbuf, sizeof(kbuf), "GEMM_%u_5120_1024", mm);
            std::snprintf(ibuf, sizeof(ibuf), "%s/insts_%ux5120x1024.bin", dir.c_str(), mm);
            if (FileExists(ibuf)) {
                int32_t kid = talus_npu_register_kernel(ctx, kbuf, ibuf, mm, kNpuK5120, kNpuN, ebuf, sizeof(ebuf));
                if (kid >= 0) {
                    m.k5120_kernels.push_back(KernelEntry{mm, kNpuK5120, kid});
                    m.has_k5120 = true;
                    m.max_k = std::max(m.max_k, kNpuK5120);
                } else {
                    std::fprintf(stderr, "talus npu: skipping %s (%s)\n", kbuf, ebuf);
                }
            }
        }
        for (uint32_t mm : kM5120_2048) {
            char kbuf[64], ibuf[512], ebuf[256] = {};
            std::snprintf(kbuf, sizeof(kbuf), "GEMM_%u_2048_1024", mm);
            std::snprintf(ibuf, sizeof(ibuf), "%s/insts_%ux2048x1024.bin", dir.c_str(), mm);
            if (FileExists(ibuf)) {
                int32_t kid = talus_npu_register_kernel(ctx, kbuf, ibuf, mm, kNpuK2048, kNpuN, ebuf, sizeof(ebuf));
                if (kid >= 0) {
                    m.k2048_kernels.push_back(KernelEntry{mm, kNpuK2048, kid});
                    m.has_k2048 = true;
                } else {
                    std::fprintf(stderr, "talus npu: skipping %s (%s)\n", kbuf, ebuf);
                }
            }
        }
        constexpr std::array<uint32_t, 6> kMN1280 = {4096, 2048, 1024, 512, 256, 128};
        for (uint32_t mm : kMN1280) {
            char kbuf[64], ibuf[512], ebuf[256] = {};
            std::snprintf(kbuf, sizeof(kbuf), "GEMM_%u_2560_1280", mm);
            std::snprintf(ibuf, sizeof(ibuf), "%s/insts_%ux2560x1280.bin", dir.c_str(), mm);
            if (FileExists(ibuf)) {
                int32_t kid = talus_npu_register_kernel(ctx, kbuf, ibuf, mm, kNpuK2560, kNpuN1280, ebuf, sizeof(ebuf));
                if (kid >= 0) {
                    m.k2560_n1280_kernels.push_back(KernelEntry{mm, kNpuK2560, kid});
                    m.has_n1280 = true;
                } else {
                    std::fprintf(stderr, "talus npu: skipping %s (%s)\n", kbuf, ebuf);
                }
            }
        }
        constexpr std::array<uint32_t, 5> kMK640 = {4096, 2048, 1024, 512, 256};
        for (uint32_t mm : kMK640) {
            char kbuf[64], ibuf[512], ebuf[256] = {};
            std::snprintf(kbuf, sizeof(kbuf), "GEMM_%u_640_2560", mm);
            std::snprintf(ibuf, sizeof(ibuf), "%s/insts_%ux640x2560.bin", dir.c_str(), mm);
            if (FileExists(ibuf)) {
                int32_t kid = talus_npu_register_kernel(ctx, kbuf, ibuf, mm, kNpuK640, kNpuN2560, ebuf, sizeof(ebuf));
                if (kid >= 0) {
                    m.k640_n2560_kernels.push_back(KernelEntry{mm, kNpuK640, kid});
                    m.has_k640 = true;
                } else {
                    std::fprintf(stderr, "talus npu: skipping %s (%s)\n", kbuf, ebuf);
                }
            }
        }
        if (FileExists(dir + "/talus_npu_vit_aie2p.xclbin") &&
            FileExists(dir + "/insts_4096x1152x1024.bin")) {
            m.has_vit = true;
            m.max_k = std::max(m.max_k, kNpuK4352);
        }
    }

    if (hipStreamCreateWithFlags(&m.weight_stream, hipStreamNonBlocking) != hipSuccess) {
        cached_err = "hipStreamCreateWithFlags failed for PrefillNpu weight_stream";
        std::fprintf(stderr, "talus npu: disabled (%s)\n", cached_err.c_str());
        if (err) *err = cached_err;
        return nullptr;
    }
    m.ready_evs.resize(kReadyEventPoolSize, nullptr);
    for (auto& ev : m.ready_evs) {
        if (hipEventCreateWithFlags(&ev, hipEventDisableTiming) != hipSuccess) {
            cached_err = "hipEventCreateWithFlags failed for PrefillNpu";
            std::fprintf(stderr, "talus npu: disabled (%s)\n", cached_err.c_str());
            if (err) *err = cached_err;
            return nullptr;
        }
    }

    const int default_min_t = 512;
    m.min_t = std::max(64, EnvInt("TALUS_NPU_MIN_T", default_min_t));
    m.max_groups = std::clamp(EnvInt("TALUS_NPU_MAX_GROUPS", static_cast<int>(kMaxGroups)), 1, static_cast<int>(kMaxGroups));
    m.qkv_slices_cfg = EnvInt("TALUS_NPU_QKV_SLICES", -1);
    m.z_slices_cfg = EnvInt("TALUS_NPU_Z_SLICES", -1);
    m.q_slices_cfg = EnvInt("TALUS_NPU_Q_SLICES", -1);
    m.out_slices_cfg = EnvInt("TALUS_NPU_OUT_SLICES", 0);
    m.shexp_on = EnvInt("TALUS_NPU_SHEXP", 1) != 0;
    const bool has_shexp_packed = !m.KernelsForKN(kNpuK, kShexpPackedN).empty();
    m.shexp_n1280_on = has_shexp_packed && EnvInt("TALUS_NPU_SHEXP_N1280", 1) != 0;
    m.shexp_down_on = m.has_k640 && EnvInt("TALUS_NPU_SHEXP_DOWN", 0) != 0;
    m.hot_moe_on = m.has_n1280 && m.has_k640 && EnvInt("TALUS_NPU_HOT_MOE", 0) != 0;
    m.hot_min_rows = std::max(64, EnvInt("TALUS_NPU_HOT_MOE_MIN_ROWS", 192));
    m.hot_max_experts = std::clamp(EnvInt("TALUS_NPU_HOT_MOE_MAX", 12), 1, 64);
    m.vit_npu_on = m.has_vit && EnvInt("TALUS_NPU_VISION", 0) != 0;
    const int cache_mib = std::max(128, EnvInt("TALUS_NPU_WEIGHT_CACHE_MIB", 2048));
    m.lru_cap_bytes = static_cast<size_t>(cache_mib) << 20;
    m.auto_tune = EnvInt("TALUS_NPU_AUTO_TUNE", 0) != 0;

    for (auto& b : m.buckets) {
        if (m.qkv_slices_cfg >= 0) {
            b.qkv_slices = static_cast<uint32_t>(std::clamp(m.qkv_slices_cfg, 0, static_cast<int>(kQkvSlicesMax)));
        }
        if (m.z_slices_cfg >= 0) {
            b.z_slices = static_cast<uint32_t>(std::clamp(m.z_slices_cfg, 0, static_cast<int>(kZSlicesMax)));
        }
        if (m.q_slices_cfg >= 0) {
            b.q_slices = static_cast<uint32_t>(std::clamp(m.q_slices_cfg, 0, static_cast<int>(kQSlicesMax)));
        }
        if (!m.has_k6144 || m.out_slices_cfg <= 0) {
            b.out_slices = 0;
        } else {
            b.out_slices = static_cast<uint32_t>(std::clamp(m.out_slices_cfg, 0, static_cast<int>(kOutSlicesMax)));
        }
    }

    char safety[256] = {};
    (void)talus_npu_check_env_safety(safety, sizeof(safety));
    std::fprintf(
        stderr,
        "talus npu: enabled (%s, kernels=%zu+%zu+%zu+%zu+%zu+%zu+%zu+%zu, min_T=%lld, qkv_slices=%u%s, z_slices=%u%s, q_slices=%u%s, out_slices=%u%s, shexp=%s%s, hot_moe=%s, vit=%s, lru=%dMiB, %s)\n",
        use_multi ? "multi-M aie2p" : "4096x2560x1024",
        m.k2560_kernels.size(), m.k6144_kernels.size(), m.k5120_kernels.size(), m.k2048_kernels.size(),
        m.k2560_n1280_kernels.size(), m.k640_n2560_kernels.size(), m.k1152_kernels.size(), m.k4352_kernels.size(),
        static_cast<long long>(m.min_t),
        m.buckets[2].qkv_slices, m.qkv_slices_cfg < 0 && m.auto_tune ? " auto" : "",
        m.buckets[2].z_slices, m.z_slices_cfg < 0 && m.auto_tune ? " auto" : "",
        m.buckets[2].q_slices, m.q_slices_cfg < 0 && m.auto_tune ? " auto" : "",
        m.buckets[2].out_slices, m.has_k6144 && m.out_slices_cfg < 0 && m.auto_tune ? " auto" : "",
        m.shexp_on ? (m.shexp_n1280_on ? (kShexpPackedN == kNpuN1280 ? "dense1280" : "packed1024") : "on") : "off",
        m.shexp_down_on ? "+down" : "",
        m.hot_moe_on ? "on" : "off",
        m.vit_npu_on ? "on" : "off",
        cache_mib,
        safety
    );

    instance = std::move(p);
    return instance.get();
}

bool PrefillNpu::Available() const noexcept {
    if (!impl_ || !impl_->ctx) return false;
    if (talus_npu_healthy(impl_->ctx) != 0) return true;
    if (!impl_->op_inflight.load(std::memory_order_acquire) &&
        !impl_->small_inflight.load(std::memory_order_acquire)) {
        return talus_npu_try_recover(impl_->ctx) != 0;
    }
    return false;
}

bool PrefillNpu::Eligible(int64_t t_n) const noexcept {
    if (!Available()) return false;
    if (t_n < impl_->min_t) return false;
    return t_n <= impl_->max_groups * static_cast<int64_t>(kNpuMaxTokens);
}

bool PrefillNpu::HasSmallKernel(uint32_t m, uint32_t k_dim) const noexcept {
    if (!Available()) return false;
    const auto& ks = impl_->KernelsForK(k_dim);
    for (const auto& e : ks) {
        if (e.m == m) return true;
    }
    return false;
}

bool PrefillNpu::HasVit() const noexcept {
    return Available() && impl_->has_vit && impl_->vit_npu_on;
}

void PrefillNpu::SetContext(const void* wt_ptr) {
    if (!impl_) return;
    const std::lock_guard lock(impl_->mutex);
    if (impl_->current_wt != wt_ptr) {
        impl_->current_wt = wt_ptr;
    }
    impl_->cached_a_layer = -1;
    impl_->cached_a_tn = 0;
    impl_->cached_a_npu_rows = 0;
}

void PrefillNpu::SetMixedHStride(int64_t ldh) {
    if (!impl_) return;
    const std::lock_guard lock(impl_->mutex);
    impl_->mixed_h_stride = ldh > 0 ? static_cast<size_t>(ldh) : 0;
}

void* PrefillNpu::RawCtx() const noexcept {
    return impl_ ? impl_->ctx : nullptr;
}

void PrefillNpu::WaitCallback(void* arg) {
    auto* self = static_cast<PrefillNpu*>(arg);
    (void)self;
}

bool PrefillNpu::StartGdnQkv(
    void* cs,
    strata::prefill::Gemm* gemm,
    int64_t layer,
    const WeightDesc& wqkv,
    const uint16_t* mixed_h,
    int64_t t_n,
    int64_t* qkv_gpu_cols_out,
    int64_t* npu_rows_out
) {
    if (qkv_gpu_cols_out) *qkv_gpu_cols_out = kQkvCols;
    if (npu_rows_out) *npu_rows_out = 0;
    if (!Eligible(t_n) || wqkv.ne0 != kNpuK || wqkv.ne1 != kQkvCols || mixed_h == nullptr) return false;
    const std::lock_guard lock(impl_->mutex);
    Impl& m = *impl_;
    if (m.op_inflight.exchange(false)) {
        (void)talus_npu_wait(m.ctx, cs);
    }
    m.cached_a_layer = -1;
    m.cached_a_tn = 0;
    m.cached_a_npu_rows = 0;

    const int bucket = BucketForTokens(t_n);
    const uint32_t slices = m.buckets[static_cast<size_t>(bucket)].qkv_slices;
    if (slices == 0) return false;

    m.plan_scratch.clear();
    int64_t npu_rows = 0;
    if (!m.PlanGroups(t_n, kNpuK, npu_rows_out != nullptr, &m.plan_scratch, &npu_rows)) return false;
    if (!m.EnsureCapacity(static_cast<int64_t>(m.plan_scratch.size()))) return false;

    const uint32_t gpu_cols = kQkvCols - slices * kNpuN;
    const uint32_t slice0 = kQkvSlicesMax - slices;

    int32_t b_ids[kPoolSlices] = {};
    for (uint32_t s = 0; s < slices; ++s) {
        const uint32_t row0 = gpu_cols + s * kNpuN;
        const int32_t bid = m.EnsureWeightSlice(cs, gemm, layer, OpKind::GdnQkv, slice0 + s, row0, kNpuN, kNpuK, wqkv);
        if (bid < 0) return false;
        b_ids[s] = bid;
    }

    void* stage = talus_npu_stage_stream(m.ctx);
    hipEvent_t ready_ev = m.NextReadyEvent();
    if (hipEventRecord(ready_ev, static_cast<hipStream_t>(cs)) != hipSuccess) return false;
    if (hipStreamWaitEvent(static_cast<hipStream_t>(stage), ready_ev, 0) != hipSuccess) return false;

    const size_t x_ld = m.mixed_h_stride > 0 ? m.mixed_h_stride : kNpuK;
    for (size_t g = 0; g < m.plan_scratch.size(); ++g) {
        const GroupPlan& gp = m.plan_scratch[g];
        const int32_t a_id = m.a_bufs[g];
        const uint16_t* x_g = mixed_h + static_cast<size_t>(gp.row_offset) * x_ld;
        talus_npu_encode_activations_f16(
            x_g, x_ld, gp.kernel_rows, gp.valid_rows, kNpuK, 0, kNpuK, talus_npu_device_ptr(m.ctx, a_id), stage);

        int32_t c_ids[kPoolSlices] = {};
        for (uint32_t s = 0; s < slices; ++s) {
            c_ids[s] = m.c_pool[g * kPoolSlices + kQkvPoolOffset + s];
        }
        if (talus_npu_submit_kernel(m.ctx, gp.kernel_id, stage, a_id, b_ids, c_ids, static_cast<int32_t>(slices)) == 0) {
            if (g > 0) (void)talus_npu_wait(m.ctx, cs);
            return false;
        }
    }

    m.op_inflight.store(true);
    m.active_plan.swap(m.plan_scratch);
    m.active_npu_rows = npu_rows;
    m.active_bucket = bucket;
    m.active_qkv_gpu_cols = gpu_cols;
    m.active_qkv_slices = slices;
    m.cached_a_layer = layer;
    m.cached_a_tn = t_n;
    m.cached_a_npu_rows = npu_rows;
    if (qkv_gpu_cols_out) *qkv_gpu_cols_out = static_cast<int64_t>(gpu_cols);
    if (npu_rows_out) *npu_rows_out = npu_rows;
    return true;
}

bool PrefillNpu::FinishGdnQkv(void* cs, float* qkv_dev, [[maybe_unused]] int64_t t_n) {
    if (!impl_ || !impl_->ctx || qkv_dev == nullptr) return false;
    const std::lock_guard lock(impl_->mutex);
    Impl& m = *impl_;
    m.op_inflight.store(false);
    if (talus_npu_wait(m.ctx, cs) == 0 || talus_npu_healthy(m.ctx) == 0) return false;
    m.UpdateStatsDelta(StatOp::GdnQkv);

    for (size_t g = 0; g < m.active_plan.size(); ++g) {
        const GroupPlan& gp = m.active_plan[g];
        float* dst_g = qkv_dev + static_cast<size_t>(gp.row_offset) * kQkvCols;
        for (uint32_t s = 0; s < m.active_qkv_slices; ++s) {
            const int32_t c_id = m.c_pool[g * kPoolSlices + kQkvPoolOffset + s];
            const uint32_t col0 = m.active_qkv_gpu_cols + s * kNpuN;
            talus_npu_decode_output(
                talus_npu_device_ptr(m.ctx, c_id), dst_g, gp.kernel_rows, gp.valid_rows, kNpuN,
                kQkvCols, col0, 0, kNpuN, cs);
        }
    }
    return true;
}

bool PrefillNpu::StartGdnZ(
    void* cs,
    strata::prefill::Gemm* gemm,
    int64_t layer,
    const WeightDesc& wg,
    const uint16_t* mixed_h,
    int64_t t_n,
    int64_t* z_gpu_cols_out,
    int64_t* npu_rows_out
) {
    if (z_gpu_cols_out) *z_gpu_cols_out = kZCols;
    if (npu_rows_out) *npu_rows_out = 0;
    if (!Eligible(t_n) || wg.ne0 != kNpuK || wg.ne1 != kZCols || mixed_h == nullptr) return false;
    const std::lock_guard lock(impl_->mutex);
    Impl& m = *impl_;
    if (m.op_inflight.exchange(false)) {
        (void)talus_npu_wait(m.ctx, cs);
    }

    const int bucket = BucketForTokens(t_n);
    const uint32_t slices = m.buckets[static_cast<size_t>(bucket)].z_slices;
    if (slices == 0) {
        m.cached_a_layer = -1;
        m.cached_a_tn = 0;
        m.cached_a_npu_rows = 0;
        return false;
    }

    m.plan_scratch.clear();
    int64_t npu_rows = 0;
    if (!m.PlanGroups(t_n, kNpuK, npu_rows_out != nullptr, &m.plan_scratch, &npu_rows)) return false;
    if (!m.EnsureCapacity(static_cast<int64_t>(m.plan_scratch.size()))) return false;

    const bool reuse_a = (m.cached_a_layer == layer && m.cached_a_tn == t_n && m.cached_a_npu_rows == npu_rows);
    m.cached_a_layer = -1;
    m.cached_a_tn = 0;
    m.cached_a_npu_rows = 0;

    const uint32_t gpu_cols = kZCols - slices * kNpuN;
    const uint32_t slice0 = kZSlicesMax - slices;

    int32_t b_ids[kPoolSlices] = {};
    for (uint32_t s = 0; s < slices; ++s) {
        const uint32_t row0 = gpu_cols + s * kNpuN;
        const int32_t bid = m.EnsureWeightSlice(cs, gemm, layer, OpKind::GdnZ, slice0 + s, row0, kNpuN, kNpuK, wg);
        if (bid < 0) return false;
        b_ids[s] = bid;
    }

    void* stage = nullptr;
    if (!reuse_a) {
        stage = talus_npu_stage_stream(m.ctx);
        hipEvent_t ready_ev = m.NextReadyEvent();
        if (hipEventRecord(ready_ev, static_cast<hipStream_t>(cs)) != hipSuccess) return false;
        if (hipStreamWaitEvent(static_cast<hipStream_t>(stage), ready_ev, 0) != hipSuccess) return false;
    }

    for (size_t g = 0; g < m.plan_scratch.size(); ++g) {
        const GroupPlan& gp = m.plan_scratch[g];
        const int32_t a_id = m.a_bufs[g];
        if (!reuse_a) {
            const size_t x_ld = m.mixed_h_stride > 0 ? m.mixed_h_stride : kNpuK;
            const uint16_t* x_g = mixed_h + static_cast<size_t>(gp.row_offset) * x_ld;
            talus_npu_encode_activations_f16(
                x_g, x_ld, gp.kernel_rows, gp.valid_rows, kNpuK, 0, kNpuK, talus_npu_device_ptr(m.ctx, a_id), stage);
        }

        int32_t c_ids[kPoolSlices] = {};
        for (uint32_t s = 0; s < slices; ++s) {
            c_ids[s] = m.c_pool[g * kPoolSlices + s];
        }
        if (talus_npu_submit_kernel(m.ctx, gp.kernel_id, stage, a_id, b_ids, c_ids, static_cast<int32_t>(slices)) == 0) {
            if (g > 0) (void)talus_npu_wait(m.ctx, cs);
            return false;
        }
    }

    m.op_inflight.store(true);
    m.active_z_group_tokens = m.plan_scratch[0].kernel_rows;
    m.active_plan.swap(m.plan_scratch);
    m.active_npu_rows = npu_rows;
    m.active_bucket = bucket;
    m.active_z_gpu_cols = gpu_cols;
    if (z_gpu_cols_out) *z_gpu_cols_out = static_cast<int64_t>(gpu_cols);
    if (npu_rows_out) *npu_rows_out = npu_rows;
    return true;
}

void PrefillNpu::GdnRecurrence(
    float* state, const float* h, const float* gate, const float* beta, const float* z,
    const float* gamma, float eps, float* y, uint16_t* y16, int64_t t, void* stream,
    int64_t ld16
) {
    struct WaitArg {
        PrefillNpu* npu;
        void* stream;
    } arg{this, stream};
    auto cb = [](void* p) {
        auto* a = static_cast<WaitArg*>(p);
        a->npu->WaitGdnZ(a->stream);
    };
    const uint8_t* const* z_streams = nullptr;
    uint32_t z_gpu_cols = kZCols;
    uint32_t z_tokens = kNpuMaxTokens;
    uint32_t z_npu_valid = static_cast<uint32_t>(t);
    {
        const std::lock_guard lock(impl_->mutex);
        z_streams = impl_->z_ptrs_dev;
        z_gpu_cols = impl_->active_z_gpu_cols;
        z_tokens = impl_->active_z_group_tokens;
        z_npu_valid = static_cast<uint32_t>(std::min<int64_t>(t, impl_->active_npu_rows));
    }
    strata::prefill::gdn_recurrence_npu(
        state, h, gate, beta, z, gamma, eps, y, y16, t, stream, ld16,
        cb, &arg, z_streams, kZSlicesMax, z_tokens, z_gpu_cols, z_npu_valid);
}

void PrefillNpu::WaitGdnZ(void* cs) {
    if (!impl_ || !impl_->ctx) return;
    talus_npu_wait(impl_->ctx, cs);
    const std::lock_guard lock(impl_->mutex);
    impl_->op_inflight.store(false);
    impl_->UpdateStatsDelta(StatOp::GdnZ);
}

bool PrefillNpu::StartQsaQ(
    void* cs,
    strata::prefill::Gemm* gemm,
    int64_t layer,
    const WeightDesc& wq,
    const uint16_t* mixed_h,
    int64_t t_n,
    int64_t* q_gpu_cols_out,
    int64_t* npu_rows_out
) {
    if (q_gpu_cols_out) *q_gpu_cols_out = kQCols;
    if (npu_rows_out) *npu_rows_out = 0;
    if (!Eligible(t_n) || wq.ne0 != kNpuK || wq.ne1 != kQCols || mixed_h == nullptr) return false;
    const std::lock_guard lock(impl_->mutex);
    Impl& m = *impl_;
    if (m.op_inflight.exchange(false)) {
        (void)talus_npu_wait(m.ctx, cs);
    }
    m.cached_a_layer = -1;
    m.cached_a_tn = 0;
    m.cached_a_npu_rows = 0;

    const int bucket = BucketForTokens(t_n);
    const uint32_t slices = m.buckets[static_cast<size_t>(bucket)].q_slices;
    if (slices == 0) return false;

    m.plan_scratch.clear();
    int64_t npu_rows = 0;
    if (!m.PlanGroups(t_n, kNpuK, npu_rows_out != nullptr, &m.plan_scratch, &npu_rows)) return false;
    if (!m.EnsureCapacity(static_cast<int64_t>(m.plan_scratch.size()))) return false;

    const uint32_t gpu_cols = kQCols - slices * kNpuN;
    const uint32_t slice0 = kQSlicesMax - slices;

    int32_t b_ids[kPoolSlices] = {};
    for (uint32_t s = 0; s < slices; ++s) {
        const uint32_t row0 = gpu_cols + s * kNpuN;
        const int32_t bid = m.EnsureWeightSlice(cs, gemm, layer, OpKind::QsaQ, slice0 + s, row0, kNpuN, kNpuK, wq);
        if (bid < 0) return false;
        b_ids[s] = bid;
    }

    void* stage = talus_npu_stage_stream(m.ctx);
    hipEvent_t ready_ev = m.NextReadyEvent();
    if (hipEventRecord(ready_ev, static_cast<hipStream_t>(cs)) != hipSuccess) return false;
    if (hipStreamWaitEvent(static_cast<hipStream_t>(stage), ready_ev, 0) != hipSuccess) return false;

    const size_t x_ld = m.mixed_h_stride > 0 ? m.mixed_h_stride : kNpuK;
    for (size_t g = 0; g < m.plan_scratch.size(); ++g) {
        const GroupPlan& gp = m.plan_scratch[g];
        const int32_t a_id = m.a_bufs[g];
        const uint16_t* x_g = mixed_h + static_cast<size_t>(gp.row_offset) * x_ld;
        talus_npu_encode_activations_f16(
            x_g, x_ld, gp.kernel_rows, gp.valid_rows, kNpuK, 0, kNpuK, talus_npu_device_ptr(m.ctx, a_id), stage);

        int32_t c_ids[kPoolSlices] = {};
        for (uint32_t s = 0; s < slices; ++s) {
            c_ids[s] = m.c_pool[g * kPoolSlices + s];
        }
        if (talus_npu_submit_kernel(m.ctx, gp.kernel_id, stage, a_id, b_ids, c_ids, static_cast<int32_t>(slices)) == 0) {
            if (g > 0) (void)talus_npu_wait(m.ctx, cs);
            return false;
        }
    }

    m.op_inflight.store(true);
    m.active_plan.swap(m.plan_scratch);
    m.active_npu_rows = npu_rows;
    m.active_bucket = bucket;
    m.active_q_gpu_cols = gpu_cols;
    m.active_q_slices = slices;
    if (q_gpu_cols_out) *q_gpu_cols_out = static_cast<int64_t>(gpu_cols);
    if (npu_rows_out) *npu_rows_out = npu_rows;
    return true;
}

bool PrefillNpu::FinishQsaQ(void* cs, float* qf_dev, [[maybe_unused]] int64_t t_n) {
    if (!impl_ || !impl_->ctx || qf_dev == nullptr) return false;
    const std::lock_guard lock(impl_->mutex);
    Impl& m = *impl_;
    m.op_inflight.store(false);
    if (talus_npu_wait(m.ctx, cs) == 0 || talus_npu_healthy(m.ctx) == 0) return false;
    m.UpdateStatsDelta(StatOp::QsaQ);

    for (size_t g = 0; g < m.active_plan.size(); ++g) {
        const GroupPlan& gp = m.active_plan[g];
        float* dst_g = qf_dev + static_cast<size_t>(gp.row_offset) * kQCols;
        for (uint32_t s = 0; s < m.active_q_slices; ++s) {
            const int32_t c_id = m.c_pool[g * kPoolSlices + s];
            const uint32_t col0 = m.active_q_gpu_cols + s * kNpuN;
            talus_npu_decode_output(
                talus_npu_device_ptr(m.ctx, c_id), dst_g, gp.kernel_rows, gp.valid_rows, kNpuN,
                kQCols, col0, 0, kNpuN, cs);
        }
    }
    return true;
}

bool PrefillNpu::StartOutProj(
    void* cs,
    strata::prefill::Gemm* gemm,
    int64_t layer,
    const WeightDesc& wo,
    const uint16_t* act_h,
    int64_t t_n,
    int64_t ldx,
    int64_t* out_gpu_cols_out,
    int64_t* npu_rows_out
) {
    if (out_gpu_cols_out) *out_gpu_cols_out = kOutCols;
    if (npu_rows_out) *npu_rows_out = 0;
    if (!impl_ || !impl_->has_k6144 || !Eligible(t_n) || wo.ne0 != kNpuOutK || wo.ne1 != kOutCols || act_h == nullptr) {
        return false;
    }
    const std::lock_guard lock(impl_->mutex);
    Impl& m = *impl_;
    if (m.op_inflight.exchange(false)) {
        (void)talus_npu_wait(m.ctx, cs);
    }
    m.cached_a_layer = -1;
    m.cached_a_tn = 0;
    m.cached_a_npu_rows = 0;

    const int bucket = BucketForTokens(t_n);
    const uint32_t slices = m.buckets[static_cast<size_t>(bucket)].out_slices;
    if (slices == 0) return false;

    m.plan_scratch.clear();
    int64_t npu_rows = 0;
    if (!m.PlanGroups(t_n, kNpuOutK, npu_rows_out != nullptr, &m.plan_scratch, &npu_rows)) return false;
    if (ldx > 0 && ldx != static_cast<int64_t>(kNpuOutK) && npu_rows < t_n && (t_n - npu_rows) < 64) {
        // Gemm::native padded-X path requires T >= 64 for the GPU tail slice; cover all rows on NPU instead.
        m.plan_scratch.clear();
        if (!m.PlanGroups(t_n, kNpuOutK, false, &m.plan_scratch, &npu_rows)) return false;
    }
    if (!m.EnsureCapacity(static_cast<int64_t>(m.plan_scratch.size()))) return false;

    const uint32_t gpu_cols = kOutCols - slices * kNpuN;
    const uint32_t slice0 = kOutSlicesMax - slices;
    const size_t stride_x = (ldx > 0) ? static_cast<size_t>(ldx) : static_cast<size_t>(kNpuOutK);

    int32_t b_ids[kPoolSlices] = {};
    for (uint32_t s = 0; s < slices; ++s) {
        const uint32_t row0 = gpu_cols + s * kNpuN;
        const int32_t bid = m.EnsureWeightSlice(cs, gemm, layer, OpKind::OutProj, slice0 + s, row0, kNpuN, kNpuOutK, wo);
        if (bid < 0) return false;
        b_ids[s] = bid;
    }

    void* stage = talus_npu_stage_stream(m.ctx);
    hipEvent_t ready_ev = m.NextReadyEvent();
    if (hipEventRecord(ready_ev, static_cast<hipStream_t>(cs)) != hipSuccess) return false;
    if (hipStreamWaitEvent(static_cast<hipStream_t>(stage), ready_ev, 0) != hipSuccess) return false;

    for (size_t g = 0; g < m.plan_scratch.size(); ++g) {
        const GroupPlan& gp = m.plan_scratch[g];
        const int32_t a_id = m.a_bufs[g];
        const uint16_t* x_g = act_h + static_cast<size_t>(gp.row_offset) * stride_x;
        talus_npu_encode_activations_f16(
            x_g, stride_x, gp.kernel_rows, gp.valid_rows, kNpuOutK, 0, kNpuOutK,
            talus_npu_device_ptr(m.ctx, a_id), stage);

        int32_t c_ids[kPoolSlices] = {};
        for (uint32_t s = 0; s < slices; ++s) {
            c_ids[s] = m.c_pool[g * kPoolSlices + s];
        }
        if (talus_npu_submit_kernel(m.ctx, gp.kernel_id, stage, a_id, b_ids, c_ids, static_cast<int32_t>(slices)) == 0) {
            if (g > 0) (void)talus_npu_wait(m.ctx, cs);
            return false;
        }
    }

    m.op_inflight.store(true);
    m.active_plan.swap(m.plan_scratch);
    m.active_npu_rows = npu_rows;
    m.active_bucket = bucket;
    m.active_out_gpu_cols = gpu_cols;
    m.active_out_slices = slices;
    if (out_gpu_cols_out) *out_gpu_cols_out = static_cast<int64_t>(gpu_cols);
    if (npu_rows_out) *npu_rows_out = npu_rows;
    return true;
}

bool PrefillNpu::FinishOutProj(void* cs, float* bo_dev, [[maybe_unused]] int64_t t_n) {
    if (!impl_ || !impl_->ctx || bo_dev == nullptr) return false;
    const std::lock_guard lock(impl_->mutex);
    Impl& m = *impl_;
    m.op_inflight.store(false);
    if (talus_npu_wait(m.ctx, cs) == 0 || talus_npu_healthy(m.ctx) == 0) return false;
    m.UpdateStatsDelta(StatOp::OutProj);

    for (size_t g = 0; g < m.active_plan.size(); ++g) {
        const GroupPlan& gp = m.active_plan[g];
        float* dst_g = bo_dev + static_cast<size_t>(gp.row_offset) * kOutCols;
        for (uint32_t s = 0; s < m.active_out_slices; ++s) {
            const int32_t c_id = m.c_pool[g * kPoolSlices + s];
            const uint32_t col0 = m.active_out_gpu_cols + s * kNpuN;
            talus_npu_decode_output(
                talus_npu_device_ptr(m.ctx, c_id), dst_g, gp.kernel_rows, gp.valid_rows, kNpuN,
                kOutCols, col0, 0, kNpuN, cs);
        }
    }
    return true;
}

bool PrefillNpu::StartMoeShexp(
    void* cs,
    strata::prefill::Gemm* gemm,
    int64_t layer,
    const WeightDesc& wsg,
    const WeightDesc& wsu,
    const uint16_t* mixed_h,
    int64_t t_n,
    int64_t* npu_rows_out
) {
    if (npu_rows_out) *npu_rows_out = 0;
    if (!Eligible(t_n) || !impl_->shexp_on || mixed_h == nullptr) return false;
    if (wsg.ne0 != kNpuK || wsu.ne0 != kNpuK || wsg.ne1 != kShexpCols || wsu.ne1 != kShexpCols) {
        return false;
    }
    const std::lock_guard lock(impl_->mutex);
    Impl& m = *impl_;
    if (m.op_inflight.exchange(false)) {
        (void)talus_npu_wait(m.ctx, cs);
    }
    m.shexp_packed = false;
    m.shexp_swiglu_done = false;
    m.shexp_down_inflight = false;
    m.shexp_down_plan.clear();
    m.cached_a_layer = -1;
    m.cached_a_tn = 0;
    m.cached_a_npu_rows = 0;

    const void* sg_src = wsg.native_data ? wsg.native_data : wsg.bf16_data;
    const int sg_type = wsg.native_data ? wsg.native_type : (wsg.is_bf16 ? 30 : -1);
    const void* su_src = wsu.native_data ? wsu.native_data : wsu.bf16_data;
    const int su_type = wsu.native_data ? wsu.native_type : (wsu.is_bf16 ? 30 : -1);

    // Packed gate+up single-call kernel: N=1280 (tile_n=80) on flash_next (2x640), N=1024 (tile_n=128) on q4_lite (2x512).
    if (m.shexp_n1280_on && sg_src && su_src && sg_type >= 0 && sg_type == su_type) {
        m.plan_scratch.clear();
        int64_t npu_rows = 0;
        if (m.PlanGroups(t_n, kNpuK, npu_rows_out != nullptr, &m.plan_scratch, &npu_rows, -1, kShexpPackedN) &&
            m.EnsureCapacity(static_cast<int64_t>(m.plan_scratch.size())) &&
            m.EnsureShexpCapacity(static_cast<int64_t>(m.plan_scratch.size()))) {
            const SliceKey pkey{layer, static_cast<uint8_t>(OpKind::ShexpGate), 0};
            auto it = m.weight_cache.find(pkey);
            int32_t bp = -1;
            if (it != m.weight_cache.end() && it->second.src_ptr == sg_src && it->second.src_type == sg_type) {
                bp = it->second.buf_id;
            } else {
                bp = (it != m.weight_cache.end()) ? it->second.buf_id : -1;
                if (bp < 0) {
                    char err[256] = {};
                    const size_t b_bytes = static_cast<size_t>(kNpuK) * kShexpPackedN / 8 * kBytesPer8;
                    bp = talus_npu_alloc_buffer(m.ctx, b_bytes, err, sizeof(err));
                }
                if (bp >= 0) {
                    if (sg_type != 8 && sg_type != 1 && sg_type != 30 && m.w_scratch_f16 == nullptr) {
                        if (hipMalloc(&m.w_scratch_f16, static_cast<size_t>(kNpuN) * m.max_k * sizeof(uint16_t)) != hipSuccess) {
                            bp = -1;
                        }
                    }
                    if (bp >= 0) {
                        void* dst_dev = talus_npu_staged_ptr(m.ctx, bp);
                        if (talus_npu_encode_weights_ggml_pair_tn(
                                sg_type, sg_src, su_src, kNpuK, kShexpPackedN, kShexpCols, kNpuK, 0, kNpuK,
                                dst_dev, m.w_scratch_f16, kShexpPackedTileN, m.weight_stream) == 0) {
                            (void)hipStreamSynchronize(m.weight_stream);
                            talus_npu_finalize_weights(m.ctx, bp);
                            m.weight_cache[pkey] = CachedWeight{bp, sg_src, sg_type};
                        } else {
                            bp = -1;
                        }
                    }
                }
            }
            if (bp >= 0) {
                void* stage = talus_npu_stage_stream(m.ctx);
                hipEvent_t ready_ev = m.NextReadyEvent();
                if (hipEventRecord(ready_ev, static_cast<hipStream_t>(cs)) != hipSuccess) return false;
                if (hipStreamWaitEvent(static_cast<hipStream_t>(stage), ready_ev, 0) != hipSuccess) return false;

                const size_t x_ld = m.mixed_h_stride > 0 ? m.mixed_h_stride : kNpuK;
                for (size_t g = 0; g < m.plan_scratch.size(); ++g) {
                    const GroupPlan& gp = m.plan_scratch[g];
                    const int32_t a_id = m.a_bufs[g];
                    const uint16_t* x_g = mixed_h + static_cast<size_t>(gp.row_offset) * x_ld;
                    talus_npu_encode_activations_f16(
                        x_g, x_ld, gp.kernel_rows, gp.valid_rows, kNpuK, 0, kNpuK,
                        talus_npu_device_ptr(m.ctx, a_id), stage);
                    const int32_t cid = m.c_shexp_bufs[g];
                    if (talus_npu_submit_kernel(m.ctx, gp.kernel_id, stage, a_id, &bp, &cid, 1) == 0) {
                        if (g > 0) (void)talus_npu_wait(m.ctx, cs);
                        return false;
                    }
                }
                m.op_inflight.store(true);
                m.shexp_packed = true;
                m.active_plan.swap(m.plan_scratch);
                m.active_npu_rows = npu_rows;
                m.active_bucket = BucketForTokens(t_n);
                if (npu_rows_out) *npu_rows_out = npu_rows;
                return true;
            }
        }
    }

    m.plan_scratch.clear();
    int64_t npu_rows = 0;
    if (!m.PlanGroups(t_n, kNpuK, npu_rows_out != nullptr, &m.plan_scratch, &npu_rows)) return false;
    if (!m.EnsureCapacity(static_cast<int64_t>(m.plan_scratch.size()))) return false;

    const int32_t bg = m.EnsureWeightSlice(cs, gemm, layer, OpKind::ShexpGate, 0, 0, kShexpCols, kNpuK, wsg);
    const int32_t bu = m.EnsureWeightSlice(cs, gemm, layer, OpKind::ShexpUp, 0, 0, kShexpCols, kNpuK, wsu);
    if (bg < 0 || bu < 0) return false;

    void* stage = talus_npu_stage_stream(m.ctx);
    hipEvent_t ready_ev = m.NextReadyEvent();
    if (hipEventRecord(ready_ev, static_cast<hipStream_t>(cs)) != hipSuccess) return false;
    if (hipStreamWaitEvent(static_cast<hipStream_t>(stage), ready_ev, 0) != hipSuccess) return false;

    const int32_t b_ids[2] = {bg, bu};
    const size_t x_ld = m.mixed_h_stride > 0 ? m.mixed_h_stride : kNpuK;
    for (size_t g = 0; g < m.plan_scratch.size(); ++g) {
        const GroupPlan& gp = m.plan_scratch[g];
        const int32_t a_id = m.a_bufs[g];
        const uint16_t* x_g = mixed_h + static_cast<size_t>(gp.row_offset) * x_ld;
        talus_npu_encode_activations_f16(
            x_g, x_ld, gp.kernel_rows, gp.valid_rows, kNpuK, 0, kNpuK, talus_npu_device_ptr(m.ctx, a_id), stage);

        const int32_t c_ids[2] = {
            m.c_pool[g * kPoolSlices + 0],
            m.c_pool[g * kPoolSlices + 1],
        };
        if (talus_npu_submit_kernel(m.ctx, gp.kernel_id, stage, a_id, b_ids, c_ids, 2) == 0) {
            if (g > 0) (void)talus_npu_wait(m.ctx, cs);
            return false;
        }
    }

    m.op_inflight.store(true);
    m.active_plan.swap(m.plan_scratch);
    m.active_npu_rows = npu_rows;
    m.active_bucket = BucketForTokens(t_n);
    if (npu_rows_out) *npu_rows_out = npu_rows;
    return true;
}

bool PrefillNpu::FinishMoeShexp(void* cs, uint16_t* sh_h_dev, [[maybe_unused]] int64_t t_n) {
    if (!impl_ || !impl_->ctx || sh_h_dev == nullptr) return false;
    const std::lock_guard lock(impl_->mutex);
    Impl& m = *impl_;
    if (m.shexp_swiglu_done) {
        m.shexp_swiglu_done = false;
        return true;
    }
    m.op_inflight.store(false);
    if (talus_npu_wait(m.ctx, cs) == 0 || talus_npu_healthy(m.ctx) == 0) return false;
    m.UpdateStatsDelta(StatOp::Shexp);

    for (size_t g = 0; g < m.active_plan.size(); ++g) {
        const GroupPlan& gp = m.active_plan[g];
        uint16_t* out_g = sh_h_dev + static_cast<size_t>(gp.row_offset) * kShexpCols;
        if (m.shexp_packed) {
            talus_npu_swiglu_packed_tn(
                talus_npu_device_ptr(m.ctx, m.c_shexp_bufs[g]),
                out_g,
                gp.kernel_rows,
                gp.valid_rows,
                kShexpPackedN,
                kShexpCols,
                kShexpPackedTileN,
                cs
            );
        } else {
            const int32_t cg = m.c_pool[g * kPoolSlices + 0];
            const int32_t cu = m.c_pool[g * kPoolSlices + 1];
            talus_npu_swiglu(
                talus_npu_device_ptr(m.ctx, cg),
                talus_npu_device_ptr(m.ctx, cu),
                out_g,
                gp.kernel_rows,
                gp.valid_rows,
                kNpuN,
                kShexpCols,
                cs
            );
        }
    }
    return true;
}

bool PrefillNpu::AdvanceMoeShexpDown(
    [[maybe_unused]] void* cs,
    int64_t layer,
    const WeightDesc& wsd,
    uint16_t* sh_h_dev,
    [[maybe_unused]] int64_t t_n
) {
    if (!impl_ || !impl_->ctx || !impl_->shexp_down_on || sh_h_dev == nullptr) return false;
    if (wsd.ne0 != kNpuK640 || wsd.ne1 != kNpuN2560) return false;
    const std::lock_guard lock(impl_->mutex);
    Impl& m = *impl_;
    if (m.active_plan.empty() || !m.op_inflight.load(std::memory_order_acquire)) return false;

    const void* sd_src = wsd.native_data ? wsd.native_data : wsd.bf16_data;
    const int sd_type = wsd.native_data ? wsd.native_type : (wsd.is_bf16 ? 30 : -1);
    if (!sd_src || sd_type < 0) return false;

    const int64_t ng = static_cast<int64_t>(m.active_plan.size());
    if (!m.EnsureDownCapacity(ng)) return false;

    m.shexp_down_plan.clear();
    for (size_t g = 0; g < m.active_plan.size(); ++g) {
        const GroupPlan& gp = m.active_plan[g];
        uint32_t km_d = 0;
        const int32_t kid_d = m.FindSmallestGe(kNpuK640, gp.kernel_rows, &km_d, kNpuN2560);
        if (kid_d < 0 || km_d != gp.kernel_rows) {
            m.shexp_down_plan.clear();
            return false;
        }
        m.shexp_down_plan.push_back(GroupPlan{gp.row_offset, gp.valid_rows, km_d, kid_d});
    }

    const SliceKey dkey{layer, static_cast<uint8_t>(OpKind::ShexpUp), 1};
    auto it = m.weight_cache.find(dkey);
    int32_t bd = -1;
    if (it != m.weight_cache.end() && it->second.src_ptr == sd_src && it->second.src_type == sd_type) {
        bd = it->second.buf_id;
    } else {
        bd = (it != m.weight_cache.end()) ? it->second.buf_id : -1;
        if (bd < 0) {
            char err[256] = {};
            const size_t b_bytes = static_cast<size_t>(kNpuK640) * kNpuN2560 / 8 * kBytesPer8;
            bd = talus_npu_alloc_buffer(m.ctx, b_bytes, err, sizeof(err));
        }
        if (bd < 0) return false;
        if (sd_type != 8 && sd_type != 1 && sd_type != 30 && m.w_scratch_f16 == nullptr) {
            if (hipMalloc(&m.w_scratch_f16, static_cast<size_t>(kNpuN) * m.max_k * sizeof(uint16_t)) != hipSuccess) {
                return false;
            }
        }
        if (talus_npu_encode_weights_ggml_tn(
                sd_type, sd_src, kNpuK640, 0, kNpuN2560, kNpuN2560, kNpuK640, 0, kNpuK640,
                talus_npu_staged_ptr(m.ctx, bd), m.w_scratch_f16, 80u, m.weight_stream) != 0) {
            return false;
        }
        (void)hipStreamSynchronize(m.weight_stream);
        talus_npu_finalize_weights(m.ctx, bd);
        m.weight_cache[dkey] = CachedWeight{bd, sd_src, sd_type};
    }

    void* stage = talus_npu_stage_stream(m.ctx);
    m.op_inflight.store(false);
    if (talus_npu_wait(m.ctx, stage) == 0 || talus_npu_healthy(m.ctx) == 0) return false;
    m.UpdateStatsDelta(StatOp::Shexp);

    for (size_t g = 0; g < m.active_plan.size(); ++g) {
        const GroupPlan& gp = m.active_plan[g];
        uint16_t* out_g = sh_h_dev + static_cast<size_t>(gp.row_offset) * kShexpCols;
        if (m.shexp_packed) {
            talus_npu_swiglu_packed_tn(
                talus_npu_device_ptr(m.ctx, m.c_shexp_bufs[g]),
                out_g, gp.kernel_rows, gp.valid_rows, kShexpPackedN, kShexpCols, kShexpPackedTileN, stage);
        } else {
            talus_npu_swiglu(
                talus_npu_device_ptr(m.ctx, m.c_pool[g * kPoolSlices + 0]),
                talus_npu_device_ptr(m.ctx, m.c_pool[g * kPoolSlices + 1]),
                out_g, gp.kernel_rows, gp.valid_rows, kNpuN, kShexpCols, stage);
        }
        const GroupPlan& dgp = m.shexp_down_plan[g];
        const int32_t aid = m.a_down_bufs[g];
        const int32_t cid = m.c_down_bufs[g];
        talus_npu_encode_activations_f16(
            out_g, kShexpCols, dgp.kernel_rows, dgp.valid_rows, kNpuK640, 0, kNpuK640,
            talus_npu_device_ptr(m.ctx, aid), stage);
        if (talus_npu_submit_kernel(m.ctx, dgp.kernel_id, stage, aid, &bd, &cid, 1) == 0) {
            m.shexp_swiglu_done = true;
            return false;
        }
    }
    m.shexp_swiglu_done = true;
    m.shexp_down_inflight = true;
    m.op_inflight.store(true);
    return true;
}

bool PrefillNpu::FinishMoeShexpDown(void* cs, float* shared_dev, [[maybe_unused]] int64_t t_n) {
    if (!impl_ || !impl_->ctx || shared_dev == nullptr) return false;
    const std::lock_guard lock(impl_->mutex);
    Impl& m = *impl_;
    if (!m.shexp_down_inflight) return false;
    m.shexp_down_inflight = false;
    m.op_inflight.store(false);
    if (talus_npu_wait(m.ctx, cs) == 0 || talus_npu_healthy(m.ctx) == 0) return false;
    for (size_t g = 0; g < m.shexp_down_plan.size(); ++g) {
        const GroupPlan& gp = m.shexp_down_plan[g];
        float* dst_g = shared_dev + static_cast<size_t>(gp.row_offset) * kNpuN2560;
        talus_npu_decode_output_tn(
            talus_npu_device_ptr(m.ctx, m.c_down_bufs[g]),
            dst_g, gp.kernel_rows, gp.valid_rows, kNpuN2560, kNpuN2560, 0, 0, kNpuN2560, 80u, cs);
    }
    m.shexp_down_plan.clear();
    return true;
}

bool PrefillNpu::HotMoeAvailable() const noexcept {
    return Available() && impl_->hot_moe_on;
}

int32_t PrefillNpu::HotMoeMinRows() const noexcept {
    return impl_ ? impl_->hot_min_rows : 192;
}

int32_t PrefillNpu::HotMoeMaxExperts() const noexcept {
    return impl_ ? impl_->hot_max_experts : 12;
}

bool PrefillNpu::RunHotMoe(
    void* cs,
    [[maybe_unused]] int64_t layer,
    int32_t gu_type,
    int32_t d_type,
    uint64_t up_off,
    uint64_t down_off,
    int64_t n_ff,
    int64_t n_embd,
    const uint16_t* mixed_h,
    const int32_t* src_dev,
    float* dm_dev,
    int32_t n_hot,
    [[maybe_unused]] const int32_t* hot_experts,
    const uint8_t* const* hot_blobs,
    const int32_t* hot_offs,
    const int32_t* hot_cnts
) {
    if (!HotMoeAvailable() || n_hot <= 0 || n_ff != kShexpCols || n_embd != kNpuK) return false;
    if (!mixed_h || !src_dev || !dm_dev || !hot_blobs || !hot_offs || !hot_cnts) return false;

    const std::lock_guard lock(impl_->mutex);
    Impl& m = *impl_;
    uint32_t max_km = 0;
    for (int32_t i = 0; i < n_hot; ++i) {
        if (hot_cnts[i] <= 0 || static_cast<uint32_t>(hot_cnts[i]) > kNpuMaxTokens) return false;
        const uint32_t cnt = static_cast<uint32_t>(hot_cnts[i]);
        uint32_t km_g = 0, km_d = 0;
        if (m.FindSmallestGe(kNpuK, cnt, &km_g, kNpuN1280) < 0 ||
            m.FindSmallestGe(kNpuK640, cnt, &km_d, kNpuN2560) < 0) {
            return false;
        }
        max_km = std::max(max_km, std::max(km_g, km_d));
    }
    if (!m.EnsureHotCapacity(max_km)) return false;

    void* stage = talus_npu_stage_stream(m.ctx);

    for (int32_t base = 0; base < n_hot; base += static_cast<int32_t>(kHotBatch)) {
        const int32_t batch_n = std::min<int32_t>(static_cast<int32_t>(kHotBatch), n_hot - base);
        const uint64_t protect_seq = m.lru_seq;
        int32_t kid_gu[kHotBatch]{};
        uint32_t km_gu[kHotBatch]{};
        int32_t kid_d[kHotBatch]{};
        uint32_t km_d[kHotBatch]{};
        int32_t bg_list[kHotBatch]{};
        int32_t bd_list[kHotBatch]{};

        // Resolve kernels & LRU weight BOs for the whole micro-batch before submitting any work.
        for (int32_t j = 0; j < batch_n; ++j) {
            const int32_t idx = base + j;
            const uint32_t cnt = static_cast<uint32_t>(hot_cnts[idx]);
            kid_gu[j] = m.FindSmallestGe(kNpuK, cnt, &km_gu[j], kNpuN1280);
            kid_d[j] = m.FindSmallestGe(kNpuK640, cnt, &km_d[j], kNpuN2560);
            if (kid_gu[j] < 0 || kid_d[j] < 0) return false;

            const uint8_t* blob = hot_blobs[idx];
            bg_list[j] = m.EnsureLruWeightPair(
                blob, blob + up_off, gu_type, kShexpCols, kNpuK, kNpuN1280, 80u, protect_seq);
            bd_list[j] = m.EnsureLruWeightSlice(
                blob + down_off, d_type, 0, kNpuN2560, kNpuK640, kNpuK640, kNpuN2560, 80u, protect_seq);
            if (bg_list[j] < 0 || bd_list[j] < 0) return false;
        }

        // 1. Submit micro-batch of hot experts gate+up (GEMM_M_2560_1280) on stage_stream -> NPU
        for (int32_t j = 0; j < batch_n; ++j) {
            const int32_t idx = base + j;
            const uint32_t cnt = static_cast<uint32_t>(hot_cnts[idx]);
            const int32_t aid = m.hot_a_gu[static_cast<size_t>(j)];
            const int32_t cid = m.hot_c_gu[static_cast<size_t>(j)];
            talus_npu_encode_activations_f16_indexed(
                mixed_h, kNpuK, src_dev + hot_offs[idx], km_gu[j], cnt, kNpuK, 0, kNpuK,
                talus_npu_device_ptr(m.ctx, aid), stage);
            if (talus_npu_submit_kernel(m.ctx, kid_gu[j], stage, aid, &bg_list[j], &cid, 1) == 0) {
                if (j > 0) (void)talus_npu_wait(m.ctx, stage);
                return false;
            }
        }

        // 2. Wait for micro-batch gate+up on stage_stream (without disturbing cs!), SwiGLU, submit down.
        if (talus_npu_wait(m.ctx, stage) == 0 || talus_npu_healthy(m.ctx) == 0) return false;
        for (int32_t j = 0; j < batch_n; ++j) {
            const int32_t idx = base + j;
            const uint32_t cnt = static_cast<uint32_t>(hot_cnts[idx]);
            uint16_t* hf16 = m.hot_h_f16[static_cast<size_t>(j)];
            talus_npu_swiglu_packed_tn(
                talus_npu_device_ptr(m.ctx, m.hot_c_gu[static_cast<size_t>(j)]),
                hf16, km_gu[j], cnt, kNpuN1280, kShexpCols, 80u, stage);
            const int32_t aid_d = m.hot_a_d[static_cast<size_t>(j)];
            const int32_t cid_d = m.hot_c_d[static_cast<size_t>(j)];
            talus_npu_encode_activations_f16(
                hf16, kShexpCols, km_d[j], cnt, kNpuK640, 0, kNpuK640,
                talus_npu_device_ptr(m.ctx, aid_d), stage);
            if (talus_npu_submit_kernel(m.ctx, kid_d[j], stage, aid_d, &bd_list[j], &cid_d, 1) == 0) {
                if (j > 0) (void)talus_npu_wait(m.ctx, stage);
                return false;
            }
        }

        // 3. Wait for micro-batch down on stage_stream and decode directly to disjoint dm_dev rows.
        if (talus_npu_wait(m.ctx, stage) == 0 || talus_npu_healthy(m.ctx) == 0) return false;
        for (int32_t j = 0; j < batch_n; ++j) {
            const int32_t idx = base + j;
            const uint32_t cnt = static_cast<uint32_t>(hot_cnts[idx]);
            float* dst = dm_dev + static_cast<size_t>(hot_offs[idx]) * kNpuN2560;
            talus_npu_decode_output_tn(
                talus_npu_device_ptr(m.ctx, m.hot_c_d[static_cast<size_t>(j)]),
                dst, km_d[j], cnt, kNpuN2560, kNpuN2560, 0, 0, kNpuN2560, 80u, stage);
        }
    }

    hipEvent_t done_ev = m.NextReadyEvent();
    if (hipEventRecord(done_ev, static_cast<hipStream_t>(stage)) != hipSuccess) return false;
    if (hipStreamWaitEvent(static_cast<hipStream_t>(cs), done_ev, 0) != hipSuccess) return false;
    return true;
}

bool PrefillNpu::VitGemm(
    void* stream,
    const void* w_dev,
    bool is_bf16,
    int out_rows,
    int in_cols,
    const void* a_dev,
    int m_rows,
    float* y_f32
) {
    if (!Available() || !impl_->vit_npu_on || !w_dev || !a_dev || !y_f32) return false;
    if (m_rows < 192 || out_rows <= 0) return false;
    uint32_t k_pad = 0;
    if (in_cols == static_cast<int>(kNpuK1152)) {
        k_pad = kNpuK1152;
    } else if (in_cols == static_cast<int>(kVitFfnCols) || in_cols == static_cast<int>(kNpuK4352)) {
        k_pad = kNpuK4352;
    } else {
        return false;
    }

    std::unique_lock<std::mutex> lock(impl_->mutex, std::try_to_lock);
    if (!lock.owns_lock()) return false;
    Impl& m = *impl_;
    // Never preempt active LLM prefill or small-batch NPU ops.
    if (m.op_inflight.load(std::memory_order_acquire) ||
        m.small_inflight.load(std::memory_order_acquire)) {
        return false;
    }
    if (!m.EnsureVitCtx() || m.KernelsForKN(k_pad, kNpuN).empty()) return false;

    const uint32_t n_slices = (static_cast<uint32_t>(out_rows) + kNpuN - 1u) / kNpuN;
    if (n_slices == 0 || n_slices > kPoolSlices) return false;

    const int src_type = is_bf16 ? 30 : 1;
    const uint64_t protect_seq = m.lru_seq;
    int32_t b_ids[kPoolSlices] = {};
    uint32_t vcols[kPoolSlices] = {};
    for (uint32_t s = 0; s < n_slices; ++s) {
        const uint32_t row0 = s * kNpuN;
        const uint32_t vc = std::min<uint32_t>(kNpuN, static_cast<uint32_t>(out_rows) - row0);
        const int32_t bid = m.EnsureLruWeightSlice(
            w_dev, src_type, row0, vc, k_pad, static_cast<uint32_t>(in_cols), kNpuN, 128u, protect_seq, true);
        if (bid < 0) return false;
        b_ids[s] = bid;
        vcols[s] = vc;
    }

    // Process m_rows in <= 4096-row chunks (ViT kRows is 2048, so usually 1 chunk).
    int row_off = 0;
    while (row_off < m_rows) {
        const int rem = m_rows - row_off;
        m.plan_scratch.clear();
        int64_t chunk_rows = 0;
        if (!m.PlanGroups(rem, k_pad, false, &m.plan_scratch, &chunk_rows, 192, kNpuN) ||
            chunk_rows <= 0 ||
            !m.EnsureVitCapacity(static_cast<int64_t>(m.plan_scratch.size()))) {
            return false;
        }
        void* stage = talus_npu_stage_stream(m.vit_ctx);
        hipEvent_t ready_ev = m.NextReadyEvent();
        if (hipEventRecord(ready_ev, static_cast<hipStream_t>(stream)) != hipSuccess) return false;
        if (hipStreamWaitEvent(static_cast<hipStream_t>(stage), ready_ev, 0) != hipSuccess) return false;

        for (size_t g = 0; g < m.plan_scratch.size(); ++g) {
            const GroupPlan& gp = m.plan_scratch[g];
            const int32_t a_id = m.vit_a_bufs[g];
            const uint16_t* x_g = static_cast<const uint16_t*>(a_dev) +
                                  static_cast<size_t>(row_off + gp.row_offset) * static_cast<size_t>(in_cols);
            if (is_bf16) {
                talus_npu_encode_activations_bf16(
                    x_g, static_cast<size_t>(in_cols), gp.kernel_rows, gp.valid_rows,
                    k_pad, 0, static_cast<uint32_t>(in_cols), talus_npu_device_ptr(m.vit_ctx, a_id), stage);
            } else {
                talus_npu_encode_activations_f16(
                    x_g, static_cast<size_t>(in_cols), gp.kernel_rows, gp.valid_rows,
                    k_pad, 0, static_cast<uint32_t>(in_cols), talus_npu_device_ptr(m.vit_ctx, a_id), stage);
            }
            int32_t c_ids[kPoolSlices] = {};
            for (uint32_t s = 0; s < n_slices; ++s) {
                c_ids[s] = m.vit_c_pool[g * kPoolSlices + s];
            }
            if (talus_npu_submit_kernel(m.vit_ctx, gp.kernel_id, stage, a_id, b_ids, c_ids,
                                        static_cast<int32_t>(n_slices)) == 0) {
                if (g > 0) (void)talus_npu_wait(m.vit_ctx, stream);
                return false;
            }
        }
        if (talus_npu_wait(m.vit_ctx, stream) == 0 || talus_npu_healthy(m.vit_ctx) == 0) return false;
        for (size_t g = 0; g < m.plan_scratch.size(); ++g) {
            const GroupPlan& gp = m.plan_scratch[g];
            float* dst_g = y_f32 + static_cast<size_t>(row_off + gp.row_offset) * static_cast<size_t>(out_rows);
            for (uint32_t s = 0; s < n_slices; ++s) {
                const int32_t c_id = m.vit_c_pool[g * kPoolSlices + s];
                const uint32_t col0 = s * kNpuN;
                talus_npu_decode_output(
                    talus_npu_device_ptr(m.vit_ctx, c_id), dst_g, gp.kernel_rows, gp.valid_rows,
                    kNpuN, static_cast<size_t>(out_rows), col0, 0, vcols[s], stream);
            }
        }
        row_off += static_cast<int>(chunk_rows);
    }
    return true;
}

bool PrefillNpu::StartSmallProj(
    void* cs,
    const WeightDesc& w,
    uint32_t row0_start,
    uint32_t n_slices,
    const float* x_f32,
    const uint16_t* x_f16,
    int64_t t_n,
    bool reuse_act
) {
    if (!Available() || t_n <= 0 || t_n > 512 || n_slices == 0 || n_slices > kPoolSlices) return false;
    if (row0_start >= static_cast<uint32_t>(w.ne1)) return false;
    const void* src_ptr = w.native_data ? w.native_data : w.bf16_data;
    const int src_type = w.native_data ? w.native_type : (w.is_bf16 ? 30 : -1);
    if (!src_ptr || src_type < 0 || w.ne0 <= 0) return false;
    const uint32_t k_dim = static_cast<uint32_t>(w.ne0);
    const void* act_ptr = x_f16 ? static_cast<const void*>(x_f16) : static_cast<const void*>(x_f32);
    if (act_ptr == nullptr) return false;

    const std::lock_guard lock(impl_->mutex);
    Impl& m = *impl_;
    if (m.KernelsForK(k_dim).empty()) return false;
    // Never preempt or overwrite an active prefill NPU op (e.g. OverlapWorker during layer_yield);
    // falling back to GPU keeps the prefill projection and its buffers/plan intact.
    if (m.op_inflight.load(std::memory_order_acquire)) return false;

    m.small_plan_scratch.clear();
    int64_t npu_rows = 0;
    if (!m.PlanGroups(t_n, k_dim, false, &m.small_plan_scratch, &npu_rows, 1) || m.small_plan_scratch.size() != 1) {
        return false;
    }
    const GroupPlan gp = m.small_plan_scratch[0];
    if (gp.kernel_rows > kSmallMaxTokens || !m.EnsureSmallCapacity()) return false;

    if (m.small_inflight.exchange(false)) {
        (void)talus_npu_wait(m.ctx, cs);
    }
    m.small_plan_valid = false;

    int32_t b_ids[kPoolSlices] = {};
    uint32_t vcols[kPoolSlices] = {};
    uint32_t actual_slices = 0;
    for (uint32_t s = 0; s < n_slices; ++s) {
        const uint32_t row0 = row0_start + s * kNpuN;
        if (row0 >= static_cast<uint32_t>(w.ne1)) break;
        const uint32_t valid_cols = std::min<uint32_t>(kNpuN, static_cast<uint32_t>(w.ne1) - row0);
        const SmallWeightKey skey{src_ptr, src_type, row0, valid_cols, k_dim};
        int32_t bid = -1;
        auto it = m.small_weight_cache.find(skey);
        if (it != m.small_weight_cache.end()) {
            bid = it->second;
        } else {
            char err[256] = {};
            const size_t b_bytes = static_cast<size_t>(k_dim) * kNpuN / 8 * kBytesPer8;
            bid = talus_npu_alloc_buffer(m.ctx, b_bytes, err, sizeof(err));
            if (bid < 0) return false;
            void* dst_dev = talus_npu_staged_ptr(m.ctx, bid);
            void* stream_use = m.weight_stream;
            if (src_type == 8 && w.native_data != nullptr) {
                talus_npu_encode_weights_q8(
                    w.native_data, k_dim, row0, kNpuN, valid_cols, k_dim, 0, k_dim, dst_dev, stream_use);
            } else if (src_type == 1) {
                talus_npu_encode_weights_f16(
                    static_cast<const uint16_t*>(src_ptr), k_dim, row0, kNpuN, valid_cols,
                    k_dim, 0, k_dim, dst_dev, stream_use);
            } else if (src_type == 30) {
                talus_npu_encode_weights_bf16(
                    static_cast<const uint16_t*>(src_ptr), k_dim, row0, kNpuN, valid_cols,
                    k_dim, 0, k_dim, dst_dev, stream_use);
            } else {
                if (m.w_scratch_f16 == nullptr) {
                    if (hipMalloc(&m.w_scratch_f16, static_cast<size_t>(kNpuN) * m.max_k * sizeof(uint16_t)) != hipSuccess) {
                        return false;
                    }
                }
                strata::kernels::dequant_f16(src_type, src_ptr, row0, valid_cols, k_dim, m.w_scratch_f16, stream_use);
                talus_npu_encode_weights_f16(
                    m.w_scratch_f16, k_dim, 0, kNpuN, valid_cols, k_dim, 0, k_dim, dst_dev, stream_use);
            }
            if (hipStreamSynchronize(static_cast<hipStream_t>(stream_use)) != hipSuccess) return false;
            talus_npu_finalize_weights(m.ctx, bid);
            m.small_weight_cache[skey] = bid;
        }
        b_ids[actual_slices] = bid;
        vcols[actual_slices] = valid_cols;
        ++actual_slices;
    }
    if (actual_slices == 0) return false;

    const int32_t a_id = m.small_a_buf;
    const bool reuse_a = reuse_act && m.cached_small_x == act_ptr && m.cached_small_tn == t_n && m.cached_small_k == k_dim;
    void* stage = talus_npu_stage_stream(m.ctx);
    if (!reuse_a) {
        hipEvent_t ready_ev = m.NextReadyEvent();
        if (hipEventRecord(ready_ev, static_cast<hipStream_t>(cs)) != hipSuccess) return false;
        if (hipStreamWaitEvent(static_cast<hipStream_t>(stage), ready_ev, 0) != hipSuccess) return false;
        if (x_f16 != nullptr) {
            talus_npu_encode_activations_f16(
                x_f16, k_dim, gp.kernel_rows, gp.valid_rows, k_dim, 0, k_dim,
                talus_npu_device_ptr(m.ctx, a_id), stage);
        } else {
            const size_t need = static_cast<size_t>(t_n) * k_dim;
            if (m.small_x_u16_elems < need || m.small_x_u16 == nullptr) {
                if (m.small_x_u16) {
                    (void)hipStreamSynchronize(static_cast<hipStream_t>(stage));
                    (void)hipFree(m.small_x_u16);
                    m.small_x_u16 = nullptr;
                    m.small_x_u16_elems = 0;
                }
                if (hipMalloc(&m.small_x_u16, need * sizeof(uint16_t)) != hipSuccess) return false;
                m.small_x_u16_elems = need;
            }
            talus_npu_f32_to_bf16(x_f32, m.small_x_u16, static_cast<int64_t>(need), stage);
            talus_npu_encode_activations_bf16(
                m.small_x_u16, k_dim, gp.kernel_rows, gp.valid_rows, k_dim, 0, k_dim,
                talus_npu_device_ptr(m.ctx, a_id), stage);
        }
        m.cached_small_x = act_ptr;
        m.cached_small_tn = t_n;
        m.cached_small_k = k_dim;
    }

    int32_t c_ids[kPoolSlices] = {};
    for (uint32_t s = 0; s < actual_slices; ++s) {
        c_ids[s] = m.small_c_pool[s];
    }
    if (talus_npu_submit_kernel(m.ctx, gp.kernel_id, reuse_a ? nullptr : stage, a_id, b_ids, c_ids,
                                static_cast<int32_t>(actual_slices)) == 0) {
        m.cached_small_x = nullptr;
        return false;
    }

    m.small_inflight.store(true, std::memory_order_release);
    m.small_active_plan = gp;
    m.small_plan_valid = true;
    m.active_small_row0 = row0_start;
    m.active_small_slices = actual_slices;
    for (uint32_t s = 0; s < actual_slices; ++s) {
        m.active_small_valid_cols[s] = vcols[s];
    }
    return true;
}

bool PrefillNpu::FinishSmallProj(void* cs, float* y_dev, uint32_t out_cols) {
    if (!impl_ || !impl_->ctx || y_dev == nullptr) return false;
    const std::lock_guard lock(impl_->mutex);
    Impl& m = *impl_;
    m.small_inflight.store(false, std::memory_order_release);
    if (!m.small_plan_valid) return false;
    const GroupPlan gp = m.small_active_plan;
    m.small_plan_valid = false;
    if (talus_npu_wait(m.ctx, cs) == 0 || talus_npu_healthy(m.ctx) == 0) return false;
    for (uint32_t s = 0; s < m.active_small_slices; ++s) {
        const int32_t c_id = m.small_c_pool[s];
        const uint32_t col0 = m.active_small_row0 + s * kNpuN;
        const uint32_t vc = m.active_small_valid_cols[s];
        talus_npu_decode_output(
            talus_npu_device_ptr(m.ctx, c_id), y_dev, gp.kernel_rows, gp.valid_rows, kNpuN,
            out_cols, col0, 0, vc, cs);
    }
    return true;
}

void PrefillNpu::EndChunk() {
    if (!impl_) return;
    const std::lock_guard lock(impl_->mutex);
    Impl& m = *impl_;
    m.cached_a_layer = -1;
    m.cached_a_tn = 0;
    m.cached_a_npu_rows = 0;
    m.cached_small_x = nullptr;
    m.cached_small_tn = 0;
    m.cached_small_k = 0;
    m.shexp_packed = false;
    m.shexp_swiglu_done = false;
    m.shexp_down_inflight = false;
    m.shexp_down_plan.clear();
    if (m.op_inflight.exchange(false) && m.ctx != nullptr) {
        (void)talus_npu_wait(m.ctx, nullptr);
    }
    if (m.ctx != nullptr && talus_npu_healthy(m.ctx) == 0 &&
        !m.small_inflight.load(std::memory_order_acquire)) {
        (void)talus_npu_try_recover(m.ctx);
    }
    if (!m.auto_tune) return;

    Impl::TuneBucket& b = m.buckets[static_cast<size_t>(m.active_bucket)];
    if (m.qkv_slices_cfg < 0 && b.qkv_samples >= 4) {
        const double avg_wait = b.qkv_wait_us / b.qkv_samples;
        if (avg_wait > 150.0 && b.qkv_slices > 0) {
            b.qkv_slices -= 1;
        } else if (avg_wait < 15.0 && b.qkv_slices < kQkvAutoMax) {
            b.qkv_slices += 1;
        }
        b.qkv_wait_us = 0.0;
        b.qkv_samples = 0;
    }
    if (m.z_slices_cfg < 0 && b.z_samples >= 4) {
        const double avg_wait = b.z_wait_us / b.z_samples;
        if (avg_wait > 150.0 && b.z_slices > 0) {
            b.z_slices -= 1;
        } else if (avg_wait < 15.0 && b.z_slices < kZAutoMax) {
            b.z_slices += 1;
        }
        b.z_wait_us = 0.0;
        b.z_samples = 0;
    }
    if (m.q_slices_cfg < 0 && b.q_samples >= 2) {
        const double avg_wait = b.q_wait_us / b.q_samples;
        if (avg_wait > 150.0 && b.q_slices > 0) {
            b.q_slices -= 1;
        } else if (avg_wait < 15.0 && b.q_slices < kQAutoMax) {
            b.q_slices += 1;
        }
        b.q_wait_us = 0.0;
        b.q_samples = 0;
    }
    if (m.has_k6144 && m.out_slices_cfg < 0 && b.out_samples >= 4) {
        const double avg_wait = b.out_wait_us / b.out_samples;
        if (avg_wait > 150.0 && b.out_slices > 0) {
            b.out_slices -= 1;
        } else if (avg_wait < 15.0 && b.out_slices < kOutSlicesMax) {
            b.out_slices += 1;
        }
        b.out_wait_us = 0.0;
        b.out_samples = 0;
    }
}

namespace {

bool small_npu_enabled_in_env() {
    return PrefillNpu::EnabledInEnv();
}

bool small_npu_has_kernel(uint32_t m, uint32_t k_dim) {
    if (!PrefillNpu::EnabledInEnv()) return false;
    PrefillNpu* npu = PrefillNpu::GetOrCreate(nullptr);
    return npu != nullptr && npu->HasSmallKernel(m, k_dim);
}

bool small_npu_start_proj(
    void* cs,
    const void* native_data,
    int native_type,
    const void* bf16_data,
    bool is_bf16,
    int64_t ne0,
    int64_t ne1,
    uint32_t row0_start,
    uint32_t n_slices,
    const float* x_f32,
    const uint16_t* x_f16,
    int64_t t_n,
    bool reuse_act
) {
    PrefillNpu* npu = PrefillNpu::GetOrCreate(nullptr);
    if (npu == nullptr) return false;
    WeightDesc w{};
    w.native_data = native_data;
    w.native_type = native_type;
    w.bf16_data = bf16_data;
    w.is_bf16 = is_bf16;
    w.ne0 = ne0;
    w.ne1 = ne1;
    return npu->StartSmallProj(cs, w, row0_start, n_slices, x_f32, x_f16, t_n, reuse_act);
}

bool small_npu_finish_proj(void* cs, float* y_dev, uint32_t out_cols) {
    PrefillNpu* npu = PrefillNpu::GetOrCreate(nullptr);
    return npu != nullptr && npu->FinishSmallProj(cs, y_dev, out_cols);
}

struct SmallNpuRegistrar {
    SmallNpuRegistrar() {
        strata::core::g_small_npu_ops.enabled_in_env = &small_npu_enabled_in_env;
        strata::core::g_small_npu_ops.has_small_kernel = &small_npu_has_kernel;
        strata::core::g_small_npu_ops.start_small_proj = &small_npu_start_proj;
        strata::core::g_small_npu_ops.finish_small_proj = &small_npu_finish_proj;

        strata_vit::g_vit_npu_ops.available = []() -> bool {
            if (!PrefillNpu::EnabledInEnv()) return false;
            const char* nv = std::getenv("TALUS_NPU_VISION");
            if (!nv || !nv[0] || nv[0] == '0') return false;
            PrefillNpu* npu = PrefillNpu::GetOrCreate(nullptr);
            return npu != nullptr && npu->HasVit();
        };
        strata_vit::g_vit_npu_ops.gemm = [](void* stream, const void* w_dev, bool is_bf16,
                                            int out_rows, int in_cols, const void* a_dev,
                                            int m_rows, float* y_f32) -> bool {
            PrefillNpu* npu = PrefillNpu::GetOrCreate(nullptr);
            return npu != nullptr && npu->VitGemm(stream, w_dev, is_bf16, out_rows, in_cols, a_dev, m_rows, y_f32);
        };
    }
};

const SmallNpuRegistrar g_small_npu_registrar;

}  // namespace

}  // namespace talus::npu

namespace strata::core {
SmallNpuOps g_small_npu_ops{};
}  // namespace strata::core
