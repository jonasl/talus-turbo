#include "npu_gemm.hpp"

#include <dlfcn.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <dirent.h>
#include <exception>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace talus::npu {
namespace {

constexpr unsigned kOpcode = 3;
constexpr std::size_t kBytesPer8 = 9;
constexpr std::int64_t kHeartbeatQuietMs = 2000;
constexpr std::int64_t kHeartbeatMaxIdleMs = 5000;
constexpr std::size_t kMaxInFlight = 4;
constexpr unsigned kCopyHelpers = 3;
constexpr std::size_t kParallelCopyMin = std::size_t{1} << 20;
constexpr std::size_t kEventPoolSize = 256;
constexpr std::size_t kRunPoolSize = 16;

// XRT BO flag constants matching libxrt_driver_xdna.so.2 (XRT 2.25)
constexpr std::uint32_t kXrtBoCacheable = 1u << 24;
constexpr std::uint32_t kXrtBoShareUserptr = 1u << 25;  // AMDXDNA_BO_SHARE (driver shmem with bo_ctor_sz, userptr with bo_ctor_ptr)
constexpr int kXclBoSyncToDevice = 0;
constexpr int kXclBoSyncFromDevice = 1;
constexpr int kErtCmdStateCompleted = 4;
constexpr int kErtCmdStateError = 5;
constexpr int kErtCmdStateAbort = 6;
constexpr int kErtCmdStateTimeout = 8;
constexpr int kErtCmdStateNoResponse = 9;

const char* ErtStateName(int state) noexcept {
    switch (state) {
        case kErtCmdStateCompleted: return "completed";
        case kErtCmdStateError: return "error";
        case kErtCmdStateAbort: return "abort";
        case kErtCmdStateTimeout: return "timeout";
        case kErtCmdStateNoResponse: return "no_response";
        default: return "unknown";
    }
}

std::int64_t NowMs() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

void Trace(const char* what, long a = 0, long b = 0) {
    static const int fd = [] {
        const char* path = std::getenv("TALUS_NPU_TRACE");
        return path != nullptr && path[0] != '\0'
                   ? open(path, O_WRONLY | O_CREAT | O_APPEND | O_DSYNC, 0644)
                   : -1;
    }();
    if (fd < 0) return;
    char line[160];
    const int n = std::snprintf(line, sizeof line, "%lld %s %ld %ld\n",
                                static_cast<long long>(NowMs()), what, a, b);
    if (n > 0) (void)!write(fd, line, static_cast<std::size_t>(n));
}

// ABI-compatible pimpl wrappers for libxrt_coreutil.so.2 (zero build-time XRT header dependency)
namespace xrt_abi {
struct Pimpl {
    void* ptr{nullptr};
    void* ctrl{nullptr};
};
struct Uuid {
    std::uint8_t bytes[16]{};
    Uuid() = default;
    Uuid(const Uuid& o) { std::memcpy(bytes, o.bytes, 16); }
    Uuid& operator=(const Uuid& o) {
        std::memcpy(bytes, o.bytes, 16);
        return *this;
    }
    ~Uuid() {}
};

struct Api {
    void* lib{nullptr};
    void (*dev_ctor)(Pimpl*, unsigned int){};
    void (*dev_dtor)(Pimpl*){};
    Uuid (*dev_reg_xclbin)(Pimpl*, const void*){};
    void (*xcl_ctor_str)(void*, const std::string&){};
    void (*hwctx_ctor)(Pimpl*, const Pimpl*, const Uuid*, int){};
    void (*hwctx_dtor)(Pimpl*){};
    void (*kern_ctor)(Pimpl*, const Pimpl*, const std::string&){};
    void (*kern_dtor)(Pimpl*){};
    int (*kern_gid)(const Pimpl*, int){};
    void (*bo_ctor_sz)(Pimpl*, const Pimpl*, std::size_t, std::uint32_t, std::uint32_t){};
    void (*bo_ctor_ptr)(Pimpl*, const Pimpl*, void*, std::size_t, std::uint32_t, std::uint32_t){};
    void (*bo_dtor)(Pimpl*){};
    void* (*bo_map)(Pimpl*){};
    void (*bo_sync)(Pimpl*, int, std::size_t, std::size_t){};
    void (*run_ctor)(Pimpl*, const Pimpl*){};
    void (*run_dtor)(Pimpl*){};
    void (*run_set_bo)(Pimpl*, int, const Pimpl*){};
    void (*run_set_scalar)(Pimpl*, int, const void*, std::size_t){};
    void (*run_start)(Pimpl*){};
    int (*run_wait)(const Pimpl*, const std::chrono::milliseconds&){};
    void (*run_abort)(Pimpl*){};

    bool load(std::string* err) {
        lib = dlopen("libxrt_coreutil.so.2", RTLD_NOW | RTLD_GLOBAL);
        if (!lib) {
            lib = dlopen("/usr/lib/x86_64-linux-gnu/libxrt_coreutil.so.2", RTLD_NOW | RTLD_GLOBAL);
        }
        if (!lib) {
            if (err) *err = std::string("dlopen libxrt_coreutil.so.2 failed: ") + (dlerror() ? dlerror() : "unknown");
            return false;
        }
        auto sym = [&](const char* name, auto& fn) {
            fn = reinterpret_cast<std::decay_t<decltype(fn)>>(dlsym(lib, name));
            if (!fn && err) *err = std::string("missing XRT symbol: ") + name;
            return fn != nullptr;
        };
        return sym("_ZN3xrt6deviceC1Ej", dev_ctor)
            && sym("_ZN3xrt6deviceD1Ev", dev_dtor)
            && sym("_ZN3xrt6device15register_xclbinERKNS_6xclbinE", dev_reg_xclbin)
            && sym("_ZN3xrt6xclbinC1ERKNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEE", xcl_ctor_str)
            && sym("_ZN3xrt10hw_contextC1ERKNS_6deviceERKNS_4uuidENS0_11access_modeE", hwctx_ctor)
            && sym("_ZN3xrt10hw_contextD1Ev", hwctx_dtor)
            && sym("_ZN3xrt6kernelC1ERKNS_10hw_contextERKNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEE", kern_ctor)
            && sym("_ZN3xrt6kernelD1Ev", kern_dtor)
            && sym("_ZNK3xrt6kernel8group_idEi", kern_gid)
            && sym("_ZN3xrt2boC1ERKNS_6deviceEmNS0_5flagsEj", bo_ctor_sz)
            && sym("_ZN3xrt2boC1ERKNS_6deviceEPvmNS0_5flagsEj", bo_ctor_ptr)
            && sym("_ZN3xrt2boD1Ev", bo_dtor)
            && sym("_ZN3xrt2bo3mapEv", bo_map)
            && sym("_ZN3xrt2bo4syncE18xclBOSyncDirectionmm", bo_sync)
            && sym("_ZN3xrt3runC1ERKNS_6kernelE", run_ctor)
            && sym("_ZN3xrt3runD1Ev", run_dtor)
            && sym("_ZN3xrt3run16set_arg_at_indexEiRKNS_2boE", run_set_bo)
            && sym("_ZN3xrt3run16set_arg_at_indexEiPKvm", run_set_scalar)
            && sym("_ZN3xrt3run5startEv", run_start)
            && sym("_ZNK3xrt3run4waitERKNSt6chrono8durationIlSt5ratioILl1ELl1000EEEE", run_wait)
            && sym("_ZN3xrt3run5abortEv", run_abort);
    }
};
}  // namespace xrt_abi

struct Call {
    hipEvent_t ready_event{nullptr};
    int kernel_id{0};
    int a_id{-1};
    std::vector<int> b_ids;
    std::vector<int> c_ids;
    std::uint64_t seq{0};
    std::uint32_t valid_tokens{0};
    bool sync_b{false};
};

class CopyPool {
public:
    explicit CopyPool(unsigned helpers) : parts_(helpers + 1), next_(parts_) {
        for (unsigned i = 0; i < helpers; ++i) {
            threads_.emplace_back([this] { Run(); });
        }
    }
    ~CopyPool() {
        {
            const std::lock_guard lock(mutex_);
            stop_ = true;
        }
        wake_.notify_all();
        for (auto& t : threads_) t.join();
    }
    void Copy(void* dst, const void* src, std::size_t bytes) {
        if (bytes < kParallelCopyMin) {
            std::memcpy(dst, src, bytes);
            return;
        }
        const std::lock_guard serial(call_mutex_);
        {
            const std::lock_guard lock(mutex_);
            dst_ = static_cast<char*>(dst);
            src_ = static_cast<const char*>(src);
            bytes_ = bytes;
            next_ = 0;
            remaining_ = parts_;
        }
        wake_.notify_all();
        Work();
        std::unique_lock lock(mutex_);
        done_.wait(lock, [this] { return remaining_ == 0; });
    }

private:
    void Work() {
        for (;;) {
            unsigned part = 0;
            char* dst = nullptr;
            const char* src = nullptr;
            std::size_t begin = 0, end = 0;
            {
                const std::lock_guard lock(mutex_);
                if (next_ >= parts_) return;
                part = next_++;
                const std::size_t chunk = (bytes_ + parts_ - 1) / parts_;
                begin = std::min<std::size_t>(part * chunk, bytes_);
                end = std::min(begin + chunk, bytes_);
                dst = dst_;
                src = src_;
            }
            std::memcpy(dst + begin, src + begin, end - begin);
            const std::lock_guard lock(mutex_);
            if (--remaining_ == 0) done_.notify_all();
        }
    }
    void Run() {
        for (;;) {
            {
                std::unique_lock lock(mutex_);
                wake_.wait(lock, [this] { return stop_ || next_ < parts_; });
                if (stop_) return;
            }
            Work();
        }
    }
    const unsigned parts_;
    std::mutex call_mutex_;
    std::mutex mutex_;
    std::condition_variable wake_;
    std::condition_variable done_;
    char* dst_{nullptr};
    const char* src_{nullptr};
    std::size_t bytes_{0};
    unsigned next_;
    unsigned remaining_{0};
    bool stop_{false};
    std::vector<std::thread> threads_;
};

std::string ReadSmallFile(const std::string& path) {
    std::ifstream f(path);
    if (!f) return {};
    std::string content((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    while (!content.empty() && (content.back() == '\n' || content.back() == '\r' || content.back() == ' ')) {
        content.pop_back();
    }
    return content;
}

bool IsFclkHeld(std::string* detail) {
    DIR* dir = opendir("/sys/class/drm");
    if (!dir) {
        if (detail) *detail = "cannot open /sys/class/drm";
        return false;
    }
    std::string dev_dir;
    while (struct dirent* ent = readdir(dir)) {
        if (std::strncmp(ent->d_name, "card", 4) != 0) continue;
        std::string cand = std::string("/sys/class/drm/") + ent->d_name + "/device";
        if (access((cand + "/pp_dpm_fclk").c_str(), R_OK) == 0) {
            dev_dir = cand;
            break;
        }
    }
    closedir(dir);
    if (dev_dir.empty()) {
        if (detail) *detail = "no amdgpu pp_dpm_fclk found";
        return false;
    }
    std::string perf = ReadSmallFile(dev_dir + "/power_dpm_force_performance_level");
    std::ifstream fclk(dev_dir + "/pp_dpm_fclk");
    std::string line, active_line;
    int total_levels = 0;
    while (std::getline(fclk, line)) {
        if (!line.empty()) {
            ++total_levels;
            if (line.find('*') != std::string::npos) active_line = line;
        }
    }
    if (total_levels <= 0) {
        if (detail) *detail = "empty pp_dpm_fclk";
        return false;
    }
    std::string top_prefix = std::to_string(total_levels - 1) + ":";
    bool held = (perf == "manual") && !active_line.empty() && active_line.rfind(top_prefix, 0) == 0;
    if (detail) {
        *detail = "fclk=" + (active_line.empty() ? "unknown" : active_line) + " perf_level=" + perf +
                  (held ? " (held)" : " (NOT held)");
    }
    return held;
}

}  // namespace

struct NpuGemm::Impl {
    Config config;
    xrt_abi::Api xrt;
    xrt_abi::Pimpl device{};
    // xrt::xclbin is a header-only pimpl wrapper around std::shared_ptr<xclbin_impl> (~xclbin is not exported).
    static_assert(sizeof(std::shared_ptr<void>) == sizeof(xrt_abi::Pimpl) &&
                  alignof(std::shared_ptr<void>) == alignof(xrt_abi::Pimpl),
                  "xrt::xclbin pimpl ABI");
    std::shared_ptr<void> xclbin;
    xrt_abi::Pimpl context{};
    xrt_abi::Uuid reg_uuid{};
    int group_inst{1};
    int group_a{3};
    int group_b{4};
    int group_c{5};

    struct KernelSpec {
        std::string name;
        std::string insts_path;
        std::uint32_t tokens{0};
        std::uint32_t k{0};
        std::uint32_t n{0};
    };
    std::vector<KernelSpec> kernel_specs;

    struct KernelSlot {
        std::string name;
        std::uint32_t tokens{0};
        std::uint32_t k{0};
        std::uint32_t n{0};
        std::size_t a_bytes{0};
        std::size_t c_bytes{0};
        xrt_abi::Pimpl kernel{};
        xrt_abi::Pimpl instructions{};
        std::size_t instruction_words{0};
        std::vector<xrt_abi::Pimpl> run_pool;
        std::size_t run_cursor{0};
    };
    std::vector<KernelSlot> kernels;

    struct Buffer {
        void* host{nullptr};
        void* device{nullptr};
        std::size_t bytes{0};
        std::size_t synced_bytes{0};
        xrt_abi::Pimpl bo{};
        bool has_bo{false};
        void* private_host{nullptr};
    };
    std::deque<Buffer> buffers;
    mutable std::mutex buffers_mutex;

    Buffer& Buf(int id) {
        const std::lock_guard lock(buffers_mutex);
        return buffers.at(static_cast<std::size_t>(id));
    }
    const Buffer& Buf(int id) const {
        const std::lock_guard lock(buffers_mutex);
        return buffers.at(static_cast<std::size_t>(id));
    }

    hipStream_t stage_stream{nullptr};
    std::vector<hipEvent_t> event_pool;
    std::vector<hipEvent_t> free_events;
    std::mutex event_mutex;

    struct PendingRun {
        int kernel_id{0};
        std::size_t run_idx{0};
        int a_id{-1};
        int b_id{-1};
        int c_id{-1};
        std::uint64_t call_seq{0};
        std::size_t c_sync_bytes{0};
        bool last_of_call{false};
    };
    std::deque<PendingRun> pending;
    std::vector<xrt_abi::Pimpl> abandoned;

    CopyPool copy_pool{kCopyHelpers};
    std::mutex mutex;

    std::thread worker;
    std::mutex queue_mutex;
    std::condition_variable queue_wake;
    std::condition_variable queue_idle;
    std::deque<Call> queue;
    std::uint64_t enqueued{0};
    std::uint64_t completed{0};
    bool worker_stop{false};
    bool recovering{false};
    bool in_process{false};
    std::atomic<bool> failed{false};
    std::atomic<std::uint32_t> consecutive_failures{0};
    std::atomic<std::uint32_t> total_recoveries{0};
    std::atomic<std::uint64_t> inference_errors{0};
    std::atomic<std::int64_t> last_failure_ms{0};
    std::uint32_t max_recoveries{8};
    std::int64_t recover_base_backoff_ms{15000};
    std::mutex recover_mutex;
    std::atomic<std::int64_t> last_submit_ms{0};
    std::chrono::milliseconds run_timeout{8000};
    std::string last_error;

    // Optional hardware-assisted stream wait (hipStreamWaitValue32 on mapped flag)
    using HipStreamWaitValue32Fn = hipError_t (*)(hipStream_t, void*, uint32_t, unsigned int, uint32_t);
    HipStreamWaitValue32Fn hip_stream_wait_u32{nullptr};
    std::uint32_t* done_flag_host{nullptr};
    void* done_flag_dev{nullptr};
    std::atomic<std::uint32_t> submit_seq{0};

    // Telemetry
    bool print_stats{false};
    std::atomic<std::uint64_t> stat_submits{0};
    std::atomic<std::uint64_t> stat_waits{0};
    std::atomic<std::uint64_t> stat_slices{0};
    double copy_a_us{0};
    double launch_us{0};
    double run_wait_us{0};
    double copy_c_us{0};
    std::atomic<std::uint64_t> wait_ns{0};

    // Keepalive heartbeat
    std::thread keepalive;
    std::mutex keepalive_mutex;
    std::condition_variable keepalive_wake;
    bool keepalive_stop{false};
    int heartbeat_a{-1};
    int heartbeat_b{-1};
    int heartbeat_c{-1};

    ~Impl() {
        StopKeepalive();
        StopWorker();
        if (failed.load() || !abandoned.empty()) {
            for (auto& r : abandoned) {
                try {
                    if (r.ptr && xrt.run_abort) xrt.run_abort(&r);
                } catch (...) {
                }
            }
            new std::vector<xrt_abi::Pimpl>(std::move(abandoned));
            new std::deque<Buffer>(std::move(buffers));
            return;
        }
        for (auto& ks : kernels) {
            for (auto& r : ks.run_pool) {
                if (r.ptr) xrt.run_dtor(&r);
            }
            ks.run_pool.clear();
        }
        for (auto& b : buffers) {
            if (b.has_bo) {
                xrt.bo_dtor(&b.bo);
                b.has_bo = false;
            }
            b.private_host = nullptr;
            if (b.host != nullptr) {
                (void)hipHostFree(b.host);
            }
        }
        buffers.clear();
        if (done_flag_host != nullptr) {
            (void)hipHostFree(done_flag_host);
        }
        for (auto ev : event_pool) {
            if (ev) (void)hipEventDestroy(ev);
        }
        if (stage_stream) (void)hipStreamDestroy(stage_stream);
        for (auto& ks : kernels) {
            if (ks.instructions.ptr) xrt.bo_dtor(&ks.instructions);
            if (ks.kernel.ptr) xrt.kern_dtor(&ks.kernel);
        }
        kernels.clear();
        if (context.ptr) xrt.hwctx_dtor(&context);
        xclbin.reset();
        if (device.ptr) xrt.dev_dtor(&device);
    }

    static double Since(std::chrono::steady_clock::time_point t) {
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t).count();
    }

    hipEvent_t AcquireEvent() {
        const std::lock_guard lock(event_mutex);
        if (!free_events.empty()) {
            hipEvent_t ev = free_events.back();
            free_events.pop_back();
            return ev;
        }
        hipEvent_t ev = nullptr;
        if (hipEventCreateWithFlags(&ev, hipEventDisableTiming) != hipSuccess) {
            return nullptr;
        }
        event_pool.push_back(ev);
        return ev;
    }

    void ReleaseEvent(hipEvent_t ev) {
        if (ev == nullptr) return;
        const std::lock_guard lock(event_mutex);
        free_events.push_back(ev);
    }

    void CopyToNpu(int id, std::size_t sync_bytes = 0) {
        const auto t0 = std::chrono::steady_clock::now();
        Buffer& b = Buf(id);
        const std::size_t bytes = (sync_bytes > 0 && sync_bytes < b.bytes) ? sync_bytes : b.bytes;
        if (config.isolate && b.private_host && b.host) {
            copy_pool.Copy(b.private_host, b.host, bytes);
        }
        xrt.bo_sync(&b.bo, kXclBoSyncToDevice, bytes, 0);
        b.synced_bytes = bytes;
        copy_a_us += Since(t0);
    }

    void CopyFromNpu(int id, std::size_t sync_bytes = 0) {
        const auto t0 = std::chrono::steady_clock::now();
        Buffer& b = Buf(id);
        const std::size_t bytes = (sync_bytes > 0 && sync_bytes < b.bytes) ? sync_bytes : b.bytes;
        xrt.bo_sync(&b.bo, kXclBoSyncFromDevice, bytes, 0);
        if (config.isolate && b.private_host && b.host) {
            copy_pool.Copy(b.host, b.private_host, bytes);
        }
        copy_c_us += Since(t0);
    }

    static bool IsTerminalRunState(int state) noexcept {
        return state == kErtCmdStateCompleted || state == kErtCmdStateError ||
               state == kErtCmdStateAbort || state == kErtCmdStateNoResponse;
    }

    static bool IsExternalNpuBusy() noexcept {
        const std::string usage = ReadSmallFile("/sys/class/accel/accel0/device/power/runtime_usage");
        return !usage.empty() && std::atoi(usage.c_str()) > 0;
    }

    void MarkFailedLocked(const std::string& reason, bool from_inference) {
        failed.store(true, std::memory_order_release);
        last_failure_ms.store(NowMs(), std::memory_order_relaxed);
        const std::uint32_t cf = consecutive_failures.fetch_add(1, std::memory_order_relaxed) + 1;
        if (from_inference) {
            inference_errors.fetch_add(1, std::memory_order_relaxed);
        }
        last_error = reason;
        if (max_recoveries > 0 && cf <= max_recoveries) {
            std::fprintf(stderr, "talus npu: %s (failure %u/%u; will attempt recovery)\n",
                         last_error.c_str(), cf, max_recoveries);
        } else {
            std::fprintf(stderr, "talus npu: %s (recovery limit reached; falling back to GPU)\n",
                         last_error.c_str());
        }
    }

    bool WaitRun(xrt_abi::Pimpl& run, bool from_inference) {
        if (!run.ptr) {
            MarkFailedLocked("null NPU run handle", from_inference);
            return false;
        }
        int state = kErtCmdStateError;
        try {
            state = xrt.run_wait(&run, run_timeout);
        } catch (const std::exception& e) {
            MarkFailedLocked(std::string("NPU run_wait threw: ") + e.what(), from_inference);
            return false;
        } catch (...) {
            MarkFailedLocked("NPU run_wait threw unknown exception", from_inference);
            return false;
        }
        if (state == kErtCmdStateCompleted) {
            consecutive_failures.store(0, std::memory_order_relaxed);
            return true;
        }
        const std::string msg =
            state == kErtCmdStateTimeout
                ? "NPU run timed out after " + std::to_string(run_timeout.count()) + " ms (state=" +
                      std::to_string(state) + ")"
                : "NPU run did not complete (state=" + std::to_string(state) + ", " + ErtStateName(state) + ")";
        MarkFailedLocked(msg, from_inference);
        return false;
    }

    void AbandonRunLocked(xrt_abi::Pimpl& r) {
        if (!r.ptr) return;
        if (xrt.run_abort) {
            try {
                xrt.run_abort(&r);
            } catch (...) {
            }
        }
        abandoned.push_back(r);
        r = {};
    }

    // Move every still-pending slice out of ks.run_pool into `abandoned` and publish their sequence
    // numbers so GPU hipStreamWaitValue32 unblocks immediately without extra per-slice timeouts.
    void AbandonPendingLocked() {
        std::uint64_t max_seq = 0;
        while (!pending.empty()) {
            const PendingRun p = pending.front();
            pending.pop_front();
            if (p.kernel_id >= 0 && static_cast<std::size_t>(p.kernel_id) < kernels.size()) {
                KernelSlot& ks = kernels[static_cast<std::size_t>(p.kernel_id)];
                if (p.run_idx < ks.run_pool.size()) {
                    AbandonRunLocked(ks.run_pool[p.run_idx]);
                }
            }
            if (p.call_seq > max_seq) {
                max_seq = p.call_seq;
            }
        }
        if (max_seq > 0) {
            PublishCompleted(max_seq);
        }
    }

    // Poll abandoned runs with 0ms wait and ONLY destroy runs that have reached a terminal ERT state.
    // Calling xrt::run::~run() while a command is still in progress causes XRT to call std::abort().
    // Returns true when all abandoned runs have completed and been cleanly destroyed.
    bool ReapAbandonedLocked() {
        std::vector<xrt_abi::Pimpl> still_active;
        still_active.reserve(abandoned.size());
        for (auto& r : abandoned) {
            if (!r.ptr) continue;
            if (xrt.run_abort) {
                try {
                    xrt.run_abort(&r);
                } catch (...) {
                }
            }
            bool finished = false;
            try {
                const int st = xrt.run_wait(&r, std::chrono::milliseconds(0));
                finished = IsTerminalRunState(st);
            } catch (...) {
                // qds_device::wait() can throw on a faulted/timed-out command whose driver state
                // is already terminal or torn down; keep the handle alive rather than risking
                // XRT's ~run() std::abort().
                finished = false;
            }
            if (finished) {
                try {
                    xrt.run_dtor(&r);
                } catch (...) {
                }
            } else {
                still_active.push_back(r);
            }
        }
        abandoned = std::move(still_active);
        return abandoned.empty();
    }

    void DestroyKernelsAndContext() {
        AbandonPendingLocked();
        (void)ReapAbandonedLocked();
        for (auto& ks : kernels) {
            for (auto& r : ks.run_pool) {
                try {
                    if (r.ptr) xrt.run_dtor(&r);
                } catch (...) {
                }
            }
            ks.run_pool.clear();
            try {
                if (ks.instructions.ptr) xrt.bo_dtor(&ks.instructions);
            } catch (...) {
            }
            ks.instructions = {};
            try {
                if (ks.kernel.ptr) xrt.kern_dtor(&ks.kernel);
            } catch (...) {
            }
            ks.kernel = {};
        }
        kernels.clear();
        if (context.ptr) {
            try {
                xrt.hwctx_dtor(&context);
            } catch (...) {
            }
            context = {};
        }
    }

    bool HeartbeatProbeLocked(std::string* err) {
        if (heartbeat_a < 0 || heartbeat_b < 0 || heartbeat_c < 0 || kernels.empty() || kernels[0].run_pool.empty()) {
            if (err) *err = "missing heartbeat buffers or kernels";
            return false;
        }
        for (int id : {heartbeat_a, heartbeat_b}) {
            Buffer& b = Buf(id);
            std::memset(b.host, 0, b.bytes);
            CopyToNpu(id);
        }
        xrt_abi::Pimpl& r = kernels[0].run_pool[0];
        bool started = false;
        try {
            if (!r.ptr) {
                if (err) *err = "null heartbeat run handle";
                return false;
            }
            xrt.run_set_bo(&r, 3, &Buf(heartbeat_a).bo);
            xrt.run_set_bo(&r, 4, &Buf(heartbeat_b).bo);
            xrt.run_set_bo(&r, 5, &Buf(heartbeat_c).bo);
            xrt.run_start(&r);
            started = true;
            const auto probe_timeout = std::min(run_timeout, std::chrono::milliseconds(500));
            const int state = xrt.run_wait(&r, probe_timeout);
            if (state == kErtCmdStateCompleted) {
                return true;
            }
            AbandonRunLocked(r);
            if (err) {
                *err = "recovery heartbeat state=" + std::to_string(state) + " (" + ErtStateName(state) + ")";
            }
            return false;
        } catch (const std::exception& e) {
            if (started) AbandonRunLocked(r);
            if (err) *err = e.what();
            return false;
        } catch (...) {
            if (started) AbandonRunLocked(r);
            if (err) *err = "recovery heartbeat threw unknown exception";
            return false;
        }
    }

    bool ResetXrtContextLocked(std::string* err) {
        try {
            DestroyKernelsAndContext();
            xrt.hwctx_ctor(&context, &device, &reg_uuid, 0 /* shared */);
            for (const auto& spec : kernel_specs) {
                std::string kerr;
                if (!LoadKernelSlot(spec.name, spec.insts_path, spec.tokens, spec.k, spec.n, &kerr)) {
                    if (err) *err = kerr;
                    return false;
                }
            }
            for (std::size_t id = 0; id < buffers.size(); ++id) {
                if (buffers[id].has_bo) {
                    CopyToNpu(static_cast<int>(id));
                }
            }
            return HeartbeatProbeLocked(err);
        } catch (const std::exception& e) {
            if (err) *err = std::string("hw_context reset failed: ") + e.what();
            return false;
        }
    }

    bool ReopenXrtDeviceLocked(std::string* err) {
        try {
            DestroyKernelsAndContext();
            std::vector<std::vector<std::uint8_t>> saved_private(buffers.size());
            for (std::size_t id = 0; id < buffers.size(); ++id) {
                auto& b = buffers[id];
                if (config.isolate && b.has_bo && b.host == nullptr && b.private_host != nullptr && b.bytes > 0) {
                    saved_private[id].resize(b.bytes);
                    copy_pool.Copy(saved_private[id].data(), b.private_host, b.bytes);
                }
                if (b.has_bo) {
                    try {
                        xrt.bo_dtor(&b.bo);
                    } catch (...) {
                    }
                    b.bo = {};
                    b.has_bo = false;
                    b.synced_bytes = 0;
                    b.private_host = nullptr;
                }
            }
            xclbin.reset();
            if (device.ptr) {
                try {
                    xrt.dev_dtor(&device);
                } catch (...) {
                }
                device = {};
            }

            xrt.dev_ctor(&device, 0u);
            std::string xcl_path = config.xclbin;
            xrt.xcl_ctor_str(&xclbin, xcl_path);
            reg_uuid = xrt.dev_reg_xclbin(&device, &xclbin);
            xrt.hwctx_ctor(&context, &device, &reg_uuid, 0 /* shared */);
            for (const auto& spec : kernel_specs) {
                std::string kerr;
                if (!LoadKernelSlot(spec.name, spec.insts_path, spec.tokens, spec.k, spec.n, &kerr)) {
                    if (err) *err = kerr;
                    return false;
                }
            }
            for (std::size_t id = 0; id < buffers.size(); ++id) {
                auto& b = buffers[id];
                if (config.isolate) {
                    xrt.bo_ctor_sz(&b.bo, &device, b.bytes, kXrtBoShareUserptr, static_cast<std::uint32_t>(group_a));
                    b.has_bo = true;
                    b.private_host = xrt.bo_map(&b.bo);
                    if (!saved_private[id].empty() && b.private_host != nullptr) {
                        copy_pool.Copy(b.private_host, saved_private[id].data(), b.bytes);
                        saved_private[id].clear();
                        saved_private[id].shrink_to_fit();
                    }
                } else {
                    xrt.bo_ctor_ptr(&b.bo, &device, b.host, b.bytes, kXrtBoShareUserptr, static_cast<std::uint32_t>(group_a));
                    b.has_bo = true;
                }
            }
            for (std::size_t id = 0; id < buffers.size(); ++id) {
                CopyToNpu(static_cast<int>(id));
            }
            return HeartbeatProbeLocked(err);
        } catch (const std::exception& e) {
            if (err) *err = std::string("device reopen failed: ") + e.what();
            return false;
        }
    }

    std::int64_t RecoveryBackoffMs(std::uint32_t cf) const noexcept {
        if (cf > max_recoveries) return std::max<std::int64_t>(30000, recover_base_backoff_ms);
        const std::uint32_t shift = std::min<std::uint32_t>(cf > 0 ? cf - 1 : 0, 2);
        return std::min<std::int64_t>(60000, recover_base_backoff_ms << shift);
    }

    bool TryRecover() {
        if (!failed.load(std::memory_order_acquire)) return true;
        if (max_recoveries == 0) return false;
        const std::uint32_t cf = consecutive_failures.load(std::memory_order_relaxed);
        const std::int64_t backoff_ms = RecoveryBackoffMs(cf);
        if (NowMs() - last_failure_ms.load(std::memory_order_relaxed) < backoff_ms) {
            return false;
        }
        // Defer recovery while another NPU tenant (e.g. FastFlowLM) is actively executing on
        // /dev/accel/accel0 so our heartbeat probe does not trigger cascading TDR timeouts.
        if (IsExternalNpuBusy()) {
            last_failure_ms.store(NowMs(), std::memory_order_relaxed);
            return false;
        }
        std::unique_lock rlk(recover_mutex, std::try_to_lock);
        if (!rlk.owns_lock()) return false;
        if (!failed.load(std::memory_order_acquire)) return true;
        const std::uint32_t cf2 = consecutive_failures.load(std::memory_order_relaxed);
        const std::int64_t backoff2 = RecoveryBackoffMs(cf2);
        if (NowMs() - last_failure_ms.load(std::memory_order_relaxed) < backoff2) {
            return false;
        }

        {
            std::unique_lock qlk(queue_mutex);
            queue_idle.wait(qlk, [this] { return worker_stop || (!in_process && queue.empty()); });
            if (worker_stop) return false;
            recovering = true;
        }

        bool ok = false;
        std::string rec_err;
        {
            const std::lock_guard lock(mutex);
            (void)ReapAbandonedLocked();
            ok = ResetXrtContextLocked(&rec_err);
            if (!ok) {
                std::string dev_err;
                ok = ReopenXrtDeviceLocked(&dev_err);
                if (!ok && !dev_err.empty()) {
                    rec_err = rec_err.empty() ? dev_err : (rec_err + "; " + dev_err);
                }
            }
            if (ok) {
                failed.store(false, std::memory_order_release);
                consecutive_failures.store(0, std::memory_order_relaxed);
                last_error.clear();
                last_submit_ms.store(NowMs(), std::memory_order_relaxed);
                const std::uint32_t rec = total_recoveries.fetch_add(1, std::memory_order_relaxed) + 1;
                std::fprintf(stderr, "talus npu: recovered NPU context (total_recoveries=%u)\n", rec);
            } else {
                failed.store(true, std::memory_order_release);
                last_failure_ms.store(NowMs(), std::memory_order_relaxed);
                const std::uint32_t next_cf = consecutive_failures.fetch_add(1, std::memory_order_relaxed) + 1;
                last_error = rec_err.empty() ? "NPU recovery failed" : rec_err;
                std::fprintf(stderr, "talus npu: recovery failed (%u/%u): %s\n",
                             next_cf, max_recoveries, last_error.c_str());
            }
        }

        {
            const std::lock_guard qlk(queue_mutex);
            recovering = false;
        }
        queue_wake.notify_all();
        return ok;
    }

    void PublishCompleted(std::uint64_t seq) {
        if (seq == 0) return;
        const std::lock_guard qlk(queue_mutex);
        if (seq > completed) {
            completed = seq;
            if (done_flag_host != nullptr) {
                __atomic_store_n(done_flag_host, static_cast<std::uint32_t>(completed), __ATOMIC_RELEASE);
            }
            queue_idle.notify_all();
        }
    }

    void ReapOldest() {
        const PendingRun p = pending.front();
        pending.pop_front();
        Trace("reap_begin", p.c_id);
        const auto t0 = std::chrono::steady_clock::now();
        KernelSlot& ks = kernels[static_cast<std::size_t>(p.kernel_id)];
        const bool ok = WaitRun(ks.run_pool[p.run_idx], /*from_inference=*/true);
        run_wait_us += Since(t0);
        if (!ok) {
            AbandonRunLocked(ks.run_pool[p.run_idx]);
        }
        Trace("reap_done", p.c_id, ok);
        if (ok) {
            CopyFromNpu(p.c_id, p.c_sync_bytes);
        }
        if (p.last_of_call) {
            PublishCompleted(p.call_seq);
        }
        if (!ok) {
            // Immediately abandon any other in-flight slices instead of stalling for another
            // run_timeout on each of them.
            AbandonPendingLocked();
        }
    }

    bool Heartbeat() {
        const std::lock_guard lock(mutex);
        if (failed.load(std::memory_order_acquire) || heartbeat_a < 0 || kernels.empty()) return false;
        if (!pending.empty()) return true;
        const std::int64_t last_ms = last_submit_ms.load();
        const std::int64_t now_ms = NowMs();
        if (last_ms > 0 && (now_ms - last_ms < kHeartbeatQuietMs || now_ms - last_ms > kHeartbeatMaxIdleMs)) {
            return true;
        }
        xrt_abi::Pimpl& r = kernels[0].run_pool[0];
        bool started = false;
        try {
            Trace("heartbeat_fire");
            if (!r.ptr) {
                MarkFailedLocked("null heartbeat run handle", /*from_inference=*/false);
                return false;
            }
            xrt.run_set_bo(&r, 3, &Buf(heartbeat_a).bo);
            xrt.run_set_bo(&r, 4, &Buf(heartbeat_b).bo);
            xrt.run_set_bo(&r, 5, &Buf(heartbeat_c).bo);
            xrt.run_start(&r);
            started = true;
            if (!WaitRun(r, /*from_inference=*/false)) {
                AbandonRunLocked(r);
                return false;
            }
            return true;
        } catch (const std::exception& e) {
            if (started) AbandonRunLocked(r);
            MarkFailedLocked(e.what(), /*from_inference=*/false);
            return false;
        } catch (...) {
            if (started) AbandonRunLocked(r);
            MarkFailedLocked("heartbeat threw unknown exception", /*from_inference=*/false);
            return false;
        }
    }

    void StopKeepalive() {
        {
            const std::lock_guard lock(keepalive_mutex);
            keepalive_stop = true;
        }
        keepalive_wake.notify_all();
        if (keepalive.joinable()) keepalive.join();
    }

    void StopWorker() {
        {
            const std::lock_guard lock(queue_mutex);
            worker_stop = true;
        }
        queue_wake.notify_all();
        if (worker.joinable()) worker.join();
    }

    void WorkerLoop() {
        std::unique_lock lock(queue_mutex);
        for (;;) {
            queue_wake.wait(lock, [this] { return worker_stop || (!recovering && !queue.empty()); });
            if (worker_stop && queue.empty()) return;
            if (recovering || queue.empty()) continue;
            in_process = true;
            for (;;) {
                // While NPU runs are in flight (pending non-empty), NEVER block on a queued
                // Call's ready_event: that event may sit on stage_stream behind consumer_stream's
                // Wait() for an in-flight Call (circular deadlock). Only pipeline the next Call
                // when it has no ready_event (reuse_a) or hipEventQuery reports it is already done.
                bool can_pop = !recovering && !queue.empty();
                bool event_already_done = false;
                if (can_pop) {
                    hipEvent_t ev = queue.front().ready_event;
                    if (ev != nullptr && !pending.empty()) {
                        if (hipEventQuery(ev) == hipErrorNotReady) {
                            can_pop = false;
                        } else {
                            event_already_done = true;
                        }
                    }
                }
                if (can_pop) {
                    Call call = std::move(queue.front());
                    queue.pop_front();
                    lock.unlock();
                    SubmitCall(call, event_already_done);
                    lock.lock();
                    continue;
                }
                if (!pending.empty()) {
                    // Reap one in-flight slice (publishing done_flag_host on last_of_call), then
                    // re-check whether the next queued Call's event has now completed.
                    lock.unlock();
                    {
                        const std::lock_guard mlk(mutex);
                        if (!pending.empty()) {
                            try {
                                ReapOldest();
                            } catch (const std::exception& e) {
                                MarkFailedLocked(std::string("NPU reap threw: ") + e.what(), /*from_inference=*/true);
                                AbandonPendingLocked();
                            } catch (...) {
                                MarkFailedLocked("NPU reap threw unknown exception", /*from_inference=*/true);
                                AbandonPendingLocked();
                            }
                        }
                    }
                    lock.lock();
                    continue;
                }
                break;
            }
            in_process = false;
            queue_idle.notify_all();
        }
    }

    bool HasBufferHazardLocked(const Call& call, bool fresh_a) const noexcept {
        for (const auto& p : pending) {
            if (fresh_a && p.a_id == call.a_id) return true;
            if (p.c_id == call.a_id) return true;
            if (call.sync_b) {
                for (int bid : call.b_ids) {
                    if (p.b_id == bid) return true;
                }
            }
            for (int cid : call.c_ids) {
                if (p.c_id == cid || p.a_id == cid) return true;
            }
        }
        return false;
    }

    void SubmitCall(const Call& call, bool event_already_done) {
        const bool fresh_a = (call.ready_event != nullptr);
        if (call.ready_event != nullptr) {
            if (!event_already_done) {
                (void)hipEventSynchronize(call.ready_event);
            }
            ReleaseEvent(call.ready_event);
        }
        const std::lock_guard lock(mutex);
        Trace("process_begin", call.a_id, static_cast<long>(call.b_ids.size()));
        last_submit_ms = NowMs();
        if (failed.load(std::memory_order_acquire) || call.b_ids.empty()) {
            if (failed.load(std::memory_order_acquire)) {
                AbandonPendingLocked();
            } else {
                while (!pending.empty()) {
                    ReapOldest();
                }
            }
            PublishCompleted(call.seq);
            return;
        }
        try {
            if (call.kernel_id < 0 || static_cast<std::size_t>(call.kernel_id) >= kernels.size()) {
                AbandonPendingLocked();
                MarkFailedLocked("invalid NPU kernel_id", /*from_inference=*/true);
                PublishCompleted(call.seq);
                return;
            }
            while (!pending.empty() && HasBufferHazardLocked(call, fresh_a)) {
                ReapOldest();
            }
            if (failed.load(std::memory_order_acquire)) {
                AbandonPendingLocked();
                PublishCompleted(call.seq);
                return;
            }
            KernelSlot& ks = kernels[static_cast<std::size_t>(call.kernel_id)];
            std::size_t a_sync_bytes = ks.a_bytes;
            std::size_t c_sync_bytes = ks.c_bytes;
            if (call.valid_tokens > 0 && call.valid_tokens < ks.tokens) {
                const std::uint32_t tile_m_a =
                    (ks.tokens == 64u) ? 16u : (ks.tokens == 128u) ? 32u : (ks.tokens == 256u) ? 64u : 128u;
                const std::uint32_t active_m_a =
                    std::min(ks.tokens, ((call.valid_tokens + tile_m_a - 1u) / tile_m_a) * tile_m_a);
                a_sync_bytes = std::size_t{active_m_a} * ks.k / 8u * kBytesPer8;
                const std::uint32_t tile_rows_c = std::min<std::uint32_t>(ks.tokens, 512u);
                const std::uint32_t active_m_c =
                    std::min(ks.tokens, ((call.valid_tokens + tile_rows_c - 1u) / tile_rows_c) * tile_rows_c);
                c_sync_bytes = std::size_t{active_m_c} * ks.n / 8u * kBytesPer8;
            }
            // Skip redundant bo_sync(TO_DEVICE) when reusing an already-synced activation buffer (reuse_a).
            Buffer& a_buf = Buf(call.a_id);
            if (fresh_a || a_buf.synced_bytes < a_sync_bytes) {
                CopyToNpu(call.a_id, a_sync_bytes);
            }
            const std::size_t b_sync_bytes = std::size_t{ks.k} * ks.n / 8u * kBytesPer8;
            for (std::size_t i = 0; i < call.b_ids.size() && !failed.load(std::memory_order_acquire); ++i) {
                while (pending.size() >= kMaxInFlight) {
                    ReapOldest();
                }
                if (failed.load(std::memory_order_acquire)) break;
                if (call.sync_b) {
                    CopyToNpu(call.b_ids[i], b_sync_bytes);
                }
                const auto t_launch = std::chrono::steady_clock::now();
                const std::size_t ridx = (ks.run_cursor++) % ks.run_pool.size();
                xrt_abi::Pimpl& r = ks.run_pool[ridx];
                if (!r.ptr) {
                    MarkFailedLocked("null NPU run handle in run_pool", /*from_inference=*/true);
                    break;
                }
                xrt.run_set_bo(&r, 3, &a_buf.bo);
                xrt.run_set_bo(&r, 4, &Buf(call.b_ids[i]).bo);
                xrt.run_set_bo(&r, 5, &Buf(call.c_ids[i]).bo);
                xrt.run_start(&r);
                const bool is_last = (i + 1 == call.b_ids.size());
                pending.push_back(PendingRun{call.kernel_id, ridx, call.a_id, call.b_ids[i], call.c_ids[i], call.seq, c_sync_bytes, is_last});
                launch_us += Since(t_launch);
                stat_slices.fetch_add(1, std::memory_order_relaxed);
            }
            if (failed.load(std::memory_order_acquire)) {
                AbandonPendingLocked();
                PublishCompleted(call.seq);
            }
        } catch (const std::exception& e) {
            MarkFailedLocked(std::string("NPU submit threw: ") + e.what(), /*from_inference=*/true);
            AbandonPendingLocked();
            PublishCompleted(call.seq);
        } catch (...) {
            MarkFailedLocked("NPU submit threw unknown exception", /*from_inference=*/true);
            AbandonPendingLocked();
            PublishCompleted(call.seq);
        }
        Trace("process_end", call.a_id);
    }

    void WaitTarget(std::uint64_t target) {
        if (target == 0) return;
        Trace("wait_begin", static_cast<long>(target));
        const auto t0 = std::chrono::steady_clock::now();
        {
            std::unique_lock lock(queue_mutex);
            queue_idle.wait(lock, [this, target] { return worker_stop || completed >= target; });
        }
        const auto dt_ns = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
        wait_ns.fetch_add(dt_ns, std::memory_order_relaxed);
        const std::uint64_t w = stat_waits.fetch_add(1, std::memory_order_relaxed) + 1;
        Trace("wait_end", static_cast<long>(target));
        if (print_stats && w % 36 == 0) {
            const double wait_us_total = static_cast<double>(wait_ns.load(std::memory_order_relaxed)) / 1000.0;
            std::fprintf(stderr,
                         "talus npu stats: %llu waits, %llu slices | A sync %.0f us, launch %.0f us, NPU wait %.0f us, C sync %.0f us, stream blocked %.0f us (per wait)\n",
                         static_cast<unsigned long long>(w),
                         static_cast<unsigned long long>(stat_slices.load(std::memory_order_relaxed)),
                         copy_a_us / w, launch_us / w, run_wait_us / w, copy_c_us / w, wait_us_total / w);
        }
    }

    bool LoadKernelSlot(
        const std::string& kernel_name,
        const std::string& insts_path,
        std::uint32_t tokens,
        std::uint32_t k,
        std::uint32_t n,
        std::string* err
    ) {
        try {
            KernelSlot ks;
            ks.name = kernel_name;
            ks.tokens = tokens;
            ks.k = k;
            ks.n = n;
            ks.a_bytes = std::size_t{tokens} * k / 8 * kBytesPer8;
            ks.c_bytes = std::size_t{tokens} * n / 8 * kBytesPer8;

            xrt.kern_ctor(&ks.kernel, &context, ks.name);
            if (kernels.empty()) {
                group_inst = xrt.kern_gid(&ks.kernel, 1);
                group_a = xrt.kern_gid(&ks.kernel, 3);
                group_b = xrt.kern_gid(&ks.kernel, 4);
                group_c = xrt.kern_gid(&ks.kernel, 5);
            }
            const int inst_gid = xrt.kern_gid(&ks.kernel, 1);

            std::ifstream file(insts_path, std::ios::binary | std::ios::ate);
            if (!file) {
                if (ks.kernel.ptr) xrt.kern_dtor(&ks.kernel);
                if (err) *err = "NPU instruction file not readable: " + insts_path;
                return false;
            }
            const auto size = static_cast<std::size_t>(file.tellg());
            file.seekg(0);
            std::vector<char> words(size);
            file.read(words.data(), static_cast<std::streamsize>(size));
            ks.instruction_words = size / sizeof(std::uint32_t);
            xrt.bo_ctor_sz(&ks.instructions, &device, size, kXrtBoCacheable, static_cast<std::uint32_t>(inst_gid));
            std::memcpy(xrt.bo_map(&ks.instructions), words.data(), size);
            xrt.bo_sync(&ks.instructions, kXclBoSyncToDevice, size, 0);

            ks.run_pool.resize(kRunPoolSize);
            const std::uint64_t inst_words_u64 = ks.instruction_words;
            for (auto& r : ks.run_pool) {
                xrt.run_ctor(&r, &ks.kernel);
                xrt.run_set_scalar(&r, 0, &kOpcode, sizeof(kOpcode));
                xrt.run_set_bo(&r, 1, &ks.instructions);
                xrt.run_set_scalar(&r, 2, &inst_words_u64, sizeof(inst_words_u64));
            }
            kernels.push_back(std::move(ks));
            return true;
        } catch (const std::exception& e) {
            if (err) *err = std::string("NPU kernel setup failed (") + kernel_name + "): " + e.what();
            return false;
        }
    }
};

NpuGemm::NpuGemm() = default;
NpuGemm::~NpuGemm() = default;

bool NpuGemm::CheckEnvSafety(std::string* diag, bool* fclk_held) {
    std::string fclk_msg;
    const bool held = IsFclkHeld(&fclk_msg);
    if (fclk_held) *fclk_held = held;
    std::string pmode = ReadSmallFile("/sys/class/accel/accel0/device/power_mode");
    if (pmode.empty()) pmode = "unknown";
    const bool pmode_bad = (pmode == "turbo");
    if (diag) {
        *diag = fclk_msg + ", npu_power_mode=" + pmode;
    }
    return held && !pmode_bad;
}

std::unique_ptr<NpuGemm> NpuGemm::Create(const Config& config, std::string* error) {
    auto fail = [&](const std::string& msg) -> std::unique_ptr<NpuGemm> {
        if (error) *error = msg;
        return nullptr;
    };

    std::string safety_diag;
    bool fclk_held = false;
    (void)CheckEnvSafety(&safety_diag, &fclk_held);
    if (!fclk_held && !config.allow_unheld_fclk) {
        return fail("NPU safety check failed (" + safety_diag +
                    "): require AMD PI 1.0.0.2c+ firmware, or hold GPU fabric clock (sudo tools/npu/fabric-clock.sh hold)");
    }

    std::unique_ptr<NpuGemm> gemm(new NpuGemm());
    gemm->impl_ = std::make_unique<Impl>();
    Impl& i = *gemm->impl_;
    i.config = config;
    i.run_timeout = std::chrono::milliseconds(std::max<std::uint32_t>(1, config.timeout_ms));
    i.print_stats = std::getenv("TALUS_NPU_STATS") != nullptr || std::getenv("GUFO_NPU_STATS") != nullptr;
    if (const char* mr = std::getenv("TALUS_NPU_MAX_RECOVERIES")) {
        i.max_recoveries = static_cast<std::uint32_t>(std::max(0, std::atoi(mr)));
    }
    if (const char* rb = std::getenv("TALUS_NPU_RECOVER_BACKOFF_MS")) {
        i.recover_base_backoff_ms = std::max<std::int64_t>(1000, std::atoll(rb));
    }

    std::string xrt_err;
    if (!i.xrt.load(&xrt_err)) {
        return fail(xrt_err);
    }

    try {
        i.xrt.dev_ctor(&i.device, 0u);
        std::string xcl_path = config.xclbin;
        i.xrt.xcl_ctor_str(&i.xclbin, xcl_path);
        i.reg_uuid = i.xrt.dev_reg_xclbin(&i.device, &i.xclbin);
        i.xrt.hwctx_ctor(&i.context, &i.device, &i.reg_uuid, 0 /* shared */);
        const char* k_env = std::getenv("TALUS_NPU_KERNEL_NAME");
        std::string kname = (k_env && k_env[0])
                                ? std::string(k_env)
                                : (config.kernel_name.empty() ? std::string("MLIR_AIE") : config.kernel_name);
        std::string kerr;
        if (!i.LoadKernelSlot(kname, config.insts, config.tokens, config.k, config.n, &kerr)) {
            return fail(kerr);
        }
        i.kernel_specs.push_back(Impl::KernelSpec{kname, config.insts, config.tokens, config.k, config.n});
    } catch (const std::exception& e) {
        return fail(std::string("NPU setup failed: ") + e.what());
    }

    if (hipStreamCreateWithFlags(&i.stage_stream, hipStreamNonBlocking) != hipSuccess) {
        return fail("hipStreamCreateWithFlags failed for NPU stage stream");
    }
    i.event_pool.resize(kEventPoolSize, nullptr);
    i.free_events.reserve(kEventPoolSize);
    for (auto& ev : i.event_pool) {
        if (hipEventCreateWithFlags(&ev, hipEventDisableTiming) != hipSuccess) {
            return fail("hipEventCreateWithFlags failed for NPU event pool");
        }
        i.free_events.push_back(ev);
    }

    // Hardware-assisted stream wait via hipStreamWaitValue32 (default on when supported; TALUS_NPU_HW_WAIT=0 disables)
    const char* hw = std::getenv("TALUS_NPU_HW_WAIT");
    if (hw == nullptr || hw[0] != '0') {
        int dev = 0;
        int can_wait = 0;
        (void)hipGetDevice(&dev);
        (void)hipDeviceGetAttribute(&can_wait, hipDeviceAttributeCanUseStreamWaitValue, dev);
        void* fn = can_wait ? dlsym(RTLD_DEFAULT, "hipStreamWaitValue32") : nullptr;
        if (fn != nullptr) {
            void* flag_h = nullptr;
            void* flag_d = nullptr;
            if ((hipHostMalloc(&flag_h, 64, hipHostMallocMapped | hipHostMallocCoherent) == hipSuccess ||
                 hipHostMalloc(&flag_h, 64, hipHostMallocMapped) == hipSuccess) &&
                hipHostGetDevicePointer(&flag_d, flag_h, 0) == hipSuccess) {
                auto wait_fn = reinterpret_cast<Impl::HipStreamWaitValue32Fn>(fn);
                auto* host_u32 = static_cast<std::uint32_t*>(flag_h);
                std::memset(flag_h, 0, 64);
                __atomic_store_n(host_u32, 1u, __ATOMIC_RELEASE);
                bool verified = false;
                bool wait_enqueued = false;
                hipStream_t probe_s = nullptr;
                if (hipStreamCreateWithFlags(&probe_s, hipStreamNonBlocking) == hipSuccess) {
                    if (wait_fn(probe_s, flag_d, 1u, hipStreamWaitValueGte, 0xFFFFFFFFu) == hipSuccess) {
                        wait_enqueued = true;
                        const auto t_start = std::chrono::steady_clock::now();
                        for (;;) {
                            const hipError_t q = hipStreamQuery(probe_s);
                            if (q == hipSuccess) {
                                verified = true;
                                break;
                            }
                            if (q != hipErrorNotReady) {
                                (void)hipGetLastError();
                                break;
                            }
                            if (std::chrono::duration_cast<std::chrono::milliseconds>(
                                    std::chrono::steady_clock::now() - t_start)
                                    .count() >= 5) {
                                break;
                            }
                            std::this_thread::yield();
                        }
                    } else {
                        (void)hipGetLastError();
                    }
                    if (verified || !wait_enqueued) {
                        (void)hipStreamDestroy(probe_s);
                    }
                }
                if (verified) {
                    __atomic_store_n(host_u32, 0u, __ATOMIC_RELEASE);
                    i.done_flag_host = host_u32;
                    i.done_flag_dev = flag_d;
                    i.hip_stream_wait_u32 = wait_fn;
                } else if (!wait_enqueued) {
                    (void)hipHostFree(flag_h);
                }
            } else if (flag_h != nullptr) {
                (void)hipHostFree(flag_h);
            }
        }
    }

    // Wake NPU early and validate end-to-end execution
    std::string buf_err;
    i.heartbeat_a = gemm->NewBuffer(gemm->ABytes(), &buf_err);
    i.heartbeat_b = gemm->NewBuffer(gemm->BBytes(), &buf_err);
    i.heartbeat_c = gemm->NewBuffer(gemm->CBytes(), &buf_err);
    if (i.heartbeat_a < 0 || i.heartbeat_b < 0 || i.heartbeat_c < 0) {
        return fail("NPU heartbeat buffers failed: " + buf_err);
    }
    for (int id : {i.heartbeat_a, i.heartbeat_b}) {
        std::memset(i.buffers[id].host, 0, i.buffers[id].bytes);
        i.CopyToNpu(id);
    }
    if (!i.Heartbeat()) {
        return fail("NPU startup heartbeat failed: " + i.last_error);
    }

    Impl* impl = &i;
    i.worker = std::thread([impl] { impl->WorkerLoop(); });
    const bool do_keepalive = config.keepalive;
    i.keepalive = std::thread([impl, do_keepalive] {
        std::unique_lock lock(impl->keepalive_mutex);
        while (!impl->keepalive_stop) {
            impl->keepalive_wake.wait_for(lock, std::chrono::milliseconds(1000));
            if (impl->keepalive_stop) break;
            lock.unlock();
            if (impl->failed.load(std::memory_order_acquire)) {
                (void)impl->TryRecover();
            } else if (do_keepalive) {
                impl->Heartbeat();
            }
            lock.lock();
        }
    });
    return gemm;
}

std::size_t NpuGemm::ABytes() const noexcept {
    return std::size_t{impl_->config.tokens} * impl_->config.k / 8 * kBytesPer8;
}
std::size_t NpuGemm::BBytes() const noexcept {
    return std::size_t{impl_->config.k} * impl_->config.n / 8 * kBytesPer8;
}
std::size_t NpuGemm::CBytes() const noexcept {
    return std::size_t{impl_->config.tokens} * impl_->config.n / 8 * kBytesPer8;
}
std::uint32_t NpuGemm::tokens() const noexcept { return impl_->config.tokens; }
std::uint32_t NpuGemm::k() const noexcept { return impl_->config.k; }
std::uint32_t NpuGemm::n() const noexcept { return impl_->config.n; }
bool NpuGemm::Healthy() const noexcept { return !impl_->failed.load(std::memory_order_acquire); }
bool NpuGemm::TryRecover() { return impl_->TryRecover(); }
std::uint64_t NpuGemm::InferenceErrors() const noexcept {
    return impl_->inference_errors.load(std::memory_order_relaxed);
}
hipStream_t NpuGemm::StageStream() const noexcept { return impl_->stage_stream; }

int NpuGemm::NewBuffer(std::size_t bytes, std::string* error) {
    Impl& i = *impl_;
    void* host = nullptr;
    // Always use coherent mapped host memory even when isolate=true: CopyPool reads/writes
    // `host` from the CPU while HIP kernels write/read `device` on the GPU, so NonCoherent
    // can serve stale GPU L2 cache lines on small reused buffers (T=128..512).
    // Isolation from amdxdna comes from allocating separate driver-managed GEM shmem BOs below.
    const unsigned flags = hipHostMallocMapped | hipHostMallocCoherent;
    hipError_t herr = hipHostMalloc(&host, bytes, flags);
    if (herr != hipSuccess) {
        herr = hipHostMalloc(&host, bytes, hipHostMallocMapped);
    }
    if (herr != hipSuccess) {
        if (error) {
            *error = std::string("hipHostMalloc(") + std::to_string(bytes) + ") failed: " + hipGetErrorString(herr);
        }
        return -1;
    }
    Impl::Buffer buf;
    buf.host = host;
    buf.bytes = bytes;
    if (hipHostGetDevicePointer(&buf.device, host, 0) != hipSuccess) {
        (void)hipHostFree(host);
        if (error) *error = "hipHostGetDevicePointer failed for NPU buffer";
        return -1;
    }
    try {
        if (i.config.isolate) {
            // Allocate a driver-managed AMDXDNA_BO_SHMEM GEM BO (bo_ctor_sz with kXrtBoShareUserptr,
            // no userptr) and map it via /dev/accel/accel0. Unlike userptr (bo_ctor_ptr ->
            // amdxdna_get_ubuf), the GEM mmap path runs amdxdna_gem_obj_mmap -> amdxdna_hmm_register,
            // registering an mmu_interval_notifier (aie2_hmm_invalidate) and VM_PFNMAP backing so
            // kcompactd/kswapd/MGLRU cannot transiently unmap PTEs mid-DMA and trigger AMD-Vi
            // IO_PAGE_FAULTs. The mapping is CPU write-back cached (map_wc=false) and fully isolated
            // from HIP/KFD page tables.
            i.xrt.bo_ctor_sz(&buf.bo, &i.device, bytes, kXrtBoShareUserptr, static_cast<std::uint32_t>(i.group_a));
            buf.has_bo = true;
            buf.private_host = i.xrt.bo_map(&buf.bo);
            if (buf.private_host == nullptr) {
                throw std::runtime_error("xrt::bo::map returned null for isolated NPU buffer");
            }
            std::memset(buf.private_host, 0, bytes);
            // Flush the dirty zero cache lines out of CPU L1/L2/L3 now; otherwise a subsequent
            // bo_sync(FROM_DEVICE) clflush on an output (C) BO writes back dirty zeros over the
            // NPU's DMA output in DRAM on small buffers that stay resident in CPU cache.
            i.xrt.bo_sync(&buf.bo, kXclBoSyncToDevice, bytes, 0);
        } else {
            i.xrt.bo_ctor_ptr(&buf.bo, &i.device, host, bytes, kXrtBoShareUserptr, static_cast<std::uint32_t>(i.group_a));
            buf.has_bo = true;
        }
        int out_id = -1;
        {
            const std::lock_guard lock(i.buffers_mutex);
            out_id = static_cast<int>(i.buffers.size());
            i.buffers.push_back(std::move(buf));
        }
        return out_id;
    } catch (const std::exception& e) {
        if (buf.has_bo) {
            try {
                i.xrt.bo_dtor(&buf.bo);
            } catch (...) {
            }
        }
        (void)hipHostFree(host);
        if (error) *error = std::string("NPU buffer setup failed: ") + e.what();
        return -1;
    }
}

void* NpuGemm::Host(int id) const { return impl_->Buf(id).host; }
void* NpuGemm::Device(int id) const { return impl_->Buf(id).device; }
void* NpuGemm::Staged(int id) const { return impl_->Buf(id).device; }

void NpuGemm::FinalizeWeights(int id) {
    const std::lock_guard lock(impl_->mutex);
    impl_->CopyToNpu(id);
    if (impl_->config.isolate) {
        Impl::Buffer& b = impl_->Buf(id);
        if (b.host != nullptr) {
            (void)hipHostFree(b.host);
            b.host = nullptr;
            b.device = nullptr;
        }
    }
}

int NpuGemm::RegisterKernel(
    const std::string& kernel_name,
    const std::string& insts_path,
    std::uint32_t tokens,
    std::uint32_t k,
    std::uint32_t n,
    std::string* error
) {
    const std::lock_guard lock(impl_->mutex);
    for (std::size_t idx = 0; idx < impl_->kernels.size(); ++idx) {
        const auto& ks = impl_->kernels[idx];
        if (ks.tokens == tokens && ks.k == k && ks.n == n && ks.name == kernel_name) {
            return static_cast<int>(idx);
        }
    }
    if (!impl_->LoadKernelSlot(kernel_name, insts_path, tokens, k, n, error)) {
        return -1;
    }
    impl_->kernel_specs.push_back(Impl::KernelSpec{kernel_name, insts_path, tokens, k, n});
    return static_cast<int>(impl_->kernels.size()) - 1;
}

int NpuGemm::FindKernel(std::uint32_t tokens, std::uint32_t k, std::uint32_t n) const noexcept {
    for (std::size_t idx = 0; idx < impl_->kernels.size(); ++idx) {
        const auto& ks = impl_->kernels[idx];
        if (ks.tokens == tokens && ks.k == k && ks.n == n) {
            return static_cast<int>(idx);
        }
    }
    return -1;
}

bool NpuGemm::Submit(hipStream_t ready_stream, int a_id, const int* b_ids, const int* c_ids, int count) {
    return SubmitKernel(0, ready_stream, a_id, b_ids, c_ids, count);
}

bool NpuGemm::SubmitKernel(int kernel_id, hipStream_t ready_stream, int a_id, const int* b_ids, const int* c_ids, int count,
                           std::uint32_t valid_tokens, bool sync_b) {
    if (count <= 0) return true;
    if (impl_->failed.load(std::memory_order_acquire)) return false;
    if (kernel_id < 0 || static_cast<std::size_t>(kernel_id) >= impl_->kernels.size()) return false;
    Trace("submit", a_id, count);
    hipEvent_t ev = nullptr;
    if (ready_stream != nullptr) {
        ev = impl_->AcquireEvent();
        if (ev == nullptr || hipEventRecord(ev, ready_stream) != hipSuccess) {
            impl_->ReleaseEvent(ev);
            return false;
        }
    }
    Call call{ev, kernel_id, a_id, {b_ids, b_ids + count}, {c_ids, c_ids + count}, 0, valid_tokens, sync_b};
    {
        const std::lock_guard lock(impl_->queue_mutex);
        call.seq = ++impl_->enqueued;
        impl_->queue.push_back(std::move(call));
    }
    impl_->queue_wake.notify_one();
    impl_->stat_submits.fetch_add(1, std::memory_order_relaxed);
    return true;
}

std::uint64_t NpuGemm::LastEnqueuedSeq() const noexcept {
    const std::lock_guard lock(impl_->queue_mutex);
    return impl_->enqueued;
}

bool NpuGemm::Wait(hipStream_t consumer_stream) {
    std::uint64_t target = 0;
    {
        const std::lock_guard lock(impl_->queue_mutex);
        target = impl_->enqueued;
    }
    return WaitSeq(consumer_stream, target);
}

bool NpuGemm::WaitSeq(hipStream_t consumer_stream, std::uint64_t target) {
    Trace("wait_enqueue");
    bool already_done = false;
    {
        const std::lock_guard lock(impl_->queue_mutex);
        already_done = (impl_->completed >= target);
    }
    if (target == 0 || already_done) {
        impl_->stat_waits.fetch_add(1, std::memory_order_relaxed);
        return Healthy();
    }
    if (consumer_stream == nullptr) {
        impl_->WaitTarget(target);
        return Healthy();
    }
    if (impl_->hip_stream_wait_u32 != nullptr && impl_->done_flag_dev != nullptr) {
        if (impl_->hip_stream_wait_u32(consumer_stream, impl_->done_flag_dev,
                                       static_cast<std::uint32_t>(target), hipStreamWaitValueGte,
                                       0xFFFFFFFFu) == hipSuccess) {
            impl_->stat_waits.fetch_add(1, std::memory_order_relaxed);
            return true;
        }
    }
    struct WaitTicket {
        Impl* impl;
        std::uint64_t target;
    };
    auto* ticket = new WaitTicket{impl_.get(), target};
    if (hipLaunchHostFunc(
            consumer_stream,
            [](void* data) {
                std::unique_ptr<WaitTicket> t(static_cast<WaitTicket*>(data));
                t->impl->WaitTarget(t->target);
            },
            ticket) != hipSuccess) {
        delete ticket;
        return false;
    }
    return true;
}

void NpuGemm::Stats(talus_npu_stats_t* out) const noexcept {
    if (!out) return;
    out->submits = impl_->stat_submits.load(std::memory_order_relaxed);
    out->waits = impl_->stat_waits.load(std::memory_order_relaxed);
    out->slices_run = impl_->stat_slices.load(std::memory_order_relaxed);
    out->encode_us_total = impl_->copy_a_us;
    out->npu_wait_us_total = impl_->run_wait_us;
    out->host_wait_us_total = static_cast<double>(impl_->wait_ns.load(std::memory_order_relaxed)) / 1000.0;
    out->copy_us_total = impl_->copy_c_us;
}

}  // namespace talus::npu
