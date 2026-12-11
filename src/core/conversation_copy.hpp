#pragma once

#include "strata/core/conversation_cache.hpp"
#include "strata/core/progress.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

namespace strata::core::conversation_detail {

#if defined(STRATA_USE_HIP)
struct ConvPinnedStage {
    static constexpr size_t kChunk = 16ull << 20;
    static constexpr int kCopyThreads = 4;
    void* buf[2] = {nullptr, nullptr};
    cudaEvent_t ev[2] = {nullptr, nullptr};
    bool pending[2] = {false, false};
    int next_slot = 0;
    bool init_done = false;
    bool ok = false;

    // Persistent 3-worker pool (+ caller thread = 4 threads) for >= 512 KiB copies
    // (KvPool 4096-cell chunks are 2 MiB each; spawning threads per chunk adds latency).
    struct CopyPool {
        std::mutex call_mu;
        std::mutex mu;
        std::condition_variable cv_work, cv_done;
        std::thread workers[kCopyThreads - 1];
        char* dst = nullptr;
        const char* src = nullptr;
        size_t total = 0;
        size_t step = 0;
        uint64_t gen = 0;
        int remaining = 0;
        bool stop = false;

        CopyPool() {
            for (int t = 1; t < kCopyThreads; ++t) {
                workers[t - 1] = std::thread([this, t]() {
                    uint64_t seen = 0;
                    for (;;) {
                        char* d = nullptr;
                        const char* s = nullptr;
                        size_t off = 0, len = 0;
                        {
                            std::unique_lock<std::mutex> lk(mu);
                            cv_work.wait(lk, [&] { return stop || gen != seen; });
                            if (stop) return;
                            seen = gen;
                            d = dst;
                            s = src;
                            off = (size_t) t * step;
                            len = off < total ? std::min(step, total - off) : 0;
                        }
                        if (len > 0) std::memcpy(d + off, s + off, len);
                        {
                            std::lock_guard<std::mutex> lk(mu);
                            if (--remaining == 0) cv_done.notify_one();
                        }
                    }
                });
            }
        }
        ~CopyPool() {
            {
                std::lock_guard<std::mutex> lk(mu);
                stop = true;
            }
            cv_work.notify_all();
            for (auto& w : workers) if (w.joinable()) w.join();
        }
        void copy(void* d, const void* s, size_t n) {
            std::lock_guard<std::mutex> call_lk(call_mu);
            const size_t stp = ((n + kCopyThreads - 1) / kCopyThreads + 4095ull) & ~4095ull;
            {
                std::lock_guard<std::mutex> lk(mu);
                dst = static_cast<char*>(d);
                src = static_cast<const char*>(s);
                total = n;
                step = stp;
                remaining = kCopyThreads - 1;
                ++gen;
            }
            cv_work.notify_all();
            std::memcpy(d, s, std::min(stp, n));
            std::unique_lock<std::mutex> lk(mu);
            cv_done.wait(lk, [&] { return remaining == 0; });
        }
    };

    static void par_memcpy(void* dst, const void* src, size_t n) {
        if (n < (512ull << 10)) {
            std::memcpy(dst, src, n);
            return;
        }
        static CopyPool pool;
        pool.copy(dst, src, n);
    }

    bool ensure() {
        if (init_done) return ok;
        init_done = true;
        if (cudaHostAlloc(&buf[0], kChunk, cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc(&buf[1], kChunk, cudaHostAllocDefault) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev[0], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev[1], cudaEventDisableTiming) != cudaSuccess) {
            for (int i = 0; i < 2; ++i) {
                if (ev[i]) { (void) cudaEventDestroy(ev[i]); ev[i] = nullptr; }
                if (buf[i]) { (void) cudaFreeHost(buf[i]); buf[i] = nullptr; }
            }
            (void) cudaGetLastError();
            ok = false;
            return false;
        }
        ok = true;
        return true;
    }

    ~ConvPinnedStage() {
        for (int i = 0; i < 2; ++i) {
            if (ev[i]) (void) cudaEventDestroy(ev[i]);
            if (buf[i]) (void) cudaFreeHost(buf[i]);
        }
    }
};

inline bool conv_is_device_ptr(const void* p) {
    hipPointerAttribute_t attr{};
    if (hipPointerGetAttributes(&attr, p) != hipSuccess) {
        (void) hipGetLastError();
        return false;
    }
    return attr.type == hipMemoryTypeDevice;
}

inline bool conv_is_unreg_host(const void* p) {
    hipPointerAttribute_t attr{};
    if (hipPointerGetAttributes(&attr, p) != hipSuccess) {
        (void) hipGetLastError();
        return true;
    }
    return attr.type == hipMemoryTypeUnregistered;
}

inline ConvPinnedStage& tls_pinned_stage() {
    thread_local ConvPinnedStage st;
    return st;
}

inline void prewarm_pinned_stage() {
    (void) tls_pinned_stage().ensure();
}
#endif

/// Conversation snapshot / checkpoint copies go through a private non-blocking stream of the current device
/// instead of the legacy (null) stream.  A plain cudaMemcpy is ordered against every blocking stream of the
/// device, and while another thread captures a graph on one (a drafter or a stage worker), HIP refuses it with
/// "operation would make the legacy stream depend on a capturing blocking stream".  The caller's contract is
/// unchanged: the device was synchronized before the copy (the copy itself is complete on return).
inline cudaStream_t copy_stream(cudaError_t* out_err = nullptr) {
    int dev = 0;
    cudaError_t e = cudaGetDevice(&dev);
    if (e != cudaSuccess) {
        if (out_err) *out_err = e;
        return nullptr;
    }
    thread_local std::vector<cudaStream_t> streams;
    if (dev < 0) dev = 0;
    if ((size_t) dev >= streams.size()) streams.resize((size_t) dev + 1, nullptr);   // never destroyed: process lifetime
    if (!streams[(size_t) dev]) {
        e = cudaStreamCreateWithFlags(&streams[(size_t) dev], cudaStreamNonBlocking);
        if (e != cudaSuccess) {
            streams[(size_t) dev] = nullptr;
            if (out_err) *out_err = e;
            return nullptr;
        }
    }
    if (out_err) *out_err = cudaSuccess;
    return streams[(size_t) dev];
}

inline cudaError_t copy_nonblocking(void* dst, const void* src, size_t bytes, bool do_sync = true) {
    if (bytes == 0) return cudaSuccess;
    cudaError_t e = cudaSuccess;
    cudaStream_t s = copy_stream(&e);
    if (!s) return e;
#if defined(STRATA_USE_HIP)
    static const bool direct_copy = [] {
        const char* v = std::getenv("TALUS_CONV_DIRECT_COPY");
        return v && v[0] != '\0' && v[0] != '0';
    }();
    constexpr size_t kMinStage = 256ull << 10;
    if (!direct_copy && bytes >= kMinStage) {
        const bool src_dev = conv_is_device_ptr(src);
        const bool dst_dev = conv_is_device_ptr(dst);
        if (src_dev && !dst_dev && conv_is_unreg_host(dst)) {
            ConvPinnedStage& st = tls_pinned_stage();
            if (st.ensure()) {
                auto* out = static_cast<char*>(dst);
                const auto* in = static_cast<const char*>(src);
                size_t off = 0, prev_off = 0, prev_len = 0;
                int prev_slot = -1;
                while (off < bytes && e == cudaSuccess) {
                    const int cur = st.next_slot;
                    if (st.pending[cur]) {
                        e = cudaEventSynchronize(st.ev[cur]);
                        st.pending[cur] = false;
                        if (e != cudaSuccess) break;
                    }
                    const size_t len = std::min(ConvPinnedStage::kChunk, bytes - off);
                    e = cudaMemcpyAsync(st.buf[cur], in + off, len, cudaMemcpyDeviceToHost, s);
                    if (e == cudaSuccess) {
                        e = cudaEventRecord(st.ev[cur], s);
                        if (e == cudaSuccess) st.pending[cur] = true;
                    }
                    if (prev_slot >= 0 && e == cudaSuccess) {
                        e = cudaEventSynchronize(st.ev[prev_slot]);
                        st.pending[prev_slot] = false;
                        if (e == cudaSuccess) ConvPinnedStage::par_memcpy(out + prev_off, st.buf[prev_slot], prev_len);
                    }
                    prev_slot = cur; prev_off = off; prev_len = len;
                    off += len; st.next_slot = cur ^ 1;
                }
                if (prev_slot >= 0 && e == cudaSuccess) {
                    e = cudaEventSynchronize(st.ev[prev_slot]);
                    st.pending[prev_slot] = false;
                    if (e == cudaSuccess) ConvPinnedStage::par_memcpy(out + prev_off, st.buf[prev_slot], prev_len);
                }
                if (e == cudaSuccess) { core::progress_beat(); return cudaSuccess; }
            }
        } else if (dst_dev && !src_dev && conv_is_unreg_host(src)) {
            ConvPinnedStage& st = tls_pinned_stage();
            if (st.ensure()) {
                auto* out = static_cast<char*>(dst);
                const auto* in = static_cast<const char*>(src);
                size_t off = 0;
                while (off < bytes && e == cudaSuccess) {
                    const int cur = st.next_slot;
                    if (st.pending[cur]) {
                        e = cudaEventSynchronize(st.ev[cur]);
                        st.pending[cur] = false;
                        if (e != cudaSuccess) break;
                    }
                    const size_t len = std::min(ConvPinnedStage::kChunk, bytes - off);
                    ConvPinnedStage::par_memcpy(st.buf[cur], in + off, len);
                    e = cudaMemcpyAsync(out + off, st.buf[cur], len, cudaMemcpyHostToDevice, s);
                    if (e == cudaSuccess) {
                        e = cudaEventRecord(st.ev[cur], s);
                        if (e == cudaSuccess) st.pending[cur] = true;
                    }
                    off += len; st.next_slot = cur ^ 1;
                }
                if (e == cudaSuccess) {
                    if (do_sync) {
                        e = cudaStreamSynchronize(s);
                        if (e == cudaSuccess) { st.pending[0] = false; st.pending[1] = false; }
                    }
                    core::progress_beat();
                    return e;
                }
            }
        }
    }
#endif
    e = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDefault, s);
    if (e != cudaSuccess) return e;
    if (do_sync) e = cudaStreamSynchronize(s);
    core::progress_beat();   // #2049: a parked conversation is many of these; each one that lands is progress
    return e;
}

/// #2049 #2065 #1971: a host-to-host copy that tells the watchdog it is moving.  Parked state (the running
/// checkpoints, the K/V segments) sits in ordinary pageable memory for the whole session; when the OS has written
/// it to the pagefile, copying it back runs at the drive's page-in speed (measured in the reports: ~190 hard faults
/// a second, under 1 MB/s) and one memcpy of it stays silent past the 60 s limit, so the watchdog ended an engine
/// that was only slow.  One beat per 1 MiB slice keeps a copy that moves alive and still lets a real stall show.
/// STRATA_TEST_SLOW_COPY_US=N (tests only): every 1 MiB slice of a checkpoint copy takes N microseconds more, as when
/// the OS has paged the checkpoints out and each slice is read back from the drive.  Unset: no delay.
inline long test_slow_copy_us() {
    static const long v = [] { const char* e = std::getenv("STRATA_TEST_SLOW_COPY_US"); return e ? std::atol(e) : 0L; }();
    return v;
}

template<class T>
inline std::vector<T> copy_beating(const std::vector<T>& src) {
    std::vector<T> out;
    out.reserve(src.size());
    const size_t step = std::max<size_t>(1, ((size_t) 1 << 20) / sizeof(T));
    for (size_t at = 0; at < src.size(); at += step) {
        out.insert(out.end(), src.begin() + (std::ptrdiff_t) at,
                   src.begin() + (std::ptrdiff_t) std::min(src.size(), at + step));
        if (const long us = test_slow_copy_us(); us > 0) std::this_thread::sleep_for(std::chrono::microseconds(us));
        core::progress_beat();
    }
    return out;
}

inline ConversationCheckpoint copy_checkpoint_beating(const ConversationCheckpoint& c) {
    ConversationCheckpoint o;
    o.ids = copy_beating(c.ids);
    o.imgs = copy_beating(c.imgs);
    o.gdn = copy_beating(c.gdn);
    o.ple = copy_beating(c.ple);
    o.tails = copy_beating(c.tails);
    o.dead = copy_beating(c.dead);
    o.block_pos = copy_beating(c.block_pos);
    o.dflash_kv = copy_beating(c.dflash_kv);
    o.used = c.used;
    o.pinned = c.pinned;
    o.stage_parts.reserve(c.stage_parts.size());
    for (const auto& part : c.stage_parts) o.stage_parts.push_back(copy_checkpoint_beating(part));
    return o;
}

inline std::vector<ConversationCheckpoint> copy_checkpoints_beating(const std::vector<ConversationCheckpoint>& cs) {
    std::vector<ConversationCheckpoint> out;
    out.reserve(cs.size());
    for (const auto& c : cs) out.push_back(copy_checkpoint_beating(c));
    return out;
}

} // namespace strata::core::conversation_detail
