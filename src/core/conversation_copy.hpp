#pragma once

#include "strata/core/conversation_cache.hpp"
#include "strata/core/progress.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

namespace strata::core::conversation_detail {

#if defined(STRATA_USE_HIP)
struct ConvPinnedStage {
    static constexpr size_t kChunk = 4ull << 20;
    void* buf[2] = {nullptr, nullptr};
    cudaEvent_t ev[2] = {nullptr, nullptr};
    bool init_done = false;
    bool ok = false;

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
    constexpr size_t kMinStage = 256ull << 10;
    if (bytes >= kMinStage) {
        const bool src_dev = conv_is_device_ptr(src);
        const bool dst_dev = conv_is_device_ptr(dst);
        if (src_dev && !dst_dev && conv_is_unreg_host(dst)) {
            thread_local ConvPinnedStage st;
            if (st.ensure()) {
                auto* out = static_cast<char*>(dst);
                const auto* in = static_cast<const char*>(src);
                size_t off = 0, prev_off = 0, prev_len = 0;
                int cur = 0;
                bool has_prev = false;
                while (off < bytes && e == cudaSuccess) {
                    const size_t len = std::min(ConvPinnedStage::kChunk, bytes - off);
                    e = cudaMemcpyAsync(st.buf[cur], in + off, len, cudaMemcpyDeviceToHost, s);
                    if (e == cudaSuccess) e = cudaEventRecord(st.ev[cur], s);
                    if (has_prev && e == cudaSuccess) {
                        e = cudaEventSynchronize(st.ev[cur ^ 1]);
                        if (e == cudaSuccess) std::memcpy(out + prev_off, st.buf[cur ^ 1], prev_len);
                    }
                    prev_off = off; prev_len = len; has_prev = true;
                    off += len; cur ^= 1;
                }
                if (has_prev && e == cudaSuccess) {
                    e = cudaEventSynchronize(st.ev[cur ^ 1]);
                    if (e == cudaSuccess) std::memcpy(out + prev_off, st.buf[cur ^ 1], prev_len);
                }
                if (e == cudaSuccess) { core::progress_beat(); return cudaSuccess; }
            }
        } else if (dst_dev && !src_dev && conv_is_unreg_host(src)) {
            thread_local ConvPinnedStage st;
            if (st.ensure()) {
                auto* out = static_cast<char*>(dst);
                const auto* in = static_cast<const char*>(src);
                size_t off = 0;
                int cur = 0;
                bool used[2] = {false, false};
                while (off < bytes && e == cudaSuccess) {
                    const size_t len = std::min(ConvPinnedStage::kChunk, bytes - off);
                    if (used[cur]) {
                        e = cudaEventSynchronize(st.ev[cur]);
                        if (e != cudaSuccess) break;
                    }
                    std::memcpy(st.buf[cur], in + off, len);
                    e = cudaMemcpyAsync(out + off, st.buf[cur], len, cudaMemcpyHostToDevice, s);
                    if (e == cudaSuccess) { e = cudaEventRecord(st.ev[cur], s); used[cur] = true; }
                    off += len; cur ^= 1;
                }
                if (e == cudaSuccess) {
                    if (do_sync) e = cudaStreamSynchronize(s);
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
