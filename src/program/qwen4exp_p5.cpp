// src/program/qwen4exp_p5.cpp - qwen4exp Pieces 5 + 6: launch-only host primitives for the Rust-owned conversation
// state (rust/crates/talus-model/src/qwen4exp/conv_state*). The primitives that need the engine's state (the
// session layout, the elastic K/V, the drafter) are serve-context lambdas in generate.cpp (`qwen4exp-p5` blocks).
#include "talus_qwen4exp_kernels.h"
#include "strata/core/async_park_hooks.h"
#include "strata/core/progress.hpp"

#include <atomic>

#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <vector>

namespace {
std::atomic<const tk_async_park_hooks_t*> g_async_park_hooks{nullptr};
tk_async_park_hooks_t g_async_park_hooks_copy{};

void put_error(char* err, size_t cap, const char* what) {
    if (err == nullptr || cap == 0) return;
    const size_t n = std::min(std::strlen(what), cap - 1);
    std::memcpy(err, what, n);
    err[n] = '\0';
}

extern "C" void tk_async_park_register_hooks(const tk_async_park_hooks_t* hooks) {
    if (hooks != nullptr && hooks->create != nullptr && hooks->destroy != nullptr &&
        hooks->submit != nullptr && hooks->flush != nullptr) {
        g_async_park_hooks_copy = *hooks;
        g_async_park_hooks.store(&g_async_park_hooks_copy, std::memory_order_release);
    } else {
        g_async_park_hooks.store(nullptr, std::memory_order_release);
    }
}

extern "C" const tk_async_park_hooks_t* tk_async_park_get_hooks(void) {
    return g_async_park_hooks.load(std::memory_order_acquire);
}

#if defined(STRATA_USE_HIP)
// Double-buffered pinned staging for large D2H / H2D copies into unregistered pageable Vec<u8> buffers:
// avoids ROCm's ~3.5 GB/s synchronous pageable bounce path on gfx1151 unified memory.
struct P5PinnedStage {
    static constexpr size_t kChunk = 4ull << 20;  // 4 MiB per half (8 MiB total)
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

    ~P5PinnedStage() {
        for (int i = 0; i < 2; ++i) {
            if (ev[i]) (void) cudaEventDestroy(ev[i]);
            if (buf[i]) (void) cudaFreeHost(buf[i]);
        }
    }
};

bool is_device_ptr(const void* p) {
    hipPointerAttribute_t attr{};
    if (hipPointerGetAttributes(&attr, p) != hipSuccess) {
        (void) hipGetLastError();
        return false;
    }
    return attr.type == hipMemoryTypeDevice;
}

bool is_unregistered_host(const void* p) {
    hipPointerAttribute_t attr{};
    if (hipPointerGetAttributes(&attr, p) != hipSuccess) {
        (void) hipGetLastError();
        return true;
    }
    return attr.type == hipMemoryTypeUnregistered;
}
#endif
}  // namespace

// conversation_detail::copy_nonblocking: one non-blocking stream per device and thread (process lifetime), the copy
// synchronized there; each landed copy is progress for the watchdog (#2049).
extern "C" int tk_qwen4exp_p5_copy(void* dst, const void* src, size_t n, char* err, size_t err_cap) {
    if (n == 0) return 0;
    int dev = 0;
    cudaError_t e = cudaGetDevice(&dev);
    if (e == cudaSuccess) {
        thread_local std::vector<cudaStream_t> streams;
        if (dev < 0) dev = 0;
        if ((size_t) dev >= streams.size()) streams.resize((size_t) dev + 1, nullptr);
        if (!streams[(size_t) dev]) {
            e = cudaStreamCreateWithFlags(&streams[(size_t) dev], cudaStreamNonBlocking);
            if (e != cudaSuccess) streams[(size_t) dev] = nullptr;
        }
        if (e == cudaSuccess) {
            cudaStream_t s = streams[(size_t) dev];
#if defined(STRATA_USE_HIP)
            constexpr size_t kMinStage = 256ull << 10;
            if (n >= kMinStage) {
                const bool src_dev = is_device_ptr(src);
                const bool dst_dev = is_device_ptr(dst);
                if (src_dev && !dst_dev && is_unregistered_host(dst)) {
                    thread_local P5PinnedStage st;
                    if (st.ensure()) {
                        auto* out = static_cast<char*>(dst);
                        const auto* in = static_cast<const char*>(src);
                        size_t off = 0;
                        int cur = 0;
                        size_t prev_off = 0, prev_len = 0;
                        bool has_prev = false;
                        while (off < n && e == cudaSuccess) {
                            const size_t len = std::min(P5PinnedStage::kChunk, n - off);
                            e = cudaMemcpyAsync(st.buf[cur], in + off, len, cudaMemcpyDeviceToHost, s);
                            if (e == cudaSuccess) e = cudaEventRecord(st.ev[cur], s);
                            if (has_prev && e == cudaSuccess) {
                                e = cudaEventSynchronize(st.ev[cur ^ 1]);
                                if (e == cudaSuccess) std::memcpy(out + prev_off, st.buf[cur ^ 1], prev_len);
                            }
                            prev_off = off;
                            prev_len = len;
                            has_prev = true;
                            off += len;
                            cur ^= 1;
                        }
                        if (has_prev && e == cudaSuccess) {
                            e = cudaEventSynchronize(st.ev[cur ^ 1]);
                            if (e == cudaSuccess) std::memcpy(out + prev_off, st.buf[cur ^ 1], prev_len);
                        }
                        if (e == cudaSuccess) {
                            strata::core::progress_beat();
                            return 0;
                        }
                    }
                } else if (dst_dev && !src_dev && is_unregistered_host(src)) {
                    thread_local P5PinnedStage st;
                    if (st.ensure()) {
                        auto* out = static_cast<char*>(dst);
                        const auto* in = static_cast<const char*>(src);
                        size_t off = 0;
                        int cur = 0;
                        bool used[2] = {false, false};
                        while (off < n && e == cudaSuccess) {
                            const size_t len = std::min(P5PinnedStage::kChunk, n - off);
                            if (used[cur]) {
                                e = cudaEventSynchronize(st.ev[cur]);
                                if (e != cudaSuccess) break;
                            }
                            std::memcpy(st.buf[cur], in + off, len);
                            e = cudaMemcpyAsync(out + off, st.buf[cur], len, cudaMemcpyHostToDevice, s);
                            if (e == cudaSuccess) {
                                e = cudaEventRecord(st.ev[cur], s);
                                used[cur] = true;
                            }
                            off += len;
                            cur ^= 1;
                        }
                        if (e == cudaSuccess) {
                            e = cudaStreamSynchronize(s);
                            strata::core::progress_beat();
                            return 0;
                        }
                    }
                }
            }
#endif
            e = cudaMemcpyAsync(dst, src, n, cudaMemcpyDefault, s);
            if (e == cudaSuccess) {
                e = cudaStreamSynchronize(s);
                strata::core::progress_beat();
            }
        }
    }
    if (e == cudaSuccess) return 0;
    put_error(err, err_cap, cudaGetErrorString(e));
    return (int) e;
}

extern "C" int tk_qwen4exp_p5_sync(char* err, size_t err_cap) {
    const cudaError_t e = cudaDeviceSynchronize();
    if (e == cudaSuccess) return 0;
    put_error(err, err_cap, cudaGetErrorString(e));
    return (int) e;
}

extern "C" void tk_qwen4exp_p5_progress_at(const char* text, int64_t detail) {
    // the watchdog keeps the pointer: only string literals the Rust side passes for the whole process
    strata::core::progress_at(text, detail);
}

extern "C" void tk_qwen4exp_p5_progress_allow(int64_t seconds) { strata::core::progress_allow(seconds); }

extern "C" void tk_qwen4exp_p5_progress_beat(void) { strata::core::progress_beat(); }
