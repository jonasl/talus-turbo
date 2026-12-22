// include/strata/core/kv_pool.hpp - one shared KV pool for every session (--kv-pool-tokens).
//
// Since CPP_REMOVAL_PLAN Cut 2B the pool's policy lives in Rust (`talus_mem::kv_vmm::KvVmmPool`, reached through
// the `tk_kv_vmm_hooks` table in kv_pool_hooks.h): the chunk tables, the HIP VMM map/unmap under `--kv-grow`, the
// retain-chunk hysteresis and the page-table uploads all run there. What stays here is plumbing only - passing
// session/device pointers across the ABI and writing the pool's device pointers into each `QsaState` for the
// launch wrappers (step 3's "minimal C struct of device pointers"; no policy, no mutexes, no free stacks).
//
// A chunk is 1024 blocks (4096 cells) - the same block range in every QSA layer's arrays, so one chunk table per
// lane serves all its layers. Entries a session has not reserved point at a spare TRASH chunk: a write past the
// reservation lands there instead of in another session's cells, and nothing reads it back. A LANE is the main
// session or one batch slot across every stage of a layer split; reserving, shrinking and swapping act on the
// lane, named by any of its sessions. When no Rust host registered hooks (the deprecated `TALUS_FN_RUST=0`
// path), the pool stays inactive and callers keep their per-session K/V.
#pragma once

#include "strata/core/kv_pool_hooks.h"
#include "strata/core/layout.hpp"
#include "strata/core/session.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace strata::core {

class KvPool {
public:
    static constexpr int kChunkShift = 10;   ///< 1024 blocks per chunk

    /// A stage of the layer split: a session carved for the stage's layers and the GPU it runs on (-1: the current
    /// one). A single GPU is one stage.
    struct StageRef {
        const SessionState* ss = nullptr;
        int device = -1;
    };

    KvPool() = default;
    ~KvPool() { reset(); }
    KvPool(const KvPool&) = delete;
    KvPool& operator=(const KvPool&) = delete;

    /// Allocates or reserves the pool for the QSA layers of the stages' reference sessions: `tokens` cells per
    /// layer, rounded up to whole chunks, plus the trash chunk. Pure-VRAM only since Cut 2B (`vram == false`,
    /// the `--kv-resident` streaming pool, went with the C++ KvPool); `grow == true` backs chunks lazily with
    /// HIP VMM as lanes reserve them instead of allocating all VRAM up front.
    bool init(const ModelGeometry& g, const std::vector<StageRef>& stages, int64_t tokens, std::string& error,
              bool vram = false, bool grow = false) {
        const tk_kv_vmm_hooks_t* hk = tk_kv_vmm_hooks_get();
        if (hk == nullptr) {
            error = "kv pool: no Rust host registered the pool hooks";
            return false;
        }
        reset();
        h_ = hk->create();
        const strata::kernels::QsaShapes s = qsa_shapes(g);
        std::vector<tk_kv_vmm_stage_init_t> si(stages.size());
        std::vector<std::vector<int32_t>> formats(stages.size());
        for (size_t i = 0; i < stages.size(); ++i) {
            const SessionState& ref = *stages[i].ss;
            formats[i].resize((size_t) ref.qsa_alloc);
            for (int64_t j = 0; j < ref.qsa_alloc; ++j) {
                const QsaState& st = ref.qsa_states[(size_t) ref.qsa_ord0 + (size_t) j];
                formats[i][(size_t) j] = st.kv_mode != 0 ? -1
                                         : st.kv_hybrid  ? 3
                                         : st.kv_q4     ? 2
                                         : st.kv_int8   ? 1
                                                        : 0;
            }
            si[i] = tk_kv_vmm_stage_init_t{stages[i].device, ref.qsa_ord0, ref.qsa_alloc, formats[i].data()};
        }
        char err[256] = {};
        if (!hk->init(h_, s.n_head_kv, s.page_size, s.head_dim, tokens, vram ? 1 : 0, grow ? 1 : 0, si.data(),
                      (int64_t) stages.size(), err, sizeof err)) {
            error = err;
            reset();
            return false;
        }
        return true;
    }

    void reset() {
        const tk_kv_vmm_hooks_t* hk = tk_kv_vmm_hooks_get();
        if (h_ != nullptr && hk != nullptr) hk->destroy(h_);
        h_ = nullptr;
    }

    bool active() const { return hooks() != nullptr && h_ != nullptr && hooks()->active(h_) != 0; }
    /// Pure-VRAM pool: true whenever the Rust pool is up (the streaming backend is gone).
    bool vram() const { return active(); }
    bool grow() const { return hooks() != nullptr && h_ != nullptr && hooks()->grow(h_) != 0; }

    /// Opens a lane with `ss` as its stage-0 session: binds the session's QSA states to the pool's arrays and
    /// the lane's mapping (all pointed at the trash chunk initially). Must run before any graph that reads the
    /// states is captured.
    bool attach(SessionState& ss, std::string& error) {
        const tk_kv_vmm_hooks_t* hk = hooks();
        if (hk == nullptr || !active()) {
            error = "kv pool: not initialized, or the session is attached already";
            return false;
        }
        std::vector<tk_kv_vmm_bind_in_t> in((size_t) ss.qsa_alloc);
        for (int64_t j = 0; j < ss.qsa_alloc; ++j) {
            const QsaState& st = ss.qsa_states[(size_t) ss.qsa_ord0 + (size_t) j];
            in[(size_t) j] = tk_kv_vmm_bind_in_t{st.kv_mode, st.page_table, st.n_pages};
        }
        std::vector<tk_kv_vmm_bind_out_t> out((size_t) ss.qsa_alloc);
        char err[256] = {};
        if (!hk->attach(h_, &ss, ss.qsa_ord0, ss.max_cells, in.data(), ss.qsa_alloc, out.data(), err,
                        sizeof err)) {
            error = err;
            return false;
        }
        wire(ss, out);
        return true;
    }

    /// The same for the lane's session on stage `stage` (after its stage-0 session `lane` was attached).
    bool attach_stage(const SessionState& lane, SessionState& ss, size_t stage, std::string& error) {
        const tk_kv_vmm_hooks_t* hk = hooks();
        if (hk == nullptr || !active()) {
            error = "kv pool: no such lane, or the session is attached already";
            return false;
        }
        std::vector<tk_kv_vmm_bind_in_t> in((size_t) ss.qsa_alloc);
        for (int64_t j = 0; j < ss.qsa_alloc; ++j) {
            const QsaState& st = ss.qsa_states[(size_t) ss.qsa_ord0 + (size_t) j];
            in[(size_t) j] = tk_kv_vmm_bind_in_t{st.kv_mode, st.page_table, st.n_pages};
        }
        std::vector<tk_kv_vmm_bind_out_t> out((size_t) ss.qsa_alloc);
        char err[256] = {};
        if (!hk->attach_stage(h_, &lane, &ss, ss.qsa_ord0, (int64_t) stage, in.data(), ss.qsa_alloc, out.data(),
                              err, sizeof err)) {
            error = err;
            return false;
        }
        wire(ss, out);
        return true;
    }

    /// Closes the lane `ss` belongs to, giving its chunks back: before its sessions are destroyed.
    void detach(const SessionState& ss) {
        if (active()) hooks()->detach(h_, &ss);
    }

    /// Backs cells [0, cells) of the lane with pool chunks. False, with nothing changed, when free chunks (or
    /// physical VRAM under `--kv-grow`) do not cover it.
    bool reserve(const SessionState& ss, int64_t cells) {
        return active() && hooks()->reserve(h_, &ss, cells) != 0;
    }
    /// Every chunk of the lane back to the pool.
    void release(const SessionState& ss) { shrink(ss, 0); }
    /// The lane's chunks past the one holding cell `cells - 1` back to the pool.
    void shrink(const SessionState& ss, int64_t cells) {
        if (active()) hooks()->shrink(h_, &ss, cells);
    }
    /// Under `--kv-grow`, unmaps any free chunks retained for warm reuse back to the OS.
    void flush_retained() {
        if (active()) hooks()->flush_retained(h_);
    }
    /// Exchanges the chunks of two lanes (the same context length): a conversation's K/V changes session without
    /// a byte copied. In streaming mode (`kv_mode == 1`), callers reset both VRAM residency maps.
    bool swap(const SessionState& a, const SessionState& b) {
        return active() && hooks()->swap(h_, &a, &b) != 0;
    }
    /// Detaches all held chunks from `ss` without freeing or unmapping them (e.g. for async background parking).
    /// Caller must later pass the returned chunks to `return_chunks`.
    std::vector<int32_t> steal_chunks(const SessionState& ss) {
        if (!active()) return {};
        const int64_t cc = hooks()->chunk_cells(h_);
        const int64_t cap = cc > 0 ? hooks()->total_cells(h_) / cc + 1 : 0;
        std::vector<int32_t> buf((size_t) cap);
        const int64_t n = hooks()->steal(h_, &ss, buf.data(), cap);
        buf.resize((size_t) (n > 0 ? n : 0));
        return buf;
    }
    /// Returns chunks previously detached via `steal_chunks` back to the pool (applying retain/unmap hysteresis).
    void return_chunks(const std::vector<int32_t>& chunks) {
        if (active() && !chunks.empty()) hooks()->return_chunks(h_, chunks.data(), (int64_t) chunks.size());
    }

    int64_t reserved_cells(const SessionState& ss) const {
        return active() ? hooks()->reserved_cells(h_, &ss) : 0;
    }
    int64_t free_cells() const { return active() ? hooks()->free_cells(h_) : 0; }
    int64_t total_cells() const { return active() ? hooks()->total_cells(h_) : 0; }
    int64_t chunk_cells() const { return active() ? hooks()->chunk_cells(h_) : 0; }
    uint64_t pinned_bytes() const { return 0; }   ///< the streaming backend is gone; everything is in VRAM
    uint64_t vram_bytes() const { return active() ? hooks()->vram_bytes(h_) : 0; }
    uint64_t virtual_bytes() const { return active() ? hooks()->virtual_bytes(h_) : 0; }
    uint64_t unmapped_bytes() const { return active() ? hooks()->unmapped_bytes(h_) : 0; }
    /// Counts the changes to the chunk tables (the server reports the pool when it changes).
    uint64_t version() const { return active() ? hooks()->version(h_) : 0; }

private:
    const tk_kv_vmm_hooks_t* hooks() const { return tk_kv_vmm_hooks_get(); }

    /// The only policy-free work left in C++: the pool's pointers into each QSA state (step 3's device-pointer
    /// struct for the launch wrappers).
    static void wire(SessionState& ss, const std::vector<tk_kv_vmm_bind_out_t>& out) {
        for (int64_t j = 0; j < ss.qsa_alloc && (size_t) j < out.size(); ++j) {
            QsaState& st = ss.qsa_states[(size_t) ss.qsa_ord0 + (size_t) j];
            const tk_kv_vmm_bind_out_t& o = out[(size_t) j];
            st.k_pool = (uint16_t*) o.k_pool;
            st.v_pool = (uint16_t*) o.v_pool;
            st.k_q = (int8_t*) o.k_q;
            st.v_q = (int8_t*) o.v_q;
            st.k_scale = (uint16_t*) o.k_scale;
            st.v_scale = (uint16_t*) o.v_scale;
            st.k_q4 = (uint8_t*) o.k_q4;
            st.v_q4 = (uint8_t*) o.v_q4;
            st.host = strata::kernels::KvHostPools{};
            st.host.chunk_host = o.chunk_host;
            st.host.chunk_shift = o.chunk_shift;
            st.kv_shared_vram = o.kv_shared_vram != 0;
        }
    }

    void* h_ = nullptr;   ///< the Rust `KvVmmPool` handle (owned through the hook table)
};

}  // namespace strata::core