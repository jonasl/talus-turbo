// include/strata/core/kv_pool.hpp - one shared KV pool for every session (--kv-pool-tokens).
//
// Two backends share the same chunk-table bookkeeping (`KvChunkMap`):
//
//   1. Host-RAM streaming (`vram == false`, with `--kv-resident`): every QSA layer keeps the authoritative K/V of
//      its cells in pinned host memory (`KvHostPools`), and each session keeps a small resident VRAM cache resolved
//      by `kv_stream_resolve`.
//
//   2. Pure-VRAM (`vram == true`, without `--kv-resident`): every QSA layer keeps a single shared pool in GPU VRAM,
//      and each session's `QsaState` points its K/V pool pointers at that shared pool and maps logical pages to
//      physical pool pages directly through `QsaState::page_table` - zero host copies, zero streaming resolve.
//      When `grow == true` (`--kv-grow`), the pool reserves virtual addresses via `VmmRange` and maps physical VRAM
//      chunks on demand as lanes reserve capacity (initially only the trash chunk is mapped), unmapping freed chunks
//      when lanes shrink or release.
//
// A chunk is 1024 blocks (4096 cells). Chunk c of the pool is the same block range in every QSA layer's arrays,
// so one chunk table per lane (`KvChunkMap`) serves all its layers. Entries the session has not reserved point at
// a spare TRASH chunk: a write past the reservation lands there instead of in another session's cells, and nothing
// reads it back.
//
// A layer split (one session per stage, each on its own GPU, each with its own QSA layers) shares the same chunk
// numbers: a LANE is the main session or one batch slot across every stage. Reserving, shrinking and swapping act
// on the lane, named by any of its sessions.
#pragma once

#include "strata/core/kv_chunks.hpp"
#include "strata/core/session.hpp"
#include "strata/core/vmm.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <mutex>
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

    /// Allocates or reserves the pool for the QSA layers of the stages' reference sessions: `tokens` cells per layer,
    /// rounded up to whole chunks, plus the trash chunk.
    ///   vram == false: pinned host memory for `--kv-resident` streaming (`qsa_set_kv_shared_host`).
    ///   vram == true:  pure GPU/VRAM pool without streaming (`qsa_set_kv_shared_vram`); `grow == true` backs chunks
    ///                  lazily with `VmmRange` as lanes reserve them instead of allocating all VRAM up front.
    bool init(const ModelGeometry& g, const std::vector<StageRef>& stages, int64_t tokens, std::string& error,
              bool vram = false, bool grow = false);
    void reset();

    bool active() const { return map_.active(); }
    bool vram() const { return vram_; }
    bool grow() const { return grow_; }

    /// Opens a lane with `ss` as its stage-0 session: binds the session's QSA states to the pool's arrays and the
    /// lane's mapping (all pointed at the trash chunk initially). Must run before any graph that reads the states is
    /// captured.
    bool attach(SessionState& ss, std::string& error);
    /// The same for the lane's session on stage `stage` (after its stage-0 session `lane` was attached).
    bool attach_stage(const SessionState& lane, SessionState& ss, size_t stage, std::string& error);

    /// Closes the lane `ss` belongs to, giving its chunks back: before its sessions are destroyed.
    void detach(const SessionState& ss);

    /// Backs cells [0, cells) of the lane with pool chunks. False, with nothing changed, when free chunks (or
    /// physical VRAM under `--kv-grow`) do not cover it.
    bool reserve(const SessionState& ss, int64_t cells);
    /// Every chunk of the lane back to the pool.
    void release(const SessionState& ss) { shrink(ss, 0); }
    /// The lane's chunks past the one holding cell `cells - 1` back to the pool.
    void shrink(const SessionState& ss, int64_t cells);
    /// Under `--kv-grow`, unmaps any free chunks retained for warm reuse back to the OS.
    void flush_retained();
    /// Exchanges the chunks of two lanes (the same context length): a conversation's K/V changes session without a
    /// byte copied. In streaming mode (`kv_mode == 1`), callers reset both VRAM residency maps (`kv_stream_reset`).
    bool swap(const SessionState& a, const SessionState& b);
    /// Detaches all held chunks from `ss` without freeing or unmapping them (e.g. for async background parking).
    /// Caller must later pass the returned chunks to `return_chunks`.
    std::vector<int32_t> steal_chunks(const SessionState& ss);
    /// Returns chunks previously detached via `steal_chunks` back to the pool (applying retain/unmap hysteresis).
    void return_chunks(const std::vector<int32_t>& chunks);

    int64_t reserved_cells(const SessionState& ss) const;
    int64_t free_cells() const;
    int64_t total_cells() const { return map_.n_chunks() * chunk_cells(); }
    int64_t chunk_cells() const { return page_size_ << kChunkShift; }
    uint64_t pinned_bytes() const { return pinned_bytes_; }
    uint64_t vram_bytes() const;
    uint64_t virtual_bytes() const { return virtual_bytes_; }
    uint64_t unmapped_bytes() const {
        const uint64_t mapped = vram_bytes();
        return virtual_bytes_ > mapped ? virtual_bytes_ - mapped : 0;
    }
    /// Counts the changes to the chunk tables (the server reports the pool when it changes).
    uint64_t version() const;

private:
    /// One session of a lane: its copy of the lane's table, on its GPU.
    struct Part {
        const SessionState* ss = nullptr;
        int device = -1;
        size_t stage = 0;
        int32_t* dev = nullptr;                 ///< host-pool mode: chunk table in device memory
        int64_t n_pages = 0;                    ///< vram-pool mode: pages per QSA page_table
        std::vector<int32_t*> page_tables;      ///< vram-pool mode: each QSA layer's page_table
    };
    struct Lane {
        KvChunkMap::Lane id = 0;
        std::vector<Part> parts;                ///< by stage
    };
    struct VramLayer {
        uint16_t* k_pool = nullptr;
        uint16_t* v_pool = nullptr;
        int8_t* k_q = nullptr;
        int8_t* v_q = nullptr;
        uint16_t* k_scale = nullptr;
        uint16_t* v_scale = nullptr;
        uint8_t* k_q4 = nullptr;
        uint8_t* v_q4 = nullptr;
        void* arena = nullptr;                  ///< eager cudaMalloc (!grow)
        uint64_t total_bytes = 0;
        std::unique_ptr<VmmRange> vmm;          ///< elastic VMM range (grow)
        std::vector<uint64_t> off;              ///< per-array byte offset in `vmm` (VMM-granularity aligned)
        std::vector<uint64_t> per_chunk;        ///< bytes per KV chunk (1024 pages) of each array
        std::vector<int32_t> vmm_refs;          ///< per VMM chunk: number of mapped KV chunks overlapping it
        bool present() const { return k_pool != nullptr || k_q != nullptr || k_q4 != nullptr; }
    };
    struct StageLayers {
        int64_t qsa_ord0 = 0;
        int device = -1;
        cudaStream_t copy_stream = nullptr;
        std::vector<strata::kernels::KvHostPools> layers;   ///< host-pool mode, by QSA ordinal - qsa_ord0
        std::vector<VramLayer> vram_layers;                 ///< vram-pool mode, by QSA ordinal - qsa_ord0
    };

    Lane* find(const SessionState& ss);
    const Lane* find(const SessionState& ss) const;
    bool upload(const Lane& lane);
    bool bind(Lane& lane, SessionState& ss, size_t stage, std::string& error);
    void uploaded_or_die(const Lane& lane);
    void shrink_locked(Lane& lane, int64_t cells);
    void flush_retained_locked();
    bool map_chunk(int64_t c);
    void unmap_chunk(int64_t c);

    mutable std::mutex mu_;
    KvChunkMap map_;
    bool vram_ = false;
    bool grow_ = false;
    int64_t page_size_ = 0;
    int64_t n_chunks_ = 0;
    int64_t retain_chunks_ = 0;
    uint64_t pinned_bytes_ = 0;
    uint64_t virtual_bytes_ = 0;
    std::vector<uint8_t> chunk_mapped_;
    std::vector<int32_t> retained_free_;
    std::vector<StageLayers> stages_;
    std::vector<std::unique_ptr<Lane>> lanes_;
};

}  // namespace strata::core
