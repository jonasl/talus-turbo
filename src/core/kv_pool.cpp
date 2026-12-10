// src/core/kv_pool.cpp - see include/strata/core/kv_pool.hpp.
#include "strata/core/kv_pool.hpp"

#include "strata/core/on_device.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace strata::core {
namespace {

uint64_t align_up256(uint64_t n) { return (n + 255ull) & ~255ull; }

void assign_vram_ptrs(const QsaState& st, uint8_t* base, const std::vector<uint64_t>& off,
                      uint16_t*& k_pool, uint16_t*& v_pool, int8_t*& k_q, int8_t*& v_q,
                      uint16_t*& k_scale, uint16_t*& v_scale, uint8_t*& k_q4, uint8_t*& v_q4) {
    if (st.kv_hybrid) {
        k_q = (int8_t*) (base + off[0]);
        k_scale = (uint16_t*) (base + off[1]);
        v_q4 = base + off[2];
    } else if (st.kv_q4) {
        k_q4 = base + off[0];
        v_q4 = base + off[1];
    } else if (st.kv_int8) {
        k_q = (int8_t*) (base + off[0]);
        v_q = (int8_t*) (base + off[1]);
        k_scale = (uint16_t*) (base + off[2]);
        v_scale = (uint16_t*) (base + off[3]);
    } else {
        k_pool = (uint16_t*) (base + off[0]);
        v_pool = (uint16_t*) (base + off[1]);
    }
}

std::vector<uint64_t> vram_per_chunk_bytes(const strata::kernels::QsaShapes& s, const QsaState& st, int chunk_shift) {
    const uint64_t rows = (uint64_t) (s.n_head_kv * s.page_size) << chunk_shift;
    const uint64_t q4_row = strata::kernels::kv_q4_bytes_per_head((int) s.head_dim);
    const uint64_t scale_row = (uint64_t) (s.head_dim / strata::kernels::KV_Q8_GROUP) * 2;
    if (st.kv_hybrid) return {rows * s.head_dim, rows * scale_row, rows * q4_row};
    if (st.kv_q4) return {rows * q4_row, rows * q4_row};
    if (st.kv_int8) return {rows * s.head_dim, rows * s.head_dim, rows * scale_row, rows * scale_row};
    return {rows * s.head_dim * 2, rows * s.head_dim * 2};
}

}  // namespace

void KvPool::reset() {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& lane : lanes_) {
        for (const Part& p : lane->parts) {
            if (p.dev != nullptr) {
                const OnDevice on(p.device);
                (void) cudaFree(p.dev);
            }
        }
    }
    lanes_.clear();
    for (StageLayers& sl : stages_) {
        const OnDevice on(sl.device);
        for (VramLayer& vl : sl.vram_layers) {
            if (vl.vmm) vl.vmm.reset();
            if (vl.arena != nullptr) {
                (void) cudaFree(vl.arena);
                vl.arena = nullptr;
            }
        }
        if (sl.copy_stream != nullptr) {
            (void) cudaStreamDestroy(sl.copy_stream);
            sl.copy_stream = nullptr;
        }
    }
    stages_.clear();
    chunk_mapped_.clear();
    retained_free_.clear();
    map_.init(0);
    vram_ = false;
    grow_ = false;
    page_size_ = 0;
    n_chunks_ = 0;
    retain_chunks_ = 0;
    pinned_bytes_ = 0;
    virtual_bytes_ = 0;
}

bool KvPool::init(const ModelGeometry& g, const std::vector<StageRef>& stages, int64_t tokens, std::string& error,
                  bool vram, bool grow) {
    reset();
    if (stages.empty() || stages[0].ss == nullptr) { error = "kv pool: no session to size the pool by"; return false; }
    if (!vram && grow) { error = "kv pool: --kv-grow only applies to the pure-VRAM pool"; return false; }
    if (vram && grow && !vmm_available()) {
        error = "kv pool: --kv-grow requires GPU virtual memory (VMM unavailable)";
        return false;
    }

    std::lock_guard<std::mutex> lk(mu_);
    const strata::kernels::QsaShapes s = qsa_shapes(g);
    page_size_ = s.page_size;
    const int64_t chunk = chunk_cells();
    const int64_t n = (tokens + chunk - 1) / chunk;
    if (n <= 0) { error = "kv pool: no tokens"; return false; }
    n_chunks_ = n;
    vram_ = vram;
    grow_ = grow;
    const int64_t pages = (n + 1) << kChunkShift;   // + the trash chunk

    if (!vram_) {
        const uint64_t before = qsa_kv_host_bytes();
        for (const StageRef& sr : stages) {
            const SessionState& ref = *sr.ss;
            StageLayers sl;
            sl.qsa_ord0 = ref.qsa_ord0;
            sl.device = sr.device;
            sl.layers.assign((size_t) ref.qsa_alloc, strata::kernels::KvHostPools{});
            const OnDevice on(sr.device);   // the stage's own context pins its arrays (portable: every GPU reaches them)
            for (int64_t j = 0; j < ref.qsa_alloc; ++j) {
                const QsaState& st = ref.qsa_states[ref.qsa_ord0 + j];
                if (st.kv_mode != 1) continue;   // a layer kept whole in VRAM has no host copy
                if (!qsa_host_alloc(g, st, pages, sl.layers[(size_t) j])) {
                    error = "kv pool: cannot pin the pool's K/V";
                    return false;
                }
            }
            stages_.push_back(std::move(sl));
        }
        pinned_bytes_ = qsa_kv_host_bytes() - before;
        map_.init(n);
        return true;
    }

    const uint64_t G = grow_ ? vmm_granularity() : 0;
    auto fail_reset = [&](const std::string& msg) {
        error = msg;
        for (StageLayers& sl : stages_) {
            const OnDevice on(sl.device);
            for (VramLayer& vl : sl.vram_layers) {
                vl.vmm.reset();
                if (vl.arena != nullptr) { (void) cudaFree(vl.arena); vl.arena = nullptr; }
            }
            if (sl.copy_stream != nullptr) { (void) cudaStreamDestroy(sl.copy_stream); sl.copy_stream = nullptr; }
        }
        stages_.clear();
        virtual_bytes_ = 0;
        vram_ = false;
        grow_ = false;
        n_chunks_ = 0;
        return false;
    };

    for (const StageRef& sr : stages) {
        const SessionState& ref = *sr.ss;
        StageLayers sl;
        sl.qsa_ord0 = ref.qsa_ord0;
        sl.device = sr.device;
        sl.vram_layers.resize((size_t) ref.qsa_alloc);
        const OnDevice on(sr.device);
        if (cudaStreamCreateWithFlags(&sl.copy_stream, cudaStreamNonBlocking) != cudaSuccess) {
            return fail_reset("kv pool: cannot create copy stream");
        }
        for (int64_t j = 0; j < ref.qsa_alloc; ++j) {
            const QsaState& st = ref.qsa_states[ref.qsa_ord0 + j];
            if (st.kv_mode != 0) continue;
            VramLayer& vl = sl.vram_layers[(size_t) j];
            std::vector<uint64_t> per = vram_per_chunk_bytes(s, st, kChunkShift);
            if (!grow_) {
                uint64_t at = 0;
                std::vector<uint64_t> off;
                off.reserve(per.size());
                for (const uint64_t b : per) {
                    off.push_back(at);
                    at += align_up256((uint64_t) (n + 1) * b);
                }
                if (cudaMalloc(&vl.arena, (size_t) at) != cudaSuccess ||
                    cudaMemset(vl.arena, 0, (size_t) at) != cudaSuccess) {
                    if (vl.arena != nullptr) { (void) cudaFree(vl.arena); vl.arena = nullptr; }
                    (void) cudaGetLastError();
                    stages_.push_back(std::move(sl));
                    return fail_reset("kv pool: cannot allocate VRAM for --kv-pool-tokens");
                }
                vl.total_bytes = at;
                assign_vram_ptrs(st, (uint8_t*) vl.arena, off, vl.k_pool, vl.v_pool, vl.k_q, vl.v_q,
                                 vl.k_scale, vl.v_scale, vl.k_q4, vl.v_q4);
                virtual_bytes_ += at;
            } else {
                uint64_t at = 0;
                std::vector<uint64_t> off;
                off.reserve(per.size());
                for (const uint64_t b : per) {
                    off.push_back(at);
                    at += ((uint64_t) (n + 1) * b + G - 1) / G * G;
                }
                vl.vmm = std::make_unique<VmmRange>();
                if (!vl.vmm->reserve(at)) {
                    stages_.push_back(std::move(sl));
                    return fail_reset("kv pool: cannot reserve virtual address space for --kv-pool-tokens --kv-grow");
                }
                vl.off = std::move(off);
                vl.per_chunk = std::move(per);
                vl.total_bytes = at;
                vl.vmm_refs.assign((size_t) vl.vmm->chunks(), 0);
                assign_vram_ptrs(st, vl.vmm->base(), vl.off, vl.k_pool, vl.v_pool, vl.k_q, vl.v_q,
                                 vl.k_scale, vl.v_scale, vl.k_q4, vl.v_q4);
                virtual_bytes_ += at;
            }
        }
        stages_.push_back(std::move(sl));
    }

    chunk_mapped_.assign((size_t) (n + 1), false);
    retained_free_.clear();
    retain_chunks_ = 0;
    if (vram_ && grow_) {
        const char* ev = std::getenv("TALUS_KV_GROW_RETAIN_CHUNKS");
        const int64_t def_retain = 16;   // keep up to 64K cells (~640 MiB) mapped warm across 32K <-> 2K transitions
        retain_chunks_ = std::max<int64_t>(0, ev && ev[0] != '\0' ? std::atoll(ev) : def_retain);
        if (retain_chunks_ > n) retain_chunks_ = n;
    }
    if (grow_ && !map_chunk(n)) {   // the trash chunk must always be backed so writes past reservation cannot fault
        return fail_reset("kv pool: cannot map initial trash chunk in VRAM");
    }
    map_.init(n);
    return true;
}

bool KvPool::map_chunk(int64_t c) {
    if (!vram_ || !grow_) return true;
    if (c < 0 || c > n_chunks_) return false;
    if (chunk_mapped_[(size_t) c]) return true;

    const uint64_t G = vmm_granularity();
    struct Step {
        size_t stage;
        size_t layer;
        int64_t vchunk;
        bool newly_mapped;
    };
    std::vector<Step> done;

    auto rollback = [&]() {
        for (auto it = done.rbegin(); it != done.rend(); ++it) {
            StageLayers& sl = stages_[it->stage];
            const OnDevice on(sl.device);
            VramLayer& vl = sl.vram_layers[it->layer];
            --vl.vmm_refs[(size_t) it->vchunk];
            if (it->newly_mapped) vmm_chunk_free(vl.vmm->unmap(it->vchunk));
        }
    };

    for (size_t si = 0; si < stages_.size(); ++si) {
        StageLayers& sl = stages_[si];
        const OnDevice on(sl.device);
        for (size_t li = 0; li < sl.vram_layers.size(); ++li) {
            VramLayer& vl = sl.vram_layers[li];
            if (!vl.vmm) continue;
            for (size_t a = 0; a < vl.off.size(); ++a) {
                const uint64_t byte0 = vl.off[a] + (uint64_t) c * vl.per_chunk[a];
                const uint64_t byte1 = vl.off[a] + (uint64_t) (c + 1) * vl.per_chunk[a];
                const int64_t vc0 = (int64_t) (byte0 / G);
                const int64_t vc1 = (int64_t) ((byte1 + G - 1) / G);
                bool any_reused = false;
                for (int64_t v = vc0; v < vc1; ++v) {
                    if (vl.vmm_refs[(size_t) v] == 0) {
                        if (!vl.vmm->map_range(v, v + 1, [] { return (VmmChunk) 0; })) {
                            rollback();
                            return false;
                        }
                        if (cudaMemsetAsync(vl.vmm->base() + (uint64_t) v * G, 0, (size_t) G, sl.copy_stream) !=
                            cudaSuccess) {
                            vmm_chunk_free(vl.vmm->unmap(v));
                            rollback();
                            return false;
                        }
                        done.push_back({si, li, v, true});
                    } else {
                        any_reused = true;
                        done.push_back({si, li, v, false});
                    }
                    ++vl.vmm_refs[(size_t) v];
                }
                if (any_reused &&
                    cudaMemsetAsync(vl.vmm->base() + byte0, 0, (size_t) (byte1 - byte0), sl.copy_stream) !=
                        cudaSuccess) {
                    rollback();
                    return false;
                }
            }
        }
        if (cudaStreamSynchronize(sl.copy_stream) != cudaSuccess) {
            rollback();
            return false;
        }
    }
    chunk_mapped_[(size_t) c] = 1;
    return true;
}

void KvPool::unmap_chunk(int64_t c) {
    if (!vram_ || !grow_) return;
    if (c < 0 || c >= n_chunks_ || !chunk_mapped_[(size_t) c]) return;
    const uint64_t G = vmm_granularity();
    for (StageLayers& sl : stages_) {
        const OnDevice on(sl.device);
        for (VramLayer& vl : sl.vram_layers) {
            if (!vl.vmm) continue;
            for (size_t a = 0; a < vl.off.size(); ++a) {
                const uint64_t byte0 = vl.off[a] + (uint64_t) c * vl.per_chunk[a];
                const uint64_t byte1 = vl.off[a] + (uint64_t) (c + 1) * vl.per_chunk[a];
                const int64_t vc0 = (int64_t) (byte0 / G);
                const int64_t vc1 = (int64_t) ((byte1 + G - 1) / G);
                for (int64_t v = vc0; v < vc1; ++v) {
                    if (vl.vmm_refs[(size_t) v] > 0 && --vl.vmm_refs[(size_t) v] == 0) {
                        vmm_chunk_free(vl.vmm->unmap(v));
                    }
                }
            }
        }
    }
    chunk_mapped_[(size_t) c] = 0;
}

KvPool::Lane* KvPool::find(const SessionState& ss) {
    for (auto& l : lanes_)
        for (const Part& p : l->parts)
            if (p.ss == &ss) return l.get();
    return nullptr;
}
const KvPool::Lane* KvPool::find(const SessionState& ss) const {
    for (const auto& l : lanes_)
        for (const Part& p : l->parts)
            if (p.ss == &ss) return l.get();
    return nullptr;
}

bool KvPool::upload(const Lane& lane) {
    // From pageable memory the copy may still be landing when cudaMemcpy returns, and the kernels run on
    // non-blocking streams that do not wait for it: the table is complete before the next launch reads it.
    // An upload is rare: once per chunk (4096 cells) a session grows by, and when it gives chunks back.
    const int32_t* table = map_.table(lane.id);
    const int64_t logical = map_.logical(lane.id);
    if (!vram_) {
        const size_t bytes = (size_t) logical * sizeof(int32_t);
        for (const Part& p : lane.parts) {
            const OnDevice on(p.device);
            if (cudaMemcpy(p.dev, table, bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
                cudaDeviceSynchronize() != cudaSuccess)
                return false;
        }
        return true;
    }

    const int32_t trash = map_.trash();
    for (const Part& p : lane.parts) {
        if (p.page_tables.empty() || p.n_pages <= 0) continue;
        std::vector<int32_t> pt((size_t) p.n_pages);
        for (int64_t pg = 0; pg < p.n_pages; ++pg) {
            const int64_t ch = pg >> kChunkShift;
            const int32_t pc = ch < logical ? table[ch] : trash;
            pt[(size_t) pg] = (pc << kChunkShift) | (int32_t) (pg & ((1ll << kChunkShift) - 1));
        }
        const OnDevice on(p.device);
        const cudaStream_t cs = stages_[p.stage].copy_stream;
        const size_t bytes = pt.size() * sizeof(int32_t);
        for (int32_t* dev_pt : p.page_tables) {
            if (cudaMemcpyAsync(dev_pt, pt.data(), bytes, cudaMemcpyHostToDevice, cs) != cudaSuccess)
                return false;
        }
        if (cudaStreamSynchronize(cs) != cudaSuccess) return false;
    }
    return true;
}

void KvPool::uploaded_or_die(const Lane& lane) {
    if (upload(lane)) return;
    std::fprintf(stderr, "talus: kv pool: chunk table upload failed\n");
    std::exit(1);   // the kernels would write through a table the movers disagree with
}

bool KvPool::bind(Lane& lane, SessionState& ss, size_t stage, std::string& error) {
    if (stage >= stages_.size()) { error = "kv pool: no such stage"; return false; }
    const StageLayers& sl = stages_[stage];
    const size_t expected = vram_ ? sl.vram_layers.size() : sl.layers.size();
    if (ss.qsa_ord0 != sl.qsa_ord0 || ss.qsa_alloc != (int64_t) expected) {
        error = "kv pool: the session's QSA layers differ from the pool's";
        return false;
    }
    if (lane.parts.size() != stage) { error = "kv pool: a lane's stages attach in order"; return false; }
    Part part;
    part.ss = &ss;
    part.device = sl.device;
    part.stage = stage;

    if (!vram_) {
        {
            const OnDevice on(sl.device);
            const size_t bytes = (size_t) map_.logical(lane.id) * sizeof(int32_t);
            if (cudaMalloc((void**) &part.dev, bytes) != cudaSuccess) {
                error = "kv pool: cannot allocate a chunk table";
                return false;
            }
        }
        for (int64_t j = 0; j < ss.qsa_alloc; ++j) {
            QsaState& st = ss.qsa_states[ss.qsa_ord0 + j];
            if (st.kv_mode != 1) continue;
            if (!sl.layers[(size_t) j].present()) { error = "kv pool: a streamed layer the pool has no K/V for"; return false; }
            st.host = sl.layers[(size_t) j];
            st.host.chunk = part.dev;
            st.host.chunk_host = map_.table(lane.id);
            st.host.chunk_shift = kChunkShift;
        }
        lane.parts.push_back(std::move(part));
        if (!upload(lane)) {
            const OnDevice on(sl.device);
            (void) cudaFree(lane.parts.back().dev);
            lane.parts.pop_back();
            error = "kv pool: cannot upload a chunk table";
            return false;
        }
        return true;
    }

    for (int64_t j = 0; j < ss.qsa_alloc; ++j) {
        QsaState& st = ss.qsa_states[ss.qsa_ord0 + j];
        if (st.kv_mode != 0) {
            error = "kv pool: pure-VRAM pool requires non-streaming QSA layers";
            return false;
        }
        const VramLayer& vl = sl.vram_layers[(size_t) j];
        if (!vl.present()) {
            error = "kv pool: a QSA layer the VRAM pool has no storage for";
            return false;
        }
        st.k_pool = vl.k_pool;
        st.v_pool = vl.v_pool;
        st.k_q = vl.k_q;
        st.v_q = vl.v_q;
        st.k_scale = vl.k_scale;
        st.v_scale = vl.v_scale;
        st.k_q4 = vl.k_q4;
        st.v_q4 = vl.v_q4;
        st.host = strata::kernels::KvHostPools{};
        st.host.chunk_host = map_.table(lane.id);
        st.host.chunk_shift = kChunkShift;
        st.kv_shared_vram = true;
        if (part.n_pages == 0) part.n_pages = st.n_pages;
        part.page_tables.push_back(st.page_table);
    }
    lane.parts.push_back(std::move(part));
    if (!upload(lane)) {
        lane.parts.pop_back();
        error = "kv pool: cannot upload initial page tables";
        return false;
    }
    return true;
}

bool KvPool::attach(SessionState& ss, std::string& error) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!active() || find(ss) != nullptr) { error = "kv pool: not initialized, or the session is attached already"; return false; }
    auto lane = std::make_unique<Lane>();
    lane->id = map_.add_lane((ss.max_cells + chunk_cells() - 1) / chunk_cells());
    if (!bind(*lane, ss, 0, error)) return false;
    lanes_.push_back(std::move(lane));
    return true;
}

bool KvPool::attach_stage(const SessionState& head, SessionState& ss, size_t stage, std::string& error) {
    std::lock_guard<std::mutex> lk(mu_);
    Lane* lane = find(head);
    if (lane == nullptr || find(ss) != nullptr) { error = "kv pool: no such lane, or the session is attached already"; return false; }
    return bind(*lane, ss, stage, error);
}

void KvPool::flush_retained_locked() {
    if (!vram_ || !grow_ || retained_free_.empty()) return;
    for (const int32_t c : retained_free_) unmap_chunk(c);
    retained_free_.clear();
}

void KvPool::flush_retained() {
    std::lock_guard<std::mutex> lk(mu_);
    flush_retained_locked();
}

void KvPool::shrink_locked(Lane& lane, int64_t cells) {
    const int64_t chunk = chunk_cells();
    const int64_t keep = (std::max<int64_t>(cells, 0) + chunk - 1) / chunk;
    const int64_t old_held = map_.held(lane.id);
    if (old_held <= keep) return;
    std::vector<int32_t> freed;
    if (vram_ && grow_) {
        const int32_t* table = map_.table(lane.id);
        freed.reserve((size_t) (old_held - keep));
        for (int64_t idx = keep; idx < old_held; ++idx) freed.push_back(table[idx]);
    }
    if (map_.shrink(lane.id, keep)) uploaded_or_die(lane);
    for (const int32_t c : freed) {
        if (retain_chunks_ > 0 && chunk_mapped_[(size_t) c]) {
            retained_free_.push_back(c);
            while ((int64_t) retained_free_.size() > retain_chunks_) {
                const int32_t evict_c = retained_free_.front();
                retained_free_.erase(retained_free_.begin());
                unmap_chunk(evict_c);
            }
        } else {
            unmap_chunk(c);
        }
    }
}

void KvPool::detach(const SessionState& ss) {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto it = lanes_.begin(); it != lanes_.end(); ++it)
        for (const Part& p : (*it)->parts)
            if (p.ss == &ss) {
                shrink_locked(**it, 0);
                for (const Part& q : (*it)->parts) {   // the lane's tables are not needed any more
                    if (q.dev != nullptr) {
                        const OnDevice on(q.device);
                        (void) cudaFree(q.dev);
                    }
                }
                lanes_.erase(it);
                return;
            }
}

bool KvPool::reserve(const SessionState& ss, int64_t cells) {
    std::lock_guard<std::mutex> lk(mu_);
    Lane* lane = find(ss);
    if (lane == nullptr) return false;
    const int64_t chunk = chunk_cells();
    const int64_t old_held = map_.held(lane->id);
    bool changed = false;
    if (!map_.reserve(lane->id, (std::max<int64_t>(cells, 0) + chunk - 1) / chunk, &changed)) return false;
    if (vram_ && grow_ && changed) {
        const int64_t new_held = map_.held(lane->id);
        const int32_t* table = map_.table(lane->id);
        for (int64_t idx = old_held; idx < new_held; ++idx) {
            const int32_t c = table[idx];
            if (!retained_free_.empty()) {
                for (size_t ri = 0; ri < retained_free_.size(); ++ri) {
                    if (retained_free_[ri] == c) {
                        retained_free_[ri] = retained_free_.back();
                        retained_free_.pop_back();
                        break;
                    }
                }
            }
            bool mapped = map_chunk(c);
            if (!mapped && !retained_free_.empty()) {
                flush_retained_locked();
                mapped = map_chunk(c);
            }
            if (!mapped) {
                std::vector<int32_t> undo;
                undo.reserve((size_t) (idx - old_held));
                for (int64_t j = old_held; j < idx; ++j) undo.push_back(table[j]);
                (void) map_.shrink(lane->id, old_held);
                for (const int32_t uc : undo) unmap_chunk(uc);
                return false;
            }
        }
    }
    if (changed) uploaded_or_die(*lane);
    return true;
}

void KvPool::shrink(const SessionState& ss, int64_t cells) {
    std::lock_guard<std::mutex> lk(mu_);
    Lane* lane = find(ss);
    if (lane == nullptr) return;
    shrink_locked(*lane, cells);
}

bool KvPool::swap(const SessionState& a, const SessionState& b) {
    std::lock_guard<std::mutex> lk(mu_);
    Lane* la = find(a);
    Lane* lb = find(b);
    if (la == nullptr || lb == nullptr || la == lb || la->parts.size() != lb->parts.size() ||
        !map_.swap(la->id, lb->id))
        return false;
    uploaded_or_die(*la);
    uploaded_or_die(*lb);
    return true;
}

std::vector<int32_t> KvPool::steal_chunks(const SessionState& ss) {
    std::lock_guard<std::mutex> lk(mu_);
    Lane* lane = find(ss);
    if (lane == nullptr) return {};
    std::vector<int32_t> stolen = map_.steal(lane->id);
    if (!stolen.empty()) uploaded_or_die(*lane);
    return stolen;
}

void KvPool::return_chunks(const std::vector<int32_t>& chunks) {
    if (chunks.empty()) return;
    std::lock_guard<std::mutex> lk(mu_);
    map_.give_back(chunks);
    if (vram_ && grow_) {
        for (const int32_t c : chunks) {
            if (retain_chunks_ > 0 && chunk_mapped_[(size_t) c]) {
                retained_free_.push_back(c);
                while ((int64_t) retained_free_.size() > retain_chunks_) {
                    const int32_t evict_c = retained_free_.front();
                    retained_free_.erase(retained_free_.begin());
                    unmap_chunk(evict_c);
                }
            } else {
                unmap_chunk(c);
            }
        }
    }
}

int64_t KvPool::reserved_cells(const SessionState& ss) const {
    std::lock_guard<std::mutex> lk(mu_);
    const Lane* lane = find(ss);
    return lane != nullptr ? map_.held(lane->id) * chunk_cells() : 0;
}

int64_t KvPool::free_cells() const {
    std::lock_guard<std::mutex> lk(mu_);
    return map_.free_chunks() * chunk_cells();
}

uint64_t KvPool::version() const {
    std::lock_guard<std::mutex> lk(mu_);
    return map_.version();
}

uint64_t KvPool::vram_bytes() const {
    std::lock_guard<std::mutex> lk(mu_);
    if (!vram_) return 0;
    if (!grow_) return virtual_bytes_;
    const uint64_t G = vmm_granularity();
    uint64_t total = 0;
    for (const StageLayers& sl : stages_)
        for (const VramLayer& vl : sl.vram_layers)
            if (vl.vmm) total += (uint64_t) vl.vmm->mapped_count() * G;
    return total;
}

}  // namespace strata::core
