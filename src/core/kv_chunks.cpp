// src/core/kv_chunks.cpp - see include/strata/core/kv_chunks.hpp.
// Delegates to the registered Rust `talus_mem::kv_pool::KvChunkMap` hook table when present,
// keeping the C++ fallback solely for standalone C++ unit tests without a Rust host.
#include "strata/core/kv_chunks.hpp"
#include "strata/core/kv_chunks_hooks.h"

#include <algorithm>
#include <atomic>
#include <cstring>

namespace {
std::atomic<const tk_kv_chunks_hooks_t*> g_hooks{nullptr};
tk_kv_chunks_hooks_t g_hooks_copy{};
}  // namespace

extern "C" void tk_kv_chunks_register_hooks(const tk_kv_chunks_hooks_t* hooks) {
    if (hooks != nullptr && hooks->create != nullptr && hooks->destroy != nullptr) {
        g_hooks_copy = *hooks;
        g_hooks.store(&g_hooks_copy, std::memory_order_release);
    } else {
        g_hooks.store(nullptr, std::memory_order_release);
    }
}

namespace strata::core {

KvChunkMap::~KvChunkMap() {
    if (rust_ != nullptr) {
        if (const auto* h = g_hooks.load(std::memory_order_acquire)) {
            h->destroy(rust_);
        }
        rust_ = nullptr;
    }
}

KvChunkMap::KvChunkMap(KvChunkMap&& other) noexcept
    : rust_(other.rust_),
      n_chunks_(other.n_chunks_),
      version_(other.version_),
      free_(std::move(other.free_)),
      lanes_(std::move(other.lanes_)) {
    other.rust_ = nullptr;
    other.n_chunks_ = 0;
    other.version_ = 0;
}

KvChunkMap& KvChunkMap::operator=(KvChunkMap&& other) noexcept {
    if (this == &other) return *this;
    if (rust_ != nullptr) {
        if (const auto* h = g_hooks.load(std::memory_order_acquire)) {
            h->destroy(rust_);
        }
    }
    rust_ = other.rust_;
    n_chunks_ = other.n_chunks_;
    version_ = other.version_;
    free_ = std::move(other.free_);
    lanes_ = std::move(other.lanes_);
    other.rust_ = nullptr;
    other.n_chunks_ = 0;
    other.version_ = 0;
    return *this;
}

void KvChunkMap::init(int64_t n_chunks) {
    if (const auto* h = g_hooks.load(std::memory_order_acquire)) {
        if (rust_ == nullptr) rust_ = h->create();
        h->init(rust_, n_chunks);
        lanes_.clear();
        free_.clear();
        n_chunks_ = std::max<int64_t>(n_chunks, 0);
        version_ = 0;
        return;
    }
    n_chunks_ = std::max<int64_t>(n_chunks, 0);
    version_ = 0;
    lanes_.clear();
    free_.clear();
    for (int64_t c = n_chunks_ - 1; c >= 0; --c) free_.push_back((int32_t) c);
}

KvChunkMap::Lane KvChunkMap::add_lane(int64_t logical_chunks) {
    if (rust_ != nullptr) {
        const auto* h = g_hooks.load(std::memory_order_acquire);
        auto l = std::make_unique<LaneData>();
        lanes_.push_back(std::move(l));
        return (Lane) h->add_lane(rust_, logical_chunks);
    }
    auto l = std::make_unique<LaneData>();
    l->table.assign((size_t) std::max<int64_t>(logical_chunks, 0), trash());
    lanes_.push_back(std::move(l));
    return (Lane) lanes_.size() - 1;
}

bool KvChunkMap::reserve(Lane lane, int64_t need, bool* changed) {
    if (rust_ != nullptr) {
        const auto* h = g_hooks.load(std::memory_order_acquire);
        int32_t ch = 0;
        const int32_t ok = h->reserve(rust_, (int32_t) lane, need, &ch);
        if (changed != nullptr) *changed = (ch != 0);
        return ok != 0;
    }
    if (changed != nullptr) *changed = false;
    LaneData& l = *lanes_[(size_t) lane];
    need = std::min<int64_t>(std::max<int64_t>(need, 0), (int64_t) l.table.size());
    if (need <= l.held) return true;
    if (need - l.held > (int64_t) free_.size()) return false;
    for (; l.held < need; ++l.held) {
        l.table[(size_t) l.held] = free_.back();
        free_.pop_back();
    }
    ++version_;
    if (changed != nullptr) *changed = true;
    return true;
}

bool KvChunkMap::shrink(Lane lane, int64_t keep) {
    if (rust_ != nullptr) {
        const auto* h = g_hooks.load(std::memory_order_acquire);
        return h->shrink(rust_, (int32_t) lane, keep) != 0;
    }
    LaneData& l = *lanes_[(size_t) lane];
    keep = std::max<int64_t>(keep, 0);
    if (l.held <= keep) return false;
    for (int64_t c = l.held - 1; c >= keep; --c) {
        free_.push_back(l.table[(size_t) c]);
        l.table[(size_t) c] = trash();
    }
    l.held = keep;
    ++version_;
    return true;
}

bool KvChunkMap::swap(Lane a, Lane b) {
    if (rust_ != nullptr) {
        const auto* h = g_hooks.load(std::memory_order_acquire);
        return h->swap(rust_, (int32_t) a, (int32_t) b) != 0;
    }
    if (a == b) return false;
    LaneData& la = *lanes_[(size_t) a];
    LaneData& lb = *lanes_[(size_t) b];
    if (la.table.size() != lb.table.size()) return false;
    std::swap_ranges(la.table.begin(), la.table.end(), lb.table.begin());
    std::swap(la.held, lb.held);
    ++version_;
    return true;
}

std::vector<int32_t> KvChunkMap::steal(Lane lane) {
    if (rust_ != nullptr) {
        const auto* h = g_hooks.load(std::memory_order_acquire);
        const int64_t cap = h->held(rust_, (int32_t) lane);
        std::vector<int32_t> out;
        if (cap <= 0) return out;
        out.resize((size_t) cap);
        const int64_t got = h->steal(rust_, (int32_t) lane, out.data(), cap);
        out.resize(std::max<int64_t>(got, 0));
        return out;
    }
    LaneData& l = *lanes_[(size_t) lane];
    std::vector<int32_t> out;
    if (l.held <= 0) return out;
    out.assign(l.table.begin(), l.table.begin() + (std::ptrdiff_t) l.held);
    std::fill(l.table.begin(), l.table.begin() + (std::ptrdiff_t) l.held, trash());
    l.held = 0;
    ++version_;
    return out;
}

void KvChunkMap::give_back(const std::vector<int32_t>& chunks) {
    if (rust_ != nullptr) {
        if (chunks.empty()) return;
        const auto* h = g_hooks.load(std::memory_order_acquire);
        h->give_back(rust_, chunks.data(), (int64_t) chunks.size());
        return;
    }
    if (chunks.empty()) return;
    for (int64_t i = (int64_t) chunks.size() - 1; i >= 0; --i) free_.push_back(chunks[(size_t) i]);
    ++version_;
}

int64_t KvChunkMap::held(Lane lane) const {
    if (rust_ != nullptr) {
        return g_hooks.load(std::memory_order_acquire)->held(rust_, (int32_t) lane);
    }
    return lanes_[(size_t) lane]->held;
}

int64_t KvChunkMap::logical(Lane lane) const {
    if (rust_ != nullptr) {
        return g_hooks.load(std::memory_order_acquire)->logical(rust_, (int32_t) lane);
    }
    return (int64_t) lanes_[(size_t) lane]->table.size();
}

const int32_t* KvChunkMap::table(Lane lane) const {
    if (rust_ != nullptr) {
        return g_hooks.load(std::memory_order_acquire)->table_ptr(rust_, (int32_t) lane);
    }
    return lanes_[(size_t) lane]->table.data();
}

int64_t KvChunkMap::free_chunks() const {
    if (rust_ != nullptr) {
        return g_hooks.load(std::memory_order_acquire)->free_chunks(rust_);
    }
    return (int64_t) free_.size();
}

int64_t KvChunkMap::n_chunks() const {
    if (rust_ != nullptr) {
        return g_hooks.load(std::memory_order_acquire)->n_chunks(rust_);
    }
    return n_chunks_;
}

uint64_t KvChunkMap::version() const {
    if (rust_ != nullptr) {
        return g_hooks.load(std::memory_order_acquire)->version(rust_);
    }
    return version_;
}

}  // namespace strata::core
