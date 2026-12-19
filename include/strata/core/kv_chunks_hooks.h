// include/strata/core/kv_chunks_hooks.h - optional Rust hook table backing strata::core::KvChunkMap.
#pragma once

#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct tk_kv_chunks_hooks {
    void* (*create)(void);
    void (*destroy)(void* h);
    void (*init)(void* h, int64_t n_chunks);
    int32_t (*add_lane)(void* h, int64_t logical_chunks);
    int32_t (*reserve)(void* h, int32_t lane, int64_t need, int32_t* changed);
    int32_t (*shrink)(void* h, int32_t lane, int64_t keep);
    int32_t (*swap)(void* h, int32_t a, int32_t b);
    int64_t (*steal)(void* h, int32_t lane, int32_t* out_buf, int64_t out_cap);
    void (*give_back)(void* h, const int32_t* chunks, int64_t n);
    int64_t (*held)(const void* h, int32_t lane);
    int64_t (*logical)(const void* h, int32_t lane);
    const int32_t* (*table_ptr)(const void* h, int32_t lane);
    int64_t (*free_chunks)(const void* h);
    int64_t (*n_chunks)(const void* h);
    uint64_t (*version)(const void* h);
} tk_kv_chunks_hooks_t;

/// Registers the Rust-backed `talus_mem::kv_pool::KvChunkMap` hook table.
/// Safe to call once at engine load before constructing any `KvChunkMap`.
void tk_kv_chunks_register_hooks(const tk_kv_chunks_hooks_t* hooks);

#ifdef __cplusplus
}
#endif
