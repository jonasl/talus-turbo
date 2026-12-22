// include/strata/core/kv_pool_hooks.h - optional Rust hook table backing strata::core::KvPool (the elastic K/V
// pool, --kv-pool-tokens). Since CPP_REMOVAL_PLAN Cut 2B the pool's policy lives in Rust
// (talus_mem::kv_vmm::KvVmmPool); this is its only C++-visible face.
#pragma once

#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

/// One stage of the layer split: device, the reference session's QSA ordinal range, and the layers' K/V format
/// codes (-1 none, 0 fp16, 1 int8, 2 q4, 3 hybrid). 32 bytes.
typedef struct tk_kv_vmm_stage_init {
    int32_t device;
    int64_t qsa_ord0;
    int64_t n_layers;
    const int32_t* formats;
} tk_kv_vmm_stage_init_t;

/// One QSA layer's bind input, as read from `QsaState`. 24 bytes.
typedef struct tk_kv_vmm_bind_in {
    int32_t kv_mode;
    int32_t* page_table;
    int64_t n_pages;
} tk_kv_vmm_bind_in_t;

/// One QSA layer's bind output: the pool pointers to write into `QsaState`. 80 bytes.
typedef struct tk_kv_vmm_bind_out {
    void* k_pool;
    void* v_pool;
    void* k_q;
    void* v_q;
    void* k_scale;
    void* v_scale;
    void* k_q4;
    void* v_q4;
    const int32_t* chunk_host;
    int32_t chunk_shift;
    int32_t kv_shared_vram;
} tk_kv_vmm_bind_out_t;

typedef struct tk_kv_vmm_hooks {
    void* (*create)(void);
    void (*destroy)(void* h);
    int32_t (*init)(void* h, int64_t n_head_kv, int64_t page_size, int64_t head_dim, int64_t tokens,
                     int32_t vram, int32_t grow, const tk_kv_vmm_stage_init_t* stages, int64_t n_stages,
                     char* err, int64_t errlen);
    int32_t (*attach)(void* h, const void* ss, int64_t qsa_ord0, int64_t max_cells,
                      const tk_kv_vmm_bind_in_t* layers, int64_t n, tk_kv_vmm_bind_out_t* out, char* err,
                      int64_t errlen);
    int32_t (*attach_stage)(void* h, const void* head, const void* ss, int64_t qsa_ord0, int64_t stage,
                            const tk_kv_vmm_bind_in_t* layers, int64_t n, tk_kv_vmm_bind_out_t* out, char* err,
                            int64_t errlen);
    int32_t (*detach)(void* h, const void* ss);
    int32_t (*reserve)(void* h, const void* ss, int64_t cells);
    int32_t (*shrink)(void* h, const void* ss, int64_t cells);
    int32_t (*swap)(void* h, const void* a, const void* b);
    int64_t (*steal)(void* h, const void* ss, int32_t* out_buf, int64_t out_cap);
    void (*return_chunks)(void* h, const int32_t* chunks, int64_t n);
    void (*flush_retained)(void* h);
    int64_t (*reserved_cells)(void* h, const void* ss);
    int64_t (*free_cells)(void* h);
    int64_t (*total_cells)(void* h);
    int64_t (*chunk_cells)(void* h);
    uint64_t (*version)(void* h);
    uint64_t (*vram_bytes)(void* h);
    uint64_t (*virtual_bytes)(void* h);
    uint64_t (*unmapped_bytes)(void* h);
    int32_t (*active)(void* h);
    int32_t (*grow)(void* h);
} tk_kv_vmm_hooks_t;

/// Registers the Rust `talus_mem::kv_vmm::KvVmmPool` hook table. Safe to call once at engine load before any
/// `KvPool` is constructed.
void tk_kv_vmm_register_hooks(const tk_kv_vmm_hooks_t* hooks);

/// The registered table, or null when no Rust host installed one (the pool then stays inactive).
const tk_kv_vmm_hooks_t* tk_kv_vmm_hooks_get(void);

#ifdef __cplusplus
}
#endif