// include/strata/core/async_park_hooks.h - optional Rust hook table backing BgParker via talus_state::AsyncParkWorker.
#pragma once

#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

typedef void (*tk_async_park_job_fn)(void* user);

typedef struct tk_async_park_hooks {
    void* (*create)(void);
    void (*destroy)(void* h);
    void (*ensure_started)(void* h);
    void (*submit)(void* h, tk_async_park_job_fn fn, void* user);
    void (*flush)(void* h);
} tk_async_park_hooks_t;

/// Registers the Rust `talus_state::AsyncParkWorker` hook table for `BgParker`.
void tk_async_park_register_hooks(const tk_async_park_hooks_t* hooks);

/// Returns the registered hook table, or nullptr if unregistered.
const tk_async_park_hooks_t* tk_async_park_get_hooks(void);

#ifdef __cplusplus
}
#endif
