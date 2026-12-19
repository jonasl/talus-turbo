// include/strata/core/conversation_memory_hooks.h - optional Rust hook backing sample_host_memory().
#pragma once

#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct tk_host_mem_reading {
    uint64_t available;
    int32_t source;  // 0 = meminfo, 1 = cgroup, 2 = flag
    int32_t pad;
    uint64_t limit;
    uint64_t current;
    uint64_t credit;
    uint64_t mem_available;
} tk_host_mem_reading_t;

typedef struct tk_conv_memory_hooks {
    int32_t (*sample_host_memory)(uint64_t explicit_limit, tk_host_mem_reading_t* out);
} tk_conv_memory_hooks_t;

/// Registers the Rust `qwen4exp::conv_state::memory::sample_host_memory` hook.
void tk_conv_memory_register_hooks(const tk_conv_memory_hooks_t* hooks);

#ifdef __cplusplus
}
#endif
