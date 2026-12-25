// src/vision/tk_vision.h - C ABI for the vision tower embedded in libtalus_kernels.so.
//
// The Strata vision tower (vit_gpu.h, relocated from its tools/ tree) behind a stable
// `tk_vision_*` group, exported from libtalus_kernels.so so the Rust host (talus-model's
// NativeEncoder) can resolve it with dlsym (RTLD_DEFAULT) exactly as the other tk_* groups work.
// The Rust side owns the ImageEncoder contract: these calls are synchronous from its point of
// view (the tower reads its results back to the host itself), and the device rows / stream /
// event discipline lives above this header.
//
// Two ways to feed a picture: tk_vision_encode takes pixels the caller already resized to the
// tower's smart_resize'd size (sides multiples of `patch * merge` from tk_vision_info, which the
// encode checks and refuses with an explicit error when they are not), and tk_vision_encode_raw
// takes the picture's encoded bytes and applies the tower's own decode and resize to them.
#pragma once

#include <cstddef>
#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct tk_vision tk_vision_t;

// `err` is a char[TK_VISION_ERRLEN] buffer owned by the caller, filled on failure.
#define TK_VISION_ERRLEN 256

// Loads the mmproj, checks the geometry, uploads the weights, and warms up the work arena with a
// synthetic 4096-token picture (as the reference reader does, so a real first request never pays
// for buffer growth).  `max_patches` sizes the arena (0 = 4096 tokens' worth).  NULL + `err` on
// failure.  Needs a HIP/CUDA build of the tower (this library always has one).
tk_vision_t* tk_vision_load(const char* mmproj, long max_patches, char* err, size_t errlen);

// Fills out8[8] with: out_dim (n_embd), layers, width (patch embed width), patch, merge, align
// (= patch * merge), min_tokens, max_tokens; returns the device bytes held (weights + arena).
long tk_vision_info(const tk_vision_t* v, long out8[8]);

// Encodes one already-resized RGB8 picture (host memory, w*h*3 bytes).  `rows` must hold
// (w/align) * (h/align) * out_dim floats; on success *nx = w/align, *ny = h/align, and the tower's
// rows are written to it in merge order (the SVE1 record's layout, minus the header).
// Returns the row count n = nx * ny, or -1 with `err` filled (a side not a multiple of align, the
// tower's own failure, or a size the tower's head-dim limit rejects).
long tk_vision_encode(tk_vision_t* v, const uint8_t* rgb, long w, long h, float* rows, long* nx,
                      long* ny, char* err, size_t errlen);

// Encode one RAW picture (the `@raw` wire form): the tower's own stb_image decodes `data`
// (JPEG, PNG, BMP, GIF first frame), and the smart_resize / pad / normalise is the tower's, so no
// size agreement is needed anywhere upstream; the caller may not know the size before the call.
// The rows land in a handle-owned scratch (valid until the next encode_raw on this handle - the
// Rust host copies or uploads it immediately); *rows_out points into it and *nfloats =
// nx * ny * out_dim.  Returns n = nx * ny, or -1 with `err` filled (undecodable bytes or the
// tower's own failure).
long tk_vision_encode_raw(tk_vision_t* v, const uint8_t* data, long n, const float** rows_out,
                          long* nfloats, long* nx, long* ny, char* err, size_t errlen);

// Zero-copy device-target variants (Priority #2): write the final embeddings on the tower's HIP
// stream straight into a caller-provided device pointer (e.g. hipHostGetDevicePointer of a
// hipHostMallocMapped cache entry) instead of D2H into a host vector.
long tk_vision_encode_dev(tk_vision_t* v, const uint8_t* rgb, long w, long h, float* dst_dev,
                          long* nx, long* ny, char* err, size_t errlen);

typedef float* (*tk_vision_alloc_dev_fn)(void* ctx, long nfloats);
long tk_vision_encode_raw_dev(tk_vision_t* v, const uint8_t* data, long n,
                              tk_vision_alloc_dev_fn alloc_dev, void* alloc_ctx, long* nfloats,
                              long* nx, long* ny, char* err, size_t errlen);

// Bounded variant of `tk_vision_encode_raw_dev`: overrides the tower's default `(min_tokens, max_tokens)`
// for `smart_resize` (0 keeps the tower default). Used by models with custom still-image token budgets
// (e.g. SenseNova-Decision: min_tokens=64, max_tokens=1600).
long tk_vision_encode_raw_dev_bounded(tk_vision_t* v, const uint8_t* data, long n,
                                      long min_tokens, long max_tokens,
                                      tk_vision_alloc_dev_fn alloc_dev, void* alloc_ctx,
                                      long* nfloats, long* nx, long* ny, char* err, size_t errlen);

// 2-frame temporal patch variant of `tk_vision_encode_dev` (video): takes two already-resized RGB8 frames
// (`rgb_a`, `rgb_b`, each `w * h * 3` bytes, `w` and `h` multiples of `align`), computes the temporal
// conv3d patch embedding `pm_a * w0 + pm_b * w1` when `patch_taps == 2`, and writes the final
// `(w/align) * (h/align) * out_dim` floats straight into `dst_dev`.
long tk_vision_encode_pair_dev(tk_vision_t* v, const uint8_t* rgb_a, const uint8_t* rgb_b,
                               long w, long h, float* dst_dev, long* nx, long* ny,
                               char* err, size_t errlen);

// The phase split of the last encode on this handle: the picture preparation (the stb decode,
// the smart_resize / pad / normalise, i.e. everything before the tower's first kernel) and the
// tower's own matrix products, both in milliseconds, written to the caller's doubles when those
// are not NULL.  A host that reports one self-measured total (the engine's `VMS`) can publish
// this split beside it, so a caller comparing against an encoder started from already-resized
// pixels sees the same scope on both sides.  The values describe the last encode entry on this
// handle - @raw covers decode+resize+tower, @px covers the (identity-resize) normalise+tower
// phases - and are -1 before the first encode, with the untouched phases -1 after a failed one.
void tk_vision_last_phase_ms(const tk_vision_t* v, double* prep_ms, double* tower_ms);

// Frees the tower (device weights and arena included).  NULL is a no-op.
void tk_vision_destroy(tk_vision_t* v);

#ifdef __cplusplus
}  // extern "C"
#endif
