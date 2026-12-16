// src/vision/gemma4v/tk_gemma4v.h - the C wall over the gemma4v vision sidecar,
// exported from libtalus_kernels.so and dlsym'd by the Rust gemma4 engine (the
// tk_vision_* pattern one floor up).  See tk_vision.h for the conventions: every
// entry returns a handle/row count on success, nullptr/-1 with `err` filled on
// rejection; nothing here rederives the tower's numbers.
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct tk_gemma4v tk_gemma4v_t;

/// Opens and uploads the sidecar for a text model of `output_width` (the LM's
/// n_embd).  False-side: nullptr with `err` filled.
tk_gemma4v_t* tk_gemma4v_load(const char* mmproj, long output_width, char* err,
                              size_t errlen);

/// The grid `tk_gemma4v_encode` would produce for a `w` x `h` picture under the
/// `soft_tokens` budget (a member of {70, 140, 280, 560, 1120}); 0 on success
/// with *out_w/*out_h set, -1 with `err` otherwise.  The server-side predictor
/// mirrors this math for its splice counts; the tower re-derives it per encode.
int tk_gemma4v_grid(const tk_gemma4v_t* t, int w, int h, long soft_tokens,
                    int* out_w, int* out_h);

/// Decodes `bytes` (stb), resizes under `soft_tokens`, and encodes: the pooled
/// rows [rows][output_width] float land in `rows_out` (at least
/// `cap_rows * output_width`).  Returns the row count, or -1 with `err`.
long tk_gemma4v_encode(tk_gemma4v_t* t, const uint8_t* bytes, long n,
                       float* rows_out, long cap_rows, long soft_tokens, char* err,
                       size_t errlen);

/// The phase split of the last encode on this handle (host prep vs device tower),
/// in ms; -1 before the first encode.
void tk_gemma4v_last_phase_ms(const tk_gemma4v_t* t, double* prep_ms,
                              double* tower_ms);

/// Device bytes resident after the upload (reporting only).
size_t tk_gemma4v_resident(const tk_gemma4v_t* t);

void tk_gemma4v_destroy(tk_gemma4v_t* t);

#ifdef __cplusplus
}
#endif