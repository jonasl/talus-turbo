// src/vision/gemma4v/gemma4v.h - the Gemma 4 `gemma4v` vision sidecar (clip/mmproj,
// projector_type gemma4v): a 27-block SigLIP-style ViT over 16x16 patches with a
// 3x3 average-pool embedder projecting to the text model's width.
//
// Ported from the Gufo fork's feat/gemma vision/ directory (MIT; see
// THIRD_PARTY_NOTICES.md): weights.cpp, resize.cpp, reference.cpp and encoder.hip.
// The device kernels and the scalar reference keep gufo's arithmetic verbatim so a
// golden run of one matches the other; the host scaffolding is re-expressed on this
// repo's strata_vit::Gguf reader and stb_image decode instead of gufo's core::.
#pragma once

#include "../gguf_lite.h"
#include "../image_prep.h"  // ImageU8, image_decode

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <vector>

namespace strata_vit::g4v {

// Tower constants (gufo vision/weights.hpp + prompt.hpp).
inline constexpr uint32_t kHidden = 1152;
inline constexpr uint32_t kHeads = 16;
inline constexpr uint32_t kHeadDim = 72;
inline constexpr uint32_t kFfn = 4304;
inline constexpr uint32_t kLayers = 27;
/// Rows of each learned position table (x and y).
inline constexpr uint32_t kPositions = 10240;
inline constexpr float kEps = 1e-6F;
inline constexpr float kRopeTheta = 100.0F;
/// Pixel values per patch, ordered channel, row, column.
inline constexpr uint32_t kPatchValues = 3 * 16 * 16;
inline constexpr uint32_t kPatchSize = 16;
/// Average-pooling kernel over the patch grid; one soft token per 3x3.
inline constexpr uint32_t kPoolSize = 3;
inline constexpr uint32_t kSideMultiple = kPatchSize * kPoolSize;
/// Gemma4ImageProcessor's default `max_soft_tokens`.
inline constexpr uint32_t kDefaultSoftTokens = 280;

// One block's weights, owned: the norms as float (F32 in the file), the GEMM
// matrices as stored binary16 (BF16) bytes.
struct LayerWeights {
    std::vector<float> ln1, q_norm, k_norm, attn_post_norm, ln2, ffn_post_norm;
    std::vector<uint16_t> q, k, v, out, gate, up, down;
};

// A validated gemma4v sidecar: geometry checked against the constants above and
// `output_width` (the text model's n_embd), every tensor read into owned memory.
struct Weights {
    uint32_t output_width = 0;
    std::vector<float> patch;      // [kPatchValues][kHidden], F32 in the file
    std::vector<float> position;   // [2*kPositions][kHidden], F32
    std::vector<float> std_bias, std_scale;
    std::vector<uint16_t> projection;  // [output_width][kHidden] BF16
    std::array<LayerWeights, kLayers> layers{};
};

// Validates the sidecar's metadata and tensor shapes and reads every tensor.
// False and `err` when the file is not a gemma4v projector for `output_width`.
bool weights_resolve(const Gguf& gg, uint32_t output_width, Weights& out, std::string& err);

// gufo vision/prompt.cpp ResizedSize: transformers get_aspect_ratio_preserving_size
// in the same double math - both sides floored to a multiple of 48 under the patch
// budget `soft_tokens` * 9 * 256. False and `err` on degenerate input.
bool resized_size(int width, int height, uint32_t soft_tokens, int& out_w, int& out_h);

// gufo vision/resize.cpp: PyTorch-compatible antialiased bicubic (int16-quantized
// coefficients) to a size that must already be a multiple of 48.
bool resize_pytorch(const ImageU8& src, ImageU8& dst, int width, int height);

// The whole host-side prep: decode `bytes` (stb), resize under `soft_tokens`, and
// hand back the RGB picture the tower sees. False and `err` on anything unreadable.
bool prepare(const uint8_t* bytes, size_t n, uint32_t soft_tokens, ImageU8& out, std::string& err);

// gufo vision/reference.cpp: the scalar golden of the whole tower (double
// accumulation throughout). `image` must already be resized (sides multiples of
// 48). Stages: "patch", "layer<i>", "pooled", "embedding". Returns rows [rows]
// [output_width]; throws std::invalid_argument on bad input.
std::vector<float> reference_encode(const Weights& w, const ImageU8& image,
                                    const std::function<void(std::string_view, std::span<const float>)>& observer = {});

// The device tower (gemma4v_gpu.hip.cpp). Owns the uploaded weights and one
// stream; encode runs patchify -> 27 blocks -> pool -> standardize -> project.
struct Gpu;  // defined in the .hip translation unit

// Loads, validates and uploads `mmproj` for a text model of `output_width`.
// False and `err` on any rejection. The handle outlives the call; destroy it.
Gpu* gpu_load(const std::string& mmproj, uint32_t output_width, std::string& err);
void gpu_destroy(Gpu* g);
/// Encodes an already-resized RGB picture to `rows` [rows][output_width] float
/// rows in `out` (caller-owned, at least rows * output_width).  Stages mirror the
/// reference's ("patch", "layer<i>", "pooled", "embedding") for the optional
/// observer. False and `err` on bad input.
bool gpu_encode(Gpu* g, const ImageU8& image, float* out, size_t out_cap_rows,
                std::string& err,
                const std::function<void(std::string_view, std::span<const float>)>& observer = {});
/// Bytes resident on the device after the last upload (reporting only).
size_t gpu_resident_bytes(const Gpu* g);

}  // namespace strata_vit::g4v