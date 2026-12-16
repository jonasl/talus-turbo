// src/vision/gemma4v/gemma4v_load.cpp - host-side half of the gemma4v sidecar:
// metadata/tensor validation and owned reads over strata_vit::Gguf (gufo
// vision/weights.cpp), the PyTorch-compatible bicubic resize (gufo
// vision/resize.cpp, verbatim arithmetic on ImageU8), and the decode+resize prep.
#include "gemma4v.h"

#include <cmath>
#include <cstring>
#include <stdexcept>
#include <type_traits>

namespace strata_vit::g4v {
namespace {

constexpr uint32_t kGT_F32 = GT_F32;    // gguf_lite: 0
constexpr uint32_t kGT_BF16 = GT_BF16;  // gguf_lite: 30

bool want_u32(const Gguf& gg, const char* key, uint64_t value, std::string& err) {
    uint32_t v = 0;
    if (!gg.get_u32(key, v) || (uint64_t) v != value) {
        err = std::string("gemma4v sidecar: unexpected ") + key;
        return false;
    }
    return true;
}

bool want_str(const Gguf& gg, const char* key, const char* value, std::string& err) {
    std::string v;
    if (!gg.get_str(key, v) || v != value) {
        err = std::string("gemma4v sidecar: unexpected ") + key;
        return false;
    }
    return true;
}

// The tensor `name` at exactly `ne` (file order, ne[0] fastest) and type `type`,
// read into `dst` (floats for F32, raw stored bytes otherwise).
template <class T>
bool want_tensor(const Gguf& gg, const char* name, std::vector<int64_t> ne,
                 uint32_t type, std::vector<T>& dst, std::string& err) {
    const GgufTensorInfo* t = gg.tensor(name);
    if (!t || t->type != type || t->ne.size() != ne.size()) {
        err = std::string("gemma4v sidecar: invalid tensor ") + name;
        return false;
    }
    for (size_t i = 0; i < ne.size(); ++i) {
        if (t->ne[i] != ne[i]) {
            err = std::string("gemma4v sidecar: invalid tensor ") + name;
            return false;
        }
    }
    const int64_t n = t->nelem();
    dst.assign((size_t) n, T{});
    std::string e;
    if constexpr (std::is_same_v<T, float>) {
        if (!gg.read_f32(*t, dst.data(), e)) {
            err = std::string("gemma4v sidecar: ") + name + ": " + e;
            return false;
        }
    } else {
        const size_t bytes = (size_t) n * sizeof(T);
        if (t->nbytes != bytes) {
            err = std::string("gemma4v sidecar: invalid tensor ") + name;
            return false;
        }
        if (!gg.read_raw(*t, dst.data(), e)) {
            err = std::string("gemma4v sidecar: ") + name + ": " + e;
            return false;
        }
    }
    return true;
}

// ---- gufo vision/resize.cpp (verbatim arithmetic) --------------------------

double Cubic(double x) {
    x = std::abs(x);
    if (x < 1)
        return ((1.5 * x - 2.5) * x) * x + 1;
    if (x < 2)
        return (((-0.5 * x + 2.5) * x - 4) * x) + 2;
    return 0;
}

struct Filter {
    uint32_t begin;
    std::vector<int16_t> weights;
};

struct FilterBank {
    std::vector<Filter> rows;
    unsigned precision = 0;
};

FilterBank Filters(uint32_t input, uint32_t output) {
    const double scale = (double) input / output;
    const double antialias = std::max(scale, 1.0);
    const double support = antialias * 2;
    FilterBank filters;
    filters.rows.reserve(output);
    std::vector<std::vector<double>> coefficients;
    coefficients.reserve(output);
    double maximum = 0;
    for (uint32_t i = 0; i < output; ++i) {
        const double center = (i + 0.5) * scale;
        const auto begin = std::max(0, (int) (center - support + 0.5));
        const auto end = std::min((int) input, (int) (center + support + 0.5));
        filters.rows.push_back({(uint32_t) begin, {}});
        coefficients.emplace_back();
        double sum = 0;
        for (int j = begin; j < end; ++j) {
            const double w = Cubic((j + 0.5 - center) / antialias);
            coefficients.back().push_back(w);
            sum += w;
        }
        for (auto& w : coefficients.back())
            w /= sum;
        for (const auto w : coefficients.back())
            maximum = std::max(maximum, std::abs(w));
    }
    // PyTorch's uint8 antialiased resize quantizes each axis' coefficients
    // to int16, choosing one shared precision for that axis.
    for (; filters.precision < 22; ++filters.precision) {
        if ((int) (0.5 + maximum * (1U << (filters.precision + 1))) >= (1 << 15))
            break;
    }
    for (size_t i = 0; i < coefficients.size(); ++i) {
        for (const auto weight : coefficients[i]) {
            const double scaled = weight * (1U << filters.precision);
            filters.rows[i].weights.push_back(
                (int16_t) (scaled < 0 ? scaled - 0.5 : scaled + 0.5));
        }
    }
    return filters;
}

uint8_t Pixel(int64_t value, unsigned precision) {
    return (uint8_t) std::clamp<int64_t>(value >> precision, 0, 255);
}

}  // namespace

bool weights_resolve(const Gguf& gg, uint32_t output_width, Weights& out, std::string& err) {
    if (!want_str(gg, "general.architecture", "clip", err) ||
        !want_str(gg, "general.type", "mmproj", err))
        return false;
    bool has_vision = false;
    if (!gg.get_bool("clip.has_vision_encoder", has_vision) || !has_vision) {
        err = "gemma4v sidecar: no vision encoder";
        return false;
    }
    if (!want_str(gg, "clip.vision.projector_type", "gemma4v", err))
        return false;
    if (!want_u32(gg, "clip.vision.projection_dim", output_width, err) ||
        !want_u32(gg, "clip.vision.patch_size", kPatchSize, err) ||
        !want_u32(gg, "clip.vision.embedding_length", kHidden, err) ||
        !want_u32(gg, "clip.vision.feed_forward_length", kFfn, err) ||
        !want_u32(gg, "clip.vision.block_count", kLayers, err) ||
        !want_u32(gg, "clip.vision.attention.head_count", kHeads, err))
        return false;
    float eps = 0;
    if (!gg.get_f32("clip.vision.attention.layer_norm_epsilon", eps) || eps != kEps) {
        err = "gemma4v sidecar: unexpected layer_norm_epsilon";
        return false;
    }
    for (const char* key : {"clip.vision.image_mean", "clip.vision.image_std"}) {
        std::vector<float> v;
        const float expected = std::string_view(key).ends_with("mean") ? 0.0F : 1.0F;
        if (!gg.get_f32_array(key, v) || v.size() != 3 || v[0] != expected ||
            v[1] != expected || v[2] != expected) {
            err = std::string("gemma4v sidecar: unsupported ") + key;
            return false;
        }
    }
    // The pooling kernel is fixed at 3 unless the sidecar says otherwise.
    uint32_t merge = 0;
    if (gg.get_u32("clip.vision.projector.scale_factor", merge) && merge != kPoolSize) {
        err = "gemma4v sidecar: unsupported pooling kernel";
        return false;
    }

    out.output_width = output_width;
    const int64_t H = kHidden, P = (int64_t) kPositions;
    if (!want_tensor(gg, "v.patch_embd.weight", {(int64_t) kPatchSize, (int64_t) kPatchSize, 3, H}, kGT_F32,
                     out.patch, err) ||
        !want_tensor(gg, "v.position_embd.weight", {H, P, 2}, kGT_F32, out.position, err) ||
        !want_tensor(gg, "v.std_bias", {H}, kGT_F32, out.std_bias, err) ||
        !want_tensor(gg, "v.std_scale", {H}, kGT_F32, out.std_scale, err) ||
        !want_tensor(gg, "mm.input_projection.weight", {H, (int64_t) output_width}, kGT_BF16,
                     out.projection, err))
        return false;
    for (uint32_t l = 0; l < kLayers; ++l) {
        const std::string p = "v.blk." + std::to_string(l) + ".";
        LayerWeights& L = out.layers[l];
        auto nm = [&p](const char* suffix) -> const char* {
            thread_local std::string buf;
            buf = p + suffix;
            return buf.c_str();
        };
        if (!want_tensor(gg, nm("ln1.weight"), {H}, kGT_F32, L.ln1, err))
            return false;
        if (!want_tensor(gg, nm("attn_q.weight"), {H, H}, kGT_BF16, L.q, err) ||
            !want_tensor(gg, nm("attn_k.weight"), {H, H}, kGT_BF16, L.k, err) ||
            !want_tensor(gg, nm("attn_v.weight"), {H, H}, kGT_BF16, L.v, err) ||
            !want_tensor(gg, nm("attn_q_norm.weight"), {(int64_t) kHeadDim}, kGT_F32, L.q_norm,
                         err) ||
            !want_tensor(gg, nm("attn_k_norm.weight"), {(int64_t) kHeadDim}, kGT_F32, L.k_norm,
                         err) ||
            !want_tensor(gg, nm("attn_out.weight"), {H, H}, kGT_BF16, L.out, err) ||
            !want_tensor(gg, nm("attn_post_norm.weight"), {H}, kGT_F32, L.attn_post_norm, err) ||
            !want_tensor(gg, nm("ln2.weight"), {H}, kGT_F32, L.ln2, err) ||
            !want_tensor(gg, nm("ffn_gate.weight"), {H, (int64_t) kFfn}, kGT_BF16, L.gate, err) ||
            !want_tensor(gg, nm("ffn_up.weight"), {H, (int64_t) kFfn}, kGT_BF16, L.up, err) ||
            !want_tensor(gg, nm("ffn_down.weight"), {(int64_t) kFfn, H}, kGT_BF16, L.down, err) ||
            !want_tensor(gg, nm("ffn_post_norm.weight"), {H}, kGT_F32, L.ffn_post_norm, err))
            return false;
    }
    // Clamp scalars (Gemma4ClippableLinear) or biases would change the graph.
    if (gg.tensors().size() != 5 + 13 * kLayers) {
        err = "gemma4v sidecar: unexpected tensors (clipped linears or biases are unsupported)";
        return false;
    }
    return true;
}

bool resized_size(int width, int height, uint32_t soft_tokens, int& out_w, int& out_h) {
    if (width <= 0 || height <= 0 || soft_tokens == 0)
        return false;
    // transformers get_aspect_ratio_preserving_size, in the same double math.
    const double max_patches = (double) soft_tokens * kPoolSize * kPoolSize;
    const double target_pixels = max_patches * kPatchSize * kPatchSize;
    const double factor = std::sqrt(target_pixels / ((double) height * width));
    const double side = kSideMultiple;
    uint64_t target_height = (uint64_t) std::floor(factor * height / side) * kSideMultiple;
    uint64_t target_width = (uint64_t) std::floor(factor * width / side) * kSideMultiple;
    if (target_height == 0 && target_width == 0)
        return false;  // image resizes to 0x0
    const uint64_t max_side = (uint64_t) soft_tokens * kSideMultiple;
    if (target_height == 0) {
        target_height = kSideMultiple;
        target_width = std::min<uint64_t>((uint64_t) (width / height) * kSideMultiple, max_side);
    } else if (target_width == 0) {
        target_width = kSideMultiple;
        target_height = std::min<uint64_t>((uint64_t) (height / width) * kSideMultiple, max_side);
    }
    if ((double) (target_height * target_width) > target_pixels)
        return false;  // image resize exceeds its patch budget
    out_w = (int) target_width;
    out_h = (int) target_height;
    return true;
}

bool resize_pytorch(const ImageU8& src, ImageU8& dst, int width, int height) {
    if (src.w <= 0 || src.h <= 0 || width <= 0 || height <= 0 ||
        src.rgb.size() != (size_t) src.w * src.h * 3)
        return false;
    if (width == src.w && height == src.h) {
        dst = src;
        return true;
    }
    const auto horizontal = Filters((uint32_t) src.w, (uint32_t) width);
    const auto vertical = Filters((uint32_t) src.h, (uint32_t) height);
    std::vector<uint8_t> intermediate((size_t) width * src.h * 3);
    for (int y = 0; y < src.h; ++y) {
        for (int x = 0; x < width; ++x) {
            for (size_t c = 0; c < 3; ++c) {
                int64_t value = (int64_t) 1 << (horizontal.precision - 1);
                const auto& filter = horizontal.rows[x];
                for (size_t j = 0; j < filter.weights.size(); ++j) {
                    value += (int64_t) src.rgb[((size_t) y * src.w + filter.begin + j) * 3 + c] *
                             filter.weights[j];
                }
                intermediate[((size_t) y * width + x) * 3 + c] = Pixel(value, horizontal.precision);
            }
        }
    }
    dst.w = width;
    dst.h = height;
    dst.rgb.assign((size_t) width * height * 3, 0);
    for (int y = 0; y < height; ++y) {
        const auto& filter = vertical.rows[y];
        for (int x = 0; x < width; ++x) {
            for (size_t c = 0; c < 3; ++c) {
                int64_t value = (int64_t) 1 << (vertical.precision - 1);
                for (size_t j = 0; j < filter.weights.size(); ++j) {
                    value +=
                        (int64_t) intermediate[((filter.begin + j) * (size_t) width + x) * 3 + c] *
                        filter.weights[j];
                }
                dst.rgb[((size_t) y * width + x) * 3 + c] = Pixel(value, vertical.precision);
            }
        }
    }
    return true;
}

bool prepare(const uint8_t* bytes, size_t n, uint32_t soft_tokens, ImageU8& out, std::string& err) {
    ImageU8 src;
    if (!image_decode(bytes, n, src, err))
        return false;
    int w = 0, h = 0;
    if (!resized_size(src.w, src.h, soft_tokens, w, h)) {
        err = "gemma4v: image resizes to nothing under its patch budget";
        return false;
    }
    if (!resize_pytorch(src, out, w, h)) {
        err = "gemma4v: invalid image resize";
        return false;
    }
    return true;
}

}  // namespace strata_vit::g4v